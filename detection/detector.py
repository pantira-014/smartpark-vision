import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if "YOLO_CONFIG_DIR" not in os.environ:
    os.environ["YOLO_CONFIG_DIR"] = str(PROJECT_ROOT / ".ultralytics")

from ultralytics import YOLO


BBox = Tuple[int, int, int, int]


@dataclass
class MotorcycleDetection:
    """Single-frame detection result for one motorcycle and its rider/helmet state."""

    bbox: BBox
    center: Tuple[int, int]
    confidence: float
    has_rider: bool = False
    rider_bbox: Optional[BBox] = None
    helmet_status: str = "no_rider"  # 'helmet' | 'no_helmet' | 'no_rider'
    has_helmet: Optional[bool] = None
    helmet_confidence: float = 0.0
    helmet_bbox: Optional[BBox] = None
    source_class: str = "motorcycle"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": self.bbox,
            "center": self.center,
            "confidence": self.confidence,
            "has_rider": self.has_rider,
            "rider_bbox": self.rider_bbox,
            "helmet_status": self.helmet_status,
            "has_helmet": self.has_helmet,
            "helmet_confidence": self.helmet_confidence,
            "helmet_bbox": self.helmet_bbox,
            "source_class": self.source_class,
        }


def compute_iou(box_a: Sequence[int | float], box_b: Sequence[int | float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / (area_a + area_b - inter)


def compute_iomin(box_a: Sequence[int | float], box_b: Sequence[int | float]) -> float:
    """Intersection over minimum area, useful for suppressing nested partial boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / min(area_a, area_b)


def _resolve_default_vehicle_model() -> str:
    candidates = [
        PROJECT_ROOT / "models" / "yolo11s.pt",
        PROJECT_ROOT / "models" / "yolo11n.pt",
        PROJECT_ROOT / "yolo11n.pt",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return "yolo11n.pt"


def _resolve_default_helmet_model() -> Optional[str]:
    candidates = [
        PROJECT_ROOT / "models" / "helmet_yolov8.pt",
        PROJECT_ROOT / "models" / "helmet_detector.pt",
        PROJECT_ROOT / "models" / "helmet_yolov8n_tsr.pt",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


class MotorcycleHelmetDetector:
    """High-accuracy motorcycle detector paired with cropped-head helmet classification."""

    PERSON_CLASS = 0
    BICYCLE_CLASS = 1
    MOTORCYCLE_CLASS = 3

    def __init__(
        self,
        vehicle_model_path: Optional[str | Path] = None,
        helmet_model_path: Optional[str | Path] = None,
        imgsz: int = 960,
        moto_conf: float = 0.25,
        low_moto_with_rider_conf: float = 0.16,
        person_conf: float = 0.30,
        bicycle_conf: float = 0.30,
        helmet_conf: float = 0.22,
        nms_iou: float = 0.52,
        nested_iomin: float = 0.85,
        min_box_size: int = 16,
        device: Optional[str] = None,
    ) -> None:
        self.vehicle_model_path = (
            str(vehicle_model_path) if vehicle_model_path else _resolve_default_vehicle_model()
        )
        resolved_helmet = (
            str(helmet_model_path) if helmet_model_path else _resolve_default_helmet_model()
        )
        self.helmet_model_path = resolved_helmet

        self.vehicle_model = YOLO(self.vehicle_model_path)
        self.helmet_model = YOLO(self.helmet_model_path) if self.helmet_model_path else None

        self.imgsz = imgsz
        self.moto_conf = moto_conf
        self.low_moto_with_rider_conf = low_moto_with_rider_conf
        self.person_conf = person_conf
        self.bicycle_conf = bicycle_conf
        self.helmet_conf = helmet_conf
        self.nms_iou = nms_iou
        self.nested_iomin = nested_iomin
        self.min_box_size = min_box_size
        self.device = device

    @staticmethod
    def _is_rider_for_vehicle(person_box: BBox, vehicle_box: BBox) -> bool:
        """Check whether a detected person is plausibly riding/sitting on the two-wheeler."""
        px1, py1, px2, py2 = person_box
        vx1, vy1, vx2, vy2 = vehicle_box
        pw = max(1, px2 - px1)
        ph = max(1, py2 - py1)
        vw = max(1, vx2 - vx1)
        vh = max(1, vy2 - vy1)

        p_cx = (px1 + px2) * 0.5
        horiz_margin = max(12.0, vw * 0.30)
        if not (vx1 - horiz_margin <= p_cx <= vx2 + horiz_margin):
            return False

        # Horizontal overlap relative to narrower box
        inter_x = max(0, min(px2, vx2) - max(px1, vx1))
        if inter_x / min(pw, vw) < 0.25:
            return False

        # Rider sits above or overlaps the upper/middle part of the motorcycle
        vert_margin = max(15.0, vh * 0.35)
        if py2 < vy1 - vert_margin or py1 > vy2:
            return False

        # Filter out people standing completely far below/to the side
        if ph > vh * 3.5 and compute_iou(person_box, vehicle_box) < 0.05:
            return False

        return True

    def _assign_riders_one_to_one(
        self,
        vehicles: List[Tuple[BBox, float, str]],
        persons: List[Tuple[BBox, float]],
    ) -> Dict[int, BBox]:
        """Assign each detected person to at most one best-matching motorcycle."""
        pairs: List[Tuple[float, int, int]] = []
        for v_idx, (v_box, _, _) in enumerate(vehicles):
            vx1, vy1, vx2, vy2 = v_box
            v_cx = (vx1 + vx2) * 0.5
            vw = max(1.0, vx2 - vx1)
            for p_idx, (p_box, p_conf) in enumerate(persons):
                if not self._is_rider_for_vehicle(p_box, v_box):
                    continue
                iou = compute_iou(p_box, v_box)
                px1, py1, px2, py2 = p_box
                p_cx = (px1 + px2) * 0.5
                center_dist = abs(p_cx - v_cx) / vw
                # Prefer strong IoU & tight horizontal alignment
                score = iou * 2.5 + p_conf - center_dist * 0.75
                pairs.append((score, v_idx, p_idx))

        pairs.sort(key=lambda x: x[0], reverse=True)
        assigned_vehicles: Dict[int, BBox] = {}
        used_persons: set[int] = set()
        for _, v_idx, p_idx in pairs:
            if v_idx in assigned_vehicles or p_idx in used_persons:
                continue
            assigned_vehicles[v_idx] = persons[p_idx][0]
            used_persons.add(p_idx)
        return assigned_vehicles

    def _deduplicate_candidates(
        self, candidates: List[Tuple[BBox, float, str]]
    ) -> List[Tuple[BBox, float, str]]:
        """Suppress overlapping/nested duplicate boxes while keeping distinct adjacent bikes."""
        ordered = sorted(candidates, key=lambda c: c[1], reverse=True)
        kept: List[Tuple[BBox, float, str]] = []
        for box, conf, src in ordered:
            x1, y1, x2, y2 = box
            if (x2 - x1) < self.min_box_size or (y2 - y1) < self.min_box_size:
                continue
            duplicate = False
            for k_box, _, _ in kept:
                if (
                    compute_iou(box, k_box) >= self.nms_iou
                    or compute_iomin(box, k_box) >= self.nested_iomin
                ):
                    duplicate = True
                    break
            if not duplicate:
                kept.append((box, conf, src))
        return kept

    @staticmethod
    def _normalize_helmet_label(raw_name: str) -> Optional[str]:
        norm = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
        if "without" in norm or norm.startswith("no_") or "nohelmet" in norm:
            return "no_helmet"
        if "with" in norm or "helmet" in norm:
            return "helmet"
        return None

    def classify_rider_helmet(
        self, frame: np.ndarray, rider_bbox: BBox
    ) -> Tuple[str, Optional[bool], float, Optional[BBox]]:
        """Run helmet detection on an upscaled crop of the rider's head/upper body."""
        if self.helmet_model is None:
            return "no_rider", None, 0.0, None

        h, w = frame.shape[:2]
        rx1, ry1, rx2, ry2 = rider_bbox
        rw = max(1, rx2 - rx1)
        rh = max(1, ry2 - ry1)

        cx1 = max(0, int(rx1 - rw * 0.35))
        cy1 = max(0, int(ry1 - rh * 0.30))
        cx2 = min(w, int(rx2 + rw * 0.35))
        cy2 = min(h, int(ry1 + rh * 0.65))

        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return "no_rider", None, 0.0, None

        ch, cw = crop.shape[:2]
        scale = min(4.0, max(1.0, 224.0 / max(ch, cw)))
        if scale > 1.05:
            crop_input = cv2.resize(
                crop,
                (int(round(cw * scale)), int(round(ch * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            crop_input = crop
            scale = 1.0

        predict_kwargs: Dict[str, Any] = {
            "imgsz": 320,
            "conf": self.helmet_conf,
            "verbose": False,
        }
        if self.device:
            predict_kwargs["device"] = self.device

        res = self.helmet_model.predict(crop_input, **predict_kwargs)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return "no_rider", None, 0.0, None

        best_status: Optional[str] = None
        best_conf = 0.0
        best_score = -1.0
        best_hbox: Optional[BBox] = None

        crop_up_h = crop_input.shape[0]
        for box in res.boxes:
            cls_id = int(box.cls[0])
            raw_label = str(self.helmet_model.names.get(cls_id, ""))
            status = self._normalize_helmet_label(raw_label)
            if status is None:
                continue

            conf = float(box.conf[0])
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            # Slightly prefer detections positioned in the upper head region of the crop
            head_y_ratio = ((by1 + by2) * 0.5) / max(1.0, crop_up_h)
            head_bonus = 0.10 if head_y_ratio <= 0.70 else 0.0
            score = conf + head_bonus

            if score > best_score:
                best_score = score
                best_conf = conf
                best_status = status
                best_hbox = (
                    max(0, int(round(cx1 + bx1 / scale))),
                    max(0, int(round(cy1 + by1 / scale))),
                    min(w, int(round(cx1 + bx2 / scale))),
                    min(h, int(round(cy1 + by2 / scale))),
                )

        if best_status is None:
            return "no_rider", None, 0.0, None

        has_helmet = best_status == "helmet"
        return best_status, has_helmet, best_conf, best_hbox

    def detect(self, frame: np.ndarray) -> List[MotorcycleDetection]:
        """Detect motorcycles accurately in a frame and check rider helmet status."""
        base_conf = min(self.moto_conf, self.low_moto_with_rider_conf, self.person_conf, self.bicycle_conf)
        predict_kwargs: Dict[str, Any] = {
            "imgsz": self.imgsz,
            "conf": base_conf,
            "iou": 0.60,
            "classes": [self.PERSON_CLASS, self.BICYCLE_CLASS, self.MOTORCYCLE_CLASS],
            "verbose": False,
        }
        if self.device:
            predict_kwargs["device"] = self.device

        res = self.vehicle_model.predict(frame, **predict_kwargs)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        persons: List[Tuple[BBox, float]] = []
        bicycles: List[Tuple[BBox, float]] = []
        raw_motos: List[Tuple[BBox, float]] = []

        for box in res.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            b: BBox = (x1, y1, x2, y2)

            if cls_id == self.PERSON_CLASS and conf >= self.person_conf:
                persons.append((b, conf))
            elif cls_id == self.BICYCLE_CLASS and conf >= self.bicycle_conf:
                bicycles.append((b, conf))
            elif cls_id == self.MOTORCYCLE_CLASS:
                raw_motos.append((b, conf))

        candidates: List[Tuple[BBox, float, str]] = []

        # 1. Accept direct motorcycle detections (with rider confirmation boost for low-conf)
        for m_box, m_conf in raw_motos:
            has_nearby_rider = any(self._is_rider_for_vehicle(p_box, m_box) for p_box, _ in persons)
            if m_conf >= self.moto_conf:
                candidates.append((m_box, m_conf, "motorcycle"))
            elif has_nearby_rider and m_conf >= self.low_moto_with_rider_conf:
                # Boosted confidence because a rider is clearly seated on the low-conf motorcycle
                candidates.append((m_box, max(m_conf, self.moto_conf), "motorcycle"))

        # 2. Promote head-on/rear two-wheelers misclassified as 'bicycle' when ridden by a person
        for b_box, b_conf in bicycles:
            has_nearby_rider = any(self._is_rider_for_vehicle(p_box, b_box) for p_box, _ in persons)
            if not has_nearby_rider:
                continue
            already_moto = any(
                compute_iou(b_box, m_box) >= 0.35 or compute_iomin(b_box, m_box) >= 0.55
                for m_box, _, _ in candidates
            )
            if not already_moto:
                candidates.append((b_box, b_conf, "bicycle_rider_promoted"))

        deduped = self._deduplicate_candidates(candidates)
        rider_map = self._assign_riders_one_to_one(deduped, persons)

        detections: List[MotorcycleDetection] = []
        for idx, (m_box, m_conf, src) in enumerate(deduped):
            x1, y1, x2, y2 = m_box
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            rider_bbox = rider_map.get(idx)

            if rider_bbox is not None:
                h_status, has_helmet, h_conf, h_bbox = self.classify_rider_helmet(frame, rider_bbox)
                if h_status == "no_rider":
                    h_status = "unknown"
                    has_helmet = None
                    h_conf = 0.0
                detections.append(
                    MotorcycleDetection(
                        bbox=m_box,
                        center=center,
                        confidence=m_conf,
                        has_rider=True,
                        rider_bbox=rider_bbox,
                        helmet_status=h_status,
                        has_helmet=has_helmet,
                        helmet_confidence=h_conf,
                        helmet_bbox=h_bbox,
                        source_class=src,
                    )
                )
            else:
                detections.append(
                    MotorcycleDetection(
                        bbox=m_box,
                        center=center,
                        confidence=m_conf,
                        has_rider=False,
                        rider_bbox=None,
                        helmet_status="no_rider",
                        has_helmet=None,
                        helmet_confidence=0.0,
                        helmet_bbox=None,
                        source_class=src,
                    )
                )

        return detections
