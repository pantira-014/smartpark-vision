import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from detection.detector import (
    BBox,
    MotorcycleDetection,
    MotorcycleHelmetDetector,
    compute_iou,
)


@dataclass
class _TrackState:
    """Internal state for a confirmed or warmup-candidate motorcycle track."""

    internal_id: int
    bbox: BBox
    center: Tuple[int, int]
    confidence: float
    first_seen_frame: int
    last_seen_frame: int
    vehicle_id: Optional[str] = None
    numeric_id: Optional[int] = None
    origin_type: str = "entering"  # 'parked' | 'entering'
    status: str = "moving"  # 'parked' | 'moving' | 'exited'
    anchor_bbox: Optional[BBox] = None
    anchor_center: Optional[Tuple[int, int]] = None
    hits: int = 1
    frames_lost: int = 0
    velocity: Tuple[float, float] = (0.0, 0.0)
    center_history: List[Tuple[int, int]] = field(default_factory=list)
    rider_hits: int = 0
    ever_had_rider: bool = False
    helmet_votes_with: int = 0
    helmet_votes_without: int = 0
    helmet_score_with: float = 0.0
    helmet_score_without: float = 0.0
    last_rider_bbox: Optional[BBox] = None
    last_helmet_bbox: Optional[BBox] = None
    last_has_rider: bool = False

    def __post_init__(self) -> None:
        if not self.center_history:
            self.center_history.append(self.center)
        if self.anchor_center is None:
            self.anchor_center = self.center
        if self.anchor_bbox is None:
            self.anchor_bbox = self.bbox

    @property
    def max_displacement(self) -> float:
        if not self.center_history:
            return 0.0
        x0, y0 = self.center_history[0]
        return max(math.hypot(cx - x0, cy - y0) for cx, cy in self.center_history)

    def predicted_bbox(self) -> BBox:
        if self.status == "parked" or self.frames_lost == 0:
            return self.bbox
        steps = min(self.frames_lost + 1, 5)
        dx = int(round(self.velocity[0] * steps))
        dy = int(round(self.velocity[1] * steps))
        x1, y1, x2, y2 = self.bbox
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def resolve_helmet(self) -> Tuple[str, Optional[bool], float]:
        total_votes = self.helmet_votes_with + self.helmet_votes_without
        if total_votes > 0:
            if self.helmet_score_with >= self.helmet_score_without:
                avg_conf = self.helmet_score_with / max(1, self.helmet_votes_with)
                return "helmet", True, round(avg_conf, 4)
            avg_conf = self.helmet_score_without / max(1, self.helmet_votes_without)
            return "no_helmet", False, round(avg_conf, 4)
        if self.ever_had_rider:
            return "unknown", None, 0.0
        return "no_rider", None, 0.0

    def to_output_dict(self) -> Dict[str, Any]:
        h_status, has_helmet, h_conf = self.resolve_helmet()
        return {
            "id": self.vehicle_id,
            "numeric_id": self.numeric_id,
            "tracker_id": self.internal_id,
            "bbox": self.bbox,
            "center": self.center,
            "confidence": round(self.confidence, 4),
            "origin_type": self.origin_type,
            "status": self.status,
            "has_rider": self.last_has_rider,
            "rider_bbox": self.last_rider_bbox,
            "helmet_status": h_status,
            "has_helmet": has_helmet,
            "helmet_confidence": h_conf,
            "helmet_bbox": self.last_helmet_bbox,
            "helmet_votes_with": self.helmet_votes_with,
            "helmet_votes_without": self.helmet_votes_without,
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
        }


class VehicleTracker:
    """
    Tracks motorcycles across frames and assigns sequential IDs (000, 001, 002, ...)
    starting from motorcycles already parked in the parking lot.
    """

    def __init__(
        self,
        detector: Optional[MotorcycleHelmetDetector] = None,
        warmup_frames: int = 12,
        parked_min_hits: int = 3,
        parked_displacement_px: float = 24.0,
        parked_sort_order: str = "front_to_back",
        confirm_frames: int = 5,
        max_lost_moving: int = 30,
        match_distance_px: float = 110.0,
    ) -> None:
        self.detector = detector if detector is not None else MotorcycleHelmetDetector()
        self.warmup_frames = max(1, int(warmup_frames))
        self.parked_min_hits = max(1, int(parked_min_hits))
        self.parked_displacement_px = float(parked_displacement_px)
        self.parked_sort_order = parked_sort_order
        self.confirm_frames = max(1, int(confirm_frames))
        self.max_lost_moving = max(1, int(max_lost_moving))
        self.match_distance_px = float(match_distance_px)

        self.frame_index: int = -1
        self._warmup_done: bool = False
        self._next_internal_id: int = 1
        self._next_vehicle_num: int = 0

        self._warmup_candidates: List[_TrackState] = []
        self._pending_tracks: List[_TrackState] = []
        self._confirmed_tracks: Dict[str, _TrackState] = {}

    @staticmethod
    def _format_id(num: int) -> str:
        return f"{num:03d}"

    def _allocate_vehicle_id(self) -> Tuple[int, str]:
        num = self._next_vehicle_num
        self._next_vehicle_num += 1
        return num, self._format_id(num)

    def _match_detections_to_tracks(
        self,
        detections: List[MotorcycleDetection],
        tracks: List[_TrackState],
        allow_distance_match: bool = True,
    ) -> Tuple[List[Tuple[int, int]], List[int]]:
        """Greedy optimal matching by IoU and predicted-center proximity."""
        if not detections or not tracks:
            return [], list(range(len(detections)))

        candidates: List[Tuple[float, int, int]] = []
        for t_idx, tr in enumerate(tracks):
            pred_box = tr.predicted_bbox()
            pred_cx = (pred_box[0] + pred_box[2]) * 0.5
            pred_cy = (pred_box[1] + pred_box[3]) * 0.5
            diag = max(
                25.0,
                math.hypot(pred_box[2] - pred_box[0], pred_box[3] - pred_box[1]),
            )
            max_dist = min(self.match_distance_px, max(45.0, diag * 1.1))

            for d_idx, det in enumerate(detections):
                iou = compute_iou(pred_box, det.bbox)
                dist = math.hypot(det.center[0] - pred_cx, det.center[1] - pred_cy)

                if tr.status == "parked":
                    anchor = tr.anchor_bbox or tr.bbox
                    anchor_iou = compute_iou(anchor, det.bbox)
                    a_cx, a_cy = tr.anchor_center or tr.center
                    anchor_dist = math.hypot(det.center[0] - a_cx, det.center[1] - a_cy)
                    if anchor_iou < 0.25 and anchor_dist > 32.0:
                        continue
                    score = anchor_iou * 3.0 + max(0.0, 1.0 - anchor_dist / 45.0)
                    candidates.append((score, t_idx, d_idx))
                else:
                    # A moving rider track must not drift onto an unmanned parked motorcycle
                    if tr.ever_had_rider and not det.has_rider and iou < 0.25:
                        continue
                    if iou >= 0.15:
                        score = iou * 3.0 + max(0.0, 1.0 - dist / max_dist)
                        candidates.append((score, t_idx, d_idx))
                    elif allow_distance_match and dist <= max_dist and tr.frames_lost <= 12:
                        # Helpful when fast rider jumps or bbox size changes between frames
                        score = max(0.0, 1.0 - dist / max_dist)
                        candidates.append((score, t_idx, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        matches: List[Tuple[int, int]] = []

        for _, t_idx, d_idx in candidates:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            matches.append((t_idx, d_idx))

        unmatched_dets = [i for i in range(len(detections)) if i not in matched_dets]
        return matches, unmatched_dets

    def _update_track_with_detection(
        self, tr: _TrackState, det: MotorcycleDetection, frame_idx: int
    ) -> None:
        dt = max(1, frame_idx - tr.last_seen_frame)
        vx = (det.center[0] - tr.center[0]) / dt
        vy = (det.center[1] - tr.center[1]) / dt
        tr.velocity = (0.6 * vx + 0.4 * tr.velocity[0], 0.6 * vy + 0.4 * tr.velocity[1])

        tr.bbox = det.bbox
        tr.center = det.center
        tr.confidence = max(tr.confidence, det.confidence)
        tr.last_seen_frame = frame_idx
        tr.hits += 1
        tr.frames_lost = 0
        tr.center_history.append(det.center)
        if len(tr.center_history) > 60:
            tr.center_history.pop(0)

        # Update status (parked vs moving)
        if tr.origin_type == "parked":
            # A parked bike stays 'parked' unless it clearly moves away from its parking anchor
            a_cx, a_cy = tr.anchor_center or tr.center
            dist_from_anchor = math.hypot(det.center[0] - a_cx, det.center[1] - a_cy)
            if dist_from_anchor > self.parked_displacement_px * 1.5 and det.has_rider:
                tr.status = "moving"
            else:
                tr.status = "parked"
                # Smoothly refine anchor bbox slightly while stationary
                if tr.hits <= 15:
                    tr.anchor_bbox = det.bbox
                    tr.anchor_center = det.center
        else:
            if tr.max_displacement <= self.parked_displacement_px and not det.has_rider and tr.hits >= 10:
                tr.status = "parked"
                tr.anchor_bbox = det.bbox
                tr.anchor_center = det.center
            else:
                tr.status = "moving"

        # Update rider & helmet voting
        tr.last_has_rider = det.has_rider
        tr.last_rider_bbox = det.rider_bbox
        tr.last_helmet_bbox = det.helmet_bbox

        if det.has_rider:
            tr.rider_hits += 1
            # For stationary parked vehicles, require sustained rider presence (>= 12 frames)
            # so a passing rider never contaminates an empty parked motorcycle.
            if tr.status != "parked" or tr.rider_hits >= 12:
                tr.ever_had_rider = True
                if det.helmet_status == "helmet" and det.helmet_confidence > 0.0:
                    tr.helmet_votes_with += 1
                    tr.helmet_score_with += det.helmet_confidence
                elif det.helmet_status == "no_helmet" and det.helmet_confidence > 0.0:
                    tr.helmet_votes_without += 1
                    tr.helmet_score_without += det.helmet_confidence

    def _new_track(self, det: MotorcycleDetection, frame_idx: int) -> _TrackState:
        tr = _TrackState(
            internal_id=self._next_internal_id,
            bbox=det.bbox,
            center=det.center,
            confidence=det.confidence,
            first_seen_frame=frame_idx,
            last_seen_frame=frame_idx,
        )
        self._next_internal_id += 1
        self._update_track_with_detection(tr, det, frame_idx)
        return tr

    def _sort_parked_key(self, tr: _TrackState) -> Tuple[float, float]:
        cx, cy = tr.anchor_center or tr.center
        if self.parked_sort_order == "top_to_bottom":
            return (float(cy), float(cx))
        # Default 'front_to_back': nearest to camera (largest y) first, then right-to-left
        return (-float(cy), -float(cx))

    def finalize_warmup(self) -> List[Dict[str, Any]]:
        """
        Assign initial sequential IDs (000, 001, 002, ...) starting from
        stationary motorcycles already parked in the parking lot.
        """
        if self._warmup_done:
            return []

        self._warmup_done = True
        observed_frames = max(1, self.frame_index + 1)
        min_hits_needed = min(self.parked_min_hits, observed_frames)
        parked_min_required = min(observed_frames, max(min_hits_needed, observed_frames // 2))
        max_start_frame = max(0, observed_frames // 2)

        parked_initial: List[_TrackState] = []
        moving_initial: List[_TrackState] = []
        still_pending: List[_TrackState] = []

        for tr in self._warmup_candidates:
            if tr.hits < min_hits_needed:
                if tr.frames_lost <= 3:
                    still_pending.append(tr)
                continue
            is_stationary = tr.max_displacement <= self.parked_displacement_px
            present_early = tr.first_seen_frame <= max_start_frame and tr.hits >= parked_min_required
            if is_stationary and present_early and not tr.ever_had_rider:
                tr.origin_type = "parked"
                tr.status = "parked"
                tr.anchor_bbox = tr.bbox
                tr.anchor_center = tr.center
                parked_initial.append(tr)
            elif tr.hits >= self.confirm_frames:
                tr.origin_type = "entering"
                tr.status = "moving"
                moving_initial.append(tr)
            else:
                still_pending.append(tr)

        parked_initial.sort(key=self._sort_parked_key)
        moving_initial.sort(key=lambda t: (t.first_seen_frame, t.internal_id))

        assigned: List[Dict[str, Any]] = []
        for tr in parked_initial:
            num, vid = self._allocate_vehicle_id()
            tr.numeric_id = num
            tr.vehicle_id = vid
            self._confirmed_tracks[vid] = tr
            assigned.append(tr.to_output_dict())

        for tr in moving_initial:
            num, vid = self._allocate_vehicle_id()
            tr.numeric_id = num
            tr.vehicle_id = vid
            self._confirmed_tracks[vid] = tr
            assigned.append(tr.to_output_dict())

        self._warmup_candidates.clear()
        self._pending_tracks.extend(still_pending)
        return assigned

    def update_from_detections(
        self, detections: List[MotorcycleDetection], frame_idx: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Update tracker state from precomputed frame detections."""
        self.frame_index = (self.frame_index + 1) if frame_idx is None else frame_idx

        # Warmup phase: discover all initially parked motorcycles in the parking lot
        if not self._warmup_done:
            matches, unmatched = self._match_detections_to_tracks(
                detections, self._warmup_candidates, allow_distance_match=True
            )
            matched_t = set()
            for t_idx, d_idx in matches:
                matched_t.add(t_idx)
                self._update_track_with_detection(
                    self._warmup_candidates[t_idx], detections[d_idx], self.frame_index
                )
            for t_idx, tr in enumerate(self._warmup_candidates):
                if t_idx not in matched_t:
                    tr.frames_lost += 1
            for d_idx in unmatched:
                self._warmup_candidates.append(
                    self._new_track(detections[d_idx], self.frame_index)
                )

            if self.frame_index >= self.warmup_frames - 1:
                self.finalize_warmup()
                return self.get_active_vehicles(include_parked=True)
            return []

        # Post-warmup phase: match against active confirmed tracks (parked + moving)
        confirmed_list = [
            tr for tr in self._confirmed_tracks.values() if tr.status != "exited"
        ]
        # Prefer matching moving tracks first or parked anchors cleanly
        matches, unmatched = self._match_detections_to_tracks(
            detections, confirmed_list, allow_distance_match=True
        )
        matched_t_indices = set()
        active_ids_this_frame: set[str] = set()

        for t_idx, d_idx in matches:
            matched_t_indices.add(t_idx)
            tr = confirmed_list[t_idx]
            self._update_track_with_detection(tr, detections[d_idx], self.frame_index)
            if tr.vehicle_id is not None:
                active_ids_this_frame.add(tr.vehicle_id)

        for t_idx, tr in enumerate(confirmed_list):
            if t_idx not in matched_t_indices:
                tr.frames_lost += 1
                tr.last_has_rider = False
                tr.last_rider_bbox = None
                tr.last_helmet_bbox = None
                if tr.origin_type == "entering" and tr.status == "moving":
                    if tr.frames_lost > self.max_lost_moving:
                        tr.status = "exited"

        # Match remaining unmatched detections against pending tracks
        remaining_dets = [detections[i] for i in unmatched]
        p_matches, p_unmatched = self._match_detections_to_tracks(
            remaining_dets, self._pending_tracks, allow_distance_match=True
        )
        matched_pending = set()
        for pt_idx, d_idx in p_matches:
            matched_pending.add(pt_idx)
            self._update_track_with_detection(
                self._pending_tracks[pt_idx], remaining_dets[d_idx], self.frame_index
            )

        still_pending: List[_TrackState] = []
        for pt_idx, ptr in enumerate(self._pending_tracks):
            if pt_idx not in matched_pending:
                ptr.frames_lost += 1
            if ptr.hits >= self.confirm_frames:
                # Check if this pending track actually belongs to an existing parked anchor
                # or a recently lost / turning moving track before allocating a new ID.
                reattached = False
                for existing in self._confirmed_tracks.values():
                    if existing.status == "exited":
                        continue
                    if existing.status == "parked":
                        anchor = existing.anchor_bbox or existing.bbox
                        if compute_iou(ptr.bbox, anchor) >= 0.35:
                            reattached = True
                            break
                    else:
                        dist = math.hypot(
                            ptr.center[0] - existing.center[0],
                            ptr.center[1] - existing.center[1],
                        )
                        if compute_iou(ptr.bbox, existing.bbox) >= 0.20 or dist <= 55.0:
                            # Merge helmet votes and resume the existing moving track
                            existing.bbox = ptr.bbox
                            existing.center = ptr.center
                            existing.last_seen_frame = ptr.last_seen_frame
                            existing.frames_lost = 0
                            existing.helmet_votes_with += ptr.helmet_votes_with
                            existing.helmet_votes_without += ptr.helmet_votes_without
                            existing.helmet_score_with += ptr.helmet_score_with
                            existing.helmet_score_without += ptr.helmet_score_without
                            if ptr.ever_had_rider:
                                existing.ever_had_rider = True
                            if existing.vehicle_id is not None:
                                active_ids_this_frame.add(existing.vehicle_id)
                            reattached = True
                            break

                if reattached:
                    continue

                # Confirm new motorcycle and assign next sequential ID (000, 001, 002...)
                num, vid = self._allocate_vehicle_id()
                ptr.numeric_id = num
                ptr.vehicle_id = vid
                ptr.origin_type = "entering"
                ptr.status = (
                    "parked"
                    if (ptr.max_displacement <= self.parked_displacement_px and not ptr.ever_had_rider and ptr.hits >= 15)
                    else "moving"
                )
                self._confirmed_tracks[vid] = ptr
                active_ids_this_frame.add(vid)
            elif ptr.frames_lost <= 5:
                still_pending.append(ptr)

        for d_idx in p_unmatched:
            det = remaining_dets[d_idx]
            new_ptr = self._new_track(det, self.frame_index)
            if self.confirm_frames <= 1:
                num, vid = self._allocate_vehicle_id()
                new_ptr.numeric_id = num
                new_ptr.vehicle_id = vid
                new_ptr.origin_type = "entering"
                new_ptr.status = "moving"
                self._confirmed_tracks[vid] = new_ptr
                active_ids_this_frame.add(vid)
            else:
                still_pending.append(new_ptr)

        self._pending_tracks = still_pending

        return [
            self._confirmed_tracks[vid].to_output_dict()
            for vid in sorted(active_ids_this_frame)
        ]

    def update(self, frame: np.ndarray, frame_idx: Optional[int] = None) -> List[Dict[str, Any]]:
        """Detect motorcycles & helmets in the frame and return tracked vehicle dicts."""
        detections = self.detector.detect(frame)
        return self.update_from_detections(detections, frame_idx=frame_idx)

    def flush(self) -> List[Dict[str, Any]]:
        """Finalize warmup if video ended earlier than warmup_frames."""
        if not self._warmup_done and self._warmup_candidates:
            self.finalize_warmup()
        return self.get_all_records()

    def get_active_vehicles(self, include_parked: bool = True) -> List[Dict[str, Any]]:
        results = []
        for vid in sorted(self._confirmed_tracks.keys()):
            tr = self._confirmed_tracks[vid]
            if tr.status == "exited":
                continue
            if not include_parked and tr.status == "parked":
                continue
            results.append(tr.to_output_dict())
        return results

    def get_all_records(self) -> List[Dict[str, Any]]:
        """Return all confirmed motorcycles ordered by ID (000, 001, 002, ...)."""
        return [
            self._confirmed_tracks[vid].to_output_dict()
            for vid in sorted(self._confirmed_tracks.keys())
        ]
