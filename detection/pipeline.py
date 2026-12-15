import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from database.database import DEFAULT_DB_PATH, SmartParkDatabase
from detection.detector import MotorcycleHelmetDetector
from detection.tracker import VehicleTracker


class SmartParkDetectionPipeline:
    """End-to-end motorcycle & helmet detection, parked-first tracking, and DB persistence."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        vehicle_model_path: Optional[str | Path] = None,
        helmet_model_path: Optional[str | Path] = None,
        warmup_frames: int = 12,
        imgsz: int = 960,
        parked_sort_order: str = "front_to_back",
    ) -> None:
        self.detector = MotorcycleHelmetDetector(
            vehicle_model_path=vehicle_model_path,
            helmet_model_path=helmet_model_path,
            imgsz=imgsz,
        )
        self.tracker = VehicleTracker(
            detector=self.detector,
            warmup_frames=warmup_frames,
            parked_sort_order=parked_sort_order,
        )
        self.db = SmartParkDatabase(db_path=db_path or DEFAULT_DB_PATH)

    @staticmethod
    def _save_snapshot(
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
        snapshot_dir: Path,
        vehicle_id: str,
    ) -> str:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x = max(12, int((x2 - x1) * 0.25))
        pad_y = max(12, int((y2 - y1) * 0.35))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        crop = frame[cy1:cy2, cx1:cx2]
        out_path = snapshot_dir / f"{vehicle_id}.jpg"
        if crop.size > 0:
            cv2.imwrite(str(out_path), crop)
        return str(out_path)

    @staticmethod
    def _draw_annotations(
        frame: np.ndarray,
        tracked: List[Dict[str, Any]],
        all_records: List[Dict[str, Any]],
    ) -> np.ndarray:
        vis = frame.copy()

        for item in tracked:
            vid = item["id"]
            x1, y1, x2, y2 = item["bbox"]
            h_status = item["helmet_status"]
            origin_type = item["origin_type"]

            if h_status == "helmet":
                color = (40, 200, 70)  # green
                h_text = f"HELMET {item['helmet_confidence']:.2f}"
            elif h_status == "no_helmet":
                color = (40, 50, 235)  # red
                h_text = f"NO HELMET {item['helmet_confidence']:.2f}"
            elif h_status == "unknown":
                color = (0, 185, 255)  # amber
                h_text = "RIDER (UNKNOWN)"
            else:
                color = (230, 160, 40) if origin_type == "parked" else (200, 200, 40)
                h_text = "PARKED" if item["status"] == "parked" else "NO RIDER"

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            if item.get("helmet_bbox"):
                hx1, hy1, hx2, hy2 = item["helmet_bbox"]
                cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), color, 2)

            label = f"ID {vid} | {h_text}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ly1 = max(0, y1 - th - 8)
            cv2.rectangle(vis, (x1, ly1), (x1 + tw + 8, ly1 + th + 6), color, -1)
            cv2.putText(
                vis,
                label,
                (x1 + 4, ly1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Summary HUD
        total = len(all_records)
        parked_cnt = sum(1 for r in all_records if r["origin_type"] == "parked")
        entering_cnt = total - parked_cnt
        helmet_cnt = sum(1 for r in all_records if r["helmet_status"] == "helmet")
        no_helmet_cnt = sum(1 for r in all_records if r["helmet_status"] == "no_helmet")

        hud_lines = [
            f"Total Motorcycles: {total}",
            f"Initial Parked: {parked_cnt} | Entering: {entering_cnt}",
            f"Helmet: {helmet_cnt} | No Helmet: {no_helmet_cnt}",
        ]
        cv2.rectangle(vis, (10, 10), (350, 82), (20, 20, 20), -1)
        for i, line in enumerate(hud_lines):
            cv2.putText(
                vis,
                line,
                (18, 30 + i * 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return vis

    def process_video(
        self,
        video_path: str | Path,
        output_video_path: Optional[str | Path] = None,
        snapshot_dir: Optional[str | Path] = None,
        reset_db: bool = True,
        max_frames: Optional[int] = None,
        db_sync_interval: int = 10,
    ) -> Dict[str, Any]:
        """Process a video file, detect & track motorcycles + helmets, and persist to SQLite."""
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        if reset_db:
            self.db.reset()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if output_video_path is not None:
            out_path = Path(output_video_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

        snap_path = Path(snapshot_dir) if snapshot_dir is not None else None

        seen_ids: set[str] = set()
        last_logged_helmet: Dict[str, str] = {}
        snapshots: Dict[str, str] = {}
        frame_buffer: List[np.ndarray] = []

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if max_frames is not None and frame_idx >= max_frames:
                    break

                tracked = self.tracker.update(frame, frame_idx=frame_idx)

                if not self.tracker._warmup_done:
                    if writer is not None:
                        frame_buffer.append(frame)
                    frame_idx += 1
                    continue

                # Flush any buffered warmup frames with finalized initial parked IDs
                if frame_buffer:
                    initial_active = self.tracker.get_active_vehicles(include_parked=True)
                    for buf_frame in frame_buffer:
                        annotated = self._draw_annotations(buf_frame, initial_active, initial_active)
                        writer.write(annotated)
                    frame_buffer.clear()

                # Save snapshots & log new arrivals / helmet status changes
                for item in tracked:
                    vid = item["id"]
                    if vid not in seen_ids:
                        seen_ids.add(vid)
                        if snap_path is not None:
                            snapshots[vid] = self._save_snapshot(
                                frame,
                                item["rider_bbox"] or item["bbox"],
                                snap_path,
                                vid,
                            )
                        self.db.upsert_motorcycle(
                            vehicle_id=vid,
                            tracker_id=item["tracker_id"],
                            origin_type=item["origin_type"],
                            status=item["status"],
                            helmet_status=item["helmet_status"],
                            has_helmet=item["has_helmet"],
                            helmet_confidence=item["helmet_confidence"],
                            motorcycle_confidence=item["confidence"],
                            bbox=item["bbox"],
                            first_seen_frame=item["first_seen_frame"],
                            last_seen_frame=item["last_seen_frame"],
                            helmet_votes_with=item["helmet_votes_with"],
                            helmet_votes_without=item["helmet_votes_without"],
                            snapshot_path=snapshots.get(vid),
                        )
                        event_type = (
                            "initial_parked"
                            if item["origin_type"] == "parked"
                            else "vehicle_detected"
                        )
                        self.db.log_event(
                            vehicle_id=vid,
                            frame_number=frame_idx,
                            event_type=event_type,
                            helmet_status=item["helmet_status"],
                            confidence=item["confidence"],
                            bbox=item["bbox"],
                        )
                        last_logged_helmet[vid] = item["helmet_status"]
                    else:
                        prev_h = last_logged_helmet.get(vid)
                        curr_h = item["helmet_status"]
                        if curr_h in ("helmet", "no_helmet") and curr_h != prev_h:
                            if snap_path is not None:
                                snapshots[vid] = self._save_snapshot(
                                    frame,
                                    item["rider_bbox"] or item["bbox"],
                                    snap_path,
                                    vid,
                                )
                            ev_type = (
                                "helmet_violation" if curr_h == "no_helmet" else "helmet_checked"
                            )
                            self.db.upsert_motorcycle(
                                vehicle_id=vid,
                                tracker_id=item["tracker_id"],
                                origin_type=item["origin_type"],
                                status=item["status"],
                                helmet_status=curr_h,
                                has_helmet=item["has_helmet"],
                                helmet_confidence=item["helmet_confidence"],
                                motorcycle_confidence=item["confidence"],
                                bbox=item["bbox"],
                                first_seen_frame=item["first_seen_frame"],
                                last_seen_frame=item["last_seen_frame"],
                                helmet_votes_with=item["helmet_votes_with"],
                                helmet_votes_without=item["helmet_votes_without"],
                                snapshot_path=snapshots.get(vid),
                            )
                            self.db.log_event(
                                vehicle_id=vid,
                                frame_number=frame_idx,
                                event_type=ev_type,
                                helmet_status=curr_h,
                                confidence=item["helmet_confidence"],
                                bbox=item["bbox"],
                            )
                            last_logged_helmet[vid] = curr_h

                all_records = self.tracker.get_all_records()

                if frame_idx % db_sync_interval == 0 and all_records:
                    self._sync_records(all_records, snapshots)

                if writer is not None:
                    annotated = self._draw_annotations(frame, tracked, all_records)
                    writer.write(annotated)

                frame_idx += 1

            # Handle videos shorter than warmup_frames and persist final state
            final_records = self.tracker.flush()
            if frame_buffer and writer is not None:
                for buf_frame in frame_buffer:
                    writer.write(self._draw_annotations(buf_frame, final_records, final_records))
                frame_buffer.clear()

            if final_records:
                self._sync_records(final_records, snapshots)
                for rec in final_records:
                    vid = rec["id"]
                    if vid not in seen_ids:
                        seen_ids.add(vid)
                        self.db.log_event(
                            vehicle_id=vid,
                            frame_number=max(0, frame_idx - 1),
                            event_type=(
                                "initial_parked"
                                if rec["origin_type"] == "parked"
                                else "vehicle_detected"
                            ),
                            helmet_status=rec["helmet_status"],
                            confidence=rec["confidence"],
                            bbox=rec["bbox"],
                        )
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        return {
            "frames_processed": frame_idx,
            "summary": self.db.get_summary(),
            "motorcycles": self.db.get_all_motorcycles(),
        }

    def _sync_records(
        self, records: List[Dict[str, Any]], snapshots: Dict[str, str]
    ) -> None:
        batch = []
        for rec in records:
            vid = rec["id"]
            batch.append(
                {
                    "vehicle_id": vid,
                    "tracker_id": rec["tracker_id"],
                    "origin_type": rec["origin_type"],
                    "status": rec["status"],
                    "helmet_status": rec["helmet_status"],
                    "has_helmet": rec["has_helmet"],
                    "helmet_confidence": rec["helmet_confidence"],
                    "motorcycle_confidence": rec["confidence"],
                    "bbox": rec["bbox"],
                    "first_seen_frame": rec["first_seen_frame"],
                    "last_seen_frame": rec["last_seen_frame"],
                    "helmet_votes_with": rec["helmet_votes_with"],
                    "helmet_votes_without": rec["helmet_votes_without"],
                    "snapshot_path": snapshots.get(vid),
                }
            )
        self.db.bulk_upsert_motorcycles(batch)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SmartPark Vision - Motorcycle & Helmet Detection Pipeline"
    )
    parser.add_argument(
        "--source",
        default="videos/3511f578-1b72-49ad-9685-b1709543a992.mp4",
        help="Path to input video file",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help="Path to SQLite database file",
    )
    parser.add_argument(
        "--save-video",
        default="runs/detect/smartpark_output.mp4",
        help="Path to save annotated output video (optional)",
    )
    parser.add_argument(
        "--snapshots",
        default="runs/snapshots",
        help="Directory to save cropped snapshots per motorcycle ID",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=12,
        help="Initial frames used to discover parked motorcycles first",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="YOLO inference image size",
    )
    args = parser.parse_args()

    pipeline = SmartParkDetectionPipeline(
        db_path=args.db,
        warmup_frames=args.warmup_frames,
        imgsz=args.imgsz,
    )
    result = pipeline.process_video(
        video_path=args.source,
        output_video_path=args.save_video,
        snapshot_dir=args.snapshots,
        reset_db=True,
    )

    print("=== Detection Summary ===")
    for k, v in result["summary"].items():
        print(f"  {k}: {v}")
    print("\n=== Motorcycles in Database ===")
    for m in result["motorcycles"]:
        print(
            f"  ID {m['vehicle_id']} | origin={m['origin_type']} | status={m['status']} "
            f"| helmet={m['helmet_status']} (conf={m['helmet_confidence']:.2f}) "
            f"| frames={m['first_seen_frame']}..{m['last_seen_frame']}"
        )


if __name__ == "__main__":
    main()
