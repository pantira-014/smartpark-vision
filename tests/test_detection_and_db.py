import tempfile
import unittest
from pathlib import Path

from counting.vehicle_counter import VehicleCounter
from database.database import SmartParkDatabase
from detection.detector import (
    MotorcycleDetection,
    MotorcycleHelmetDetector,
    compute_iomin,
    compute_iou,
)
from detection.tracker import VehicleTracker


class TestDatabaseAndTracker(unittest.TestCase):
    def test_database_sequential_ids_and_helmet_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = SmartParkDatabase(Path(tmpdir) / "test.db")
            db.upsert_motorcycle(
                vehicle_id="000",
                origin_type="parked",
                status="parked",
                helmet_status="no_rider",
                has_helmet=None,
                helmet_confidence=0.0,
                motorcycle_confidence=0.88,
                bbox=(400, 400, 520, 485),
                first_seen_frame=0,
                last_seen_frame=100,
                tracker_id=1,
            )
            db.upsert_motorcycle(
                vehicle_id="001",
                origin_type="entering",
                status="moving",
                helmet_status="helmet",
                has_helmet=True,
                helmet_confidence=0.85,
                motorcycle_confidence=0.79,
                bbox=(180, 350, 240, 460),
                first_seen_frame=12,
                last_seen_frame=90,
                tracker_id=2,
                helmet_votes_with=10,
                helmet_votes_without=1,
            )
            db.upsert_motorcycle(
                vehicle_id="002",
                origin_type="entering",
                status="moving",
                helmet_status="no_helmet",
                has_helmet=False,
                helmet_confidence=0.81,
                motorcycle_confidence=0.75,
                bbox=(200, 300, 260, 410),
                first_seen_frame=20,
                last_seen_frame=85,
                tracker_id=3,
                helmet_votes_with=0,
                helmet_votes_without=8,
            )
            db.log_event("002", 20, "helmet_violation", "no_helmet", 0.81, (200, 300, 260, 410))

            rows = db.get_all_motorcycles()
            self.assertEqual([r["vehicle_id"] for r in rows], ["000", "001", "002"])
            self.assertIsNone(rows[0]["has_helmet"])
            self.assertTrue(rows[1]["has_helmet"])
            self.assertFalse(rows[2]["has_helmet"])

            summary = db.get_summary()
            self.assertEqual(summary["total_motorcycles"], 3)
            self.assertEqual(summary["parked_origin_count"], 1)
            self.assertEqual(summary["entering_count"], 2)
            self.assertEqual(summary["with_helmet_count"], 1)
            self.assertEqual(summary["without_helmet_count"], 1)
            self.assertEqual(summary["no_rider_count"], 1)

            logs = db.get_logs("002")
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["event_type"], "helmet_violation")

    def test_tracker_parked_first_ids_and_helmet_voting(self):
        # Pass dummy object as detector since we feed update_from_detections directly
        tracker = VehicleTracker(
            detector=object(),  # type: ignore[arg-type]
            warmup_frames=4,
            parked_min_hits=3,
            confirm_frames=2,
        )

        # Two parked motorcycles present during warmup (0..3)
        parked_back = MotorcycleDetection(
            bbox=(300, 200, 350, 250),
            center=(325, 225),
            confidence=0.65,
            has_rider=False,
            helmet_status="no_rider",
        )
        parked_front = MotorcycleDetection(
            bbox=(400, 500, 500, 600),
            center=(450, 550),
            confidence=0.88,
            has_rider=False,
            helmet_status="no_rider",
        )

        for f in range(4):
            out = tracker.update_from_detections([parked_back, parked_front], frame_idx=f)

        # Front parked bike gets 000, back parked bike gets 001
        self.assertEqual([o["id"] for o in out], ["000", "001"])
        self.assertTrue(all(o["origin_type"] == "parked" for o in out))

        # Now an entering rider WITHOUT helmet rides in across frames 4..7
        for f in range(4, 8):
            dy = (f - 4) * 15
            rider_no_helmet = MotorcycleDetection(
                bbox=(180, 300 + dy, 230, 380 + dy),
                center=(205, 340 + dy),
                confidence=0.77,
                has_rider=True,
                rider_bbox=(185, 250 + dy, 225, 340 + dy),
                helmet_status="no_helmet",
                has_helmet=False,
                helmet_confidence=0.83,
            )
            out = tracker.update_from_detections([parked_back, parked_front, rider_no_helmet], frame_idx=f)

        records = {r["id"]: r for r in tracker.get_all_records()}
        self.assertEqual(sorted(records.keys()), ["000", "001", "002"])
        self.assertEqual(records["002"]["origin_type"], "entering")
        self.assertEqual(records["002"]["helmet_status"], "no_helmet")
        self.assertFalse(records["002"]["has_helmet"])

        # Another entering rider WITH helmet rides in across frames 8..11
        for f in range(8, 12):
            dy = (f - 8) * 15
            rider_helmet = MotorcycleDetection(
                bbox=(100, 260 + dy, 150, 340 + dy),
                center=(125, 300 + dy),
                confidence=0.81,
                has_rider=True,
                rider_bbox=(105, 210 + dy, 145, 300 + dy),
                helmet_status="helmet",
                has_helmet=True,
                helmet_confidence=0.87,
            )
            tracker.update_from_detections([parked_back, parked_front, rider_helmet], frame_idx=f)

        records = {r["id"]: r for r in tracker.get_all_records()}
        self.assertEqual(sorted(records.keys()), ["000", "001", "002", "003"])
        self.assertEqual(records["003"]["helmet_status"], "helmet")
        self.assertTrue(records["003"]["has_helmet"])

    def test_counter_with_string_ids_and_helmet_counts(self):
        counter = VehicleCounter(line_y=300)
        counter.update(
            [
                {"id": "000", "center": (200, 280), "helmet_status": "helmet"},
                {"id": "001", "center": (260, 320), "helmet_status": "no_helmet"},
            ]
        )
        res = counter.update(
            [
                {"id": "000", "center": (200, 315), "helmet_status": "helmet"},
                {"id": "001", "center": (260, 285), "helmet_status": "no_helmet"},
            ]
        )
        self.assertEqual(res["total_in"], 1)
        self.assertEqual(res["total_out"], 1)
        self.assertEqual(res["current_count"], 0)
        self.assertEqual(res["total_tracked"], 2)
        self.assertEqual(res["with_helmet"], 1)
        self.assertEqual(res["without_helmet"], 1)

    def test_iou_iomin_and_label_normalization(self):
        self.assertAlmostEqual(compute_iou((0, 0, 100, 100), (0, 0, 100, 100)), 1.0)
        self.assertAlmostEqual(compute_iomin((10, 10, 50, 50), (0, 0, 100, 100)), 1.0)
        self.assertEqual(MotorcycleHelmetDetector._normalize_helmet_label("With helmet"), "helmet")
        self.assertEqual(MotorcycleHelmetDetector._normalize_helmet_label("  Without helmet"), "no_helmet")


if __name__ == "__main__":
    unittest.main()
