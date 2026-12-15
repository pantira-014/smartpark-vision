import numpy as np
from ultralytics import YOLO


class VehicleTracker:
    def __init__(self):
        self.model = YOLO("yolo11n.pt")

    def update(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[3],
            conf=0.35,
            verbose=False
        )

        tracked_vehicles = []
        #fff

        for result in results:
            if result.boxes is None or result.boxes.id is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, box)

                tracked_vehicles.append({
                    "id": track_id,
                    "bbox": (x1, y1, x2, y2),
                    "center": (
                        (x1 + x2) // 2,
                        (y1 + y2) // 2
                    )
                })

        return tracked_vehicles