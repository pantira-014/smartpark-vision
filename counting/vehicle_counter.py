class VehicleCounter:
    def __init__(self, line_y):
        self.line_y = line_y
        self.previous_positions = {}
        self.counted_ids = set()
        self.seen_vehicles = {}

        self.total_in = 0
        self.total_out = 0

    def update(self, vehicles):
        for vehicle in vehicles:
            track_id = vehicle["id"]
            center_y = vehicle["center"][1]
            self.seen_vehicles[track_id] = {
                "origin_type": vehicle.get("origin_type", "entering"),
                "status": vehicle.get("status", "moving"),
                "helmet_status": vehicle.get("helmet_status", "no_rider"),
            }

            if track_id not in self.previous_positions:
                self.previous_positions[track_id] = center_y
                continue

            previous_y = self.previous_positions[track_id]

            if track_id not in self.counted_ids:

                if previous_y < self.line_y <= center_y:
                    self.total_in += 1
                    self.counted_ids.add(track_id)

                elif previous_y > self.line_y >= center_y:
                    self.total_out += 1
                    self.counted_ids.add(track_id)

            self.previous_positions[track_id] = center_y

        with_helmet = sum(
            1 for v in self.seen_vehicles.values() if v["helmet_status"] == "helmet"
        )
        without_helmet = sum(
            1 for v in self.seen_vehicles.values() if v["helmet_status"] == "no_helmet"
        )

        return {
            "total_in": self.total_in,
            "total_out": self.total_out,
            "current_count": self.total_in - self.total_out,
            "total_tracked": len(self.seen_vehicles),
            "with_helmet": with_helmet,
            "without_helmet": without_helmet,
        }
    