class VehicleCounter:
    def __init__(self, line_y):
        self.line_y = line_y
        self.previous_positions = {}
        self.counted_ids = set()

        self.total_in = 0
        self.total_out = 0

    def update(self, vehicles):
        for vehicle in vehicles:
            track_id = vehicle["id"]
            center_y = vehicle["center"][1]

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

        return {
            "total_in": self.total_in,
            "total_out": self.total_out,
            "current_count": self.total_in - self.total_out
        }
    