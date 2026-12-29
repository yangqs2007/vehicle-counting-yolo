from collections import defaultdict


class LineCounter:
    def __init__(self, line_start, line_end, tolerance=8):
        self.line_start = line_start
        self.line_end = line_end
        self.tolerance = tolerance

        # 每个车辆 ID 的上一帧位置和状态
        self.track_history = {}

        # 已计数的车辆，防止重复统计
        self.counted_ids = set()

        # 按方向和车型统计
        self.counts = {
            "up": defaultdict(int),
            "down": defaultdict(int)
        }

        # 记录每次越线事件
        self.events = []

    def _side(self, point):
        """
        判断点位于计数线的哪一侧。
        使用叉积计算。
        """
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        x, y = point

        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)

        if cross > self.tolerance:
            return 1
        elif cross < -self.tolerance:
            return -1
        return 0

    def update(self, track_id, center, vehicle_name, frame_index):
        """
        更新一辆车的位置并判断是否越线。
        """
        current_side = self._side(center)

        if track_id not in self.track_history:
            self.track_history[track_id] = {
                "center": center,
                "side": current_side
            }
            return None

        previous = self.track_history[track_id]
        previous_side = previous["side"]

        # 更新当前位置
        self.track_history[track_id]["center"] = center
        self.track_history[track_id]["side"] = current_side

        # 车辆从一侧移动到另一侧，并且尚未计数
        if (
            previous_side != 0
            and current_side != 0
            and previous_side != current_side
            and track_id not in self.counted_ids
        ):
            # 从负侧到正侧：up
            # 从正侧到负侧：down
            direction = "up" if current_side > previous_side else "down"

            self.counts[direction][vehicle_name] += 1
            self.counted_ids.add(track_id)

            event = {
                "frame": frame_index,
                "track_id": track_id,
                "vehicle_type": vehicle_name,
                "direction": direction,
                "center_x": center[0],
                "center_y": center[1]
            }
            self.events.append(event)
            return event

        return None

    def remove_lost_tracks(self, active_ids):
        """
        清理已经离开画面的车辆轨迹。
        """
        for track_id in list(self.track_history.keys()):
            if track_id not in active_ids:
                self.track_history.pop(track_id, None)

    def total_count(self):
        """
        返回总数量。
        """
        return sum(self.counts["up"].values()) + sum(self.counts["down"].values())

    def classwise_count(self):
        """
        返回按车型统计的结果。
        """
        result = {}
        vehicle_types = set(self.counts["up"].keys()) | set(self.counts["down"].keys())

        for vehicle_type in vehicle_types:
            result[vehicle_type] = {
                "up": self.counts["up"].get(vehicle_type, 0),
                "down": self.counts["down"].get(vehicle_type, 0),
                "total": (
                    self.counts["up"].get(vehicle_type, 0)
                    + self.counts["down"].get(vehicle_type, 0)
                )
            }

        return result
