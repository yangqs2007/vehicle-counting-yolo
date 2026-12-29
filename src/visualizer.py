import cv2


class Visualizer:
    def __init__(self, line_start, line_end):
        self.line_start = line_start
        self.line_end = line_end

    def draw_line(self, frame):
        cv2.line(
            frame,
            self.line_start,
            self.line_end,
            (0, 0, 255),
            3
        )
        cv2.putText(
            frame,
            "Counting Line",
            (self.line_start[0], self.line_start[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )
        return frame

    def draw_statistics(self, frame, counter):
        """
        在画面左上角绘制统计信息。
        """
        y = 30
        cv2.putText(
            frame,
            f"Total: {counter.total_count()}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        y += 35
        cv2.putText(
            frame,
            f"Up: {sum(counter.counts['up'].values())}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        y += 30
        cv2.putText(
            frame,
            f"Down: {sum(counter.counts['down'].values())}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 255),
            2
        )

        classwise = counter.classwise_count()
        y += 35

        for vehicle_type, info in classwise.items():
            text = (
                f"{vehicle_type}: "
                f"up={info['up']}, down={info['down']}, "
                f"total={info['total']}"
            )
            cv2.putText(
                frame,
                text,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )
            y += 28

        return frame

    def draw_vehicle(self, frame, box, track_id, vehicle_name, confidence):
        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"#{track_id} {vehicle_name} {confidence:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # 车辆中心点
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        cv2.circle(
            frame,
            (center_x, center_y),
            4,
            (0, 0, 255),
            -1
        )

        return frame
