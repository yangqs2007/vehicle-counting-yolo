from ultralytics import YOLO


class VehicleDetector:
    def __init__(self, weights, confidence=0.35, iou=0.5, device="cpu"):
        self.model = YOLO(weights)
        self.confidence = confidence
        self.iou = iou
        self.device = device

    def track(self, frame):
        """
        对当前帧进行检测和跟踪。
        返回 Ultralytics 的结果对象。
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            verbose=False
        )
        return results[0]
