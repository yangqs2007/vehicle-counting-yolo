import os
import csv
import yaml
import cv2

from src.detector import VehicleDetector
from src.line_counter import LineCounter
from src.visualizer import Visualizer
from src.report import plot_vehicle_statistics


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()

    video_config = config["video"]
    model_config = config["model"]
    vehicle_classes = {
        int(k): v for k, v in config["vehicle_classes"].items()
    }
    counter_config = config["counter"]
    display_config = config["display"]

    source = video_config["source"]
    output_video = video_config["output_video"]
    output_csv = video_config["output_csv"]

    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    detector = VehicleDetector(
        weights=model_config["weights"],
        confidence=model_config["confidence"],
        iou=model_config["iou"],
        device=model_config["device"]
    )

    counter = LineCounter(
        line_start=tuple(counter_config["line_start"]),
        line_end=tuple(counter_config["line_end"]),
        tolerance=counter_config["line_tolerance"]
    )

    visualizer = Visualizer(
        line_start=tuple(counter_config["line_start"]),
        line_end=tuple(counter_config["line_end"])
    )

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频：{source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if display_config["save_video"]:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            output_video,
            fourcc,
            fps,
            (width, height)
        )

    frame_index = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_index += 1

        result = detector.track(frame)

        active_ids = set()

        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy().astype(int)
            classes = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()

            for box, track_id, class_id, confidence in zip(
                boxes, ids, classes, confidences
            ):
                # 只统计配置中指定的车辆类别
                if class_id not in vehicle_classes:
                    continue

                vehicle_name = vehicle_classes[class_id]
                active_ids.add(track_id)

                center_x = (box[0] + box[2]) / 2
                center_y = (box[1] + box[3]) / 2

                event = counter.update(
                    track_id=track_id,
                    center=(center_x, center_y),
                    vehicle_name=vehicle_name,
                    frame_index=frame_index
                )

                visualizer.draw_vehicle(
                    frame,
                    box,
                    track_id,
                    vehicle_name,
                    confidence
                )

                if event is not None:
                    print(
                        f"Frame {event['frame']}: "
                        f"ID={event['track_id']}, "
                        f"{event['vehicle_type']}, "
                        f"direction={event['direction']}"
                    )

        counter.remove_lost_tracks(active_ids)

        visualizer.draw_line(frame)
        visualizer.draw_statistics(frame, counter)

        if display_config["save_snapshot"]:
            if frame_index % display_config["snapshot_interval"] == 0:
                snapshot_path = (
                    f"data/outputs/snapshot_{frame_index}.jpg"
                )
                cv2.imwrite(snapshot_path, frame)

        if writer is not None:
            writer.write(frame)

        if display_config["show_window"]:
            cv2.imshow("Vehicle Counting", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()

    if writer is not None:
        writer.release()

    cv2.destroyAllWindows()

    # 保存越线事件
    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "frame",
            "track_id",
            "vehicle_type",
            "direction",
            "center_x",
            "center_y"
        ]
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(counter.events)

    # 生成统计图表
    plot_vehicle_statistics(
        output_csv,
        "data/outputs/vehicle_statistics.png"
    )

    print("\n统计结果：")
    print(counter.classwise_count())
    print(f"总车辆数：{counter.total_count()}")
    print(f"事件记录已保存到：{output_csv}")


if __name__ == "__main__":
    main()
