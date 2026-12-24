"""Local vehicle detection helpers for Dahua camera snapshots."""

from __future__ import annotations

from typing import Any


VEHICLE_CLASS_IDS = (2, 3, 5, 7)


class VehicleDetector:
    def __init__(self, model_name: str = "yolo11n.pt", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self.model: Any = None

    def detect(self, image_bytes: bytes) -> list[dict[str, Any]]:
        import cv2
        import numpy as np
        from ultralytics import YOLO

        if self.model is None:
            self.model = YOLO(self.model_name)

        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            raise ValueError("Vehicle detection received an unreadable image.")

        results = self.model.predict(
            image,
            imgsz=640,
            conf=0.25,
            classes=list(VEHICLE_CLASS_IDS),
            device=self.device,
            max_det=30,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        names = getattr(result, "names", {})
        detections: list[dict[str, Any]] = []
        for box in boxes:
            coords = box.xyxy[0].tolist()
            class_id = int(box.cls[0].item())
            detections.append(
                {
                    "box": [float(value) for value in coords],
                    "confidence": float(box.conf[0].item()),
                    "class_id": class_id,
                    "label": str(names.get(class_id, class_id)),
                }
            )
        return detections


def detection_is_in_zone(
    detection: dict[str, Any],
    zone: dict[str, float] | None,
    image_width: int,
    image_height: int,
) -> bool:
    if zone is None:
        return True

    x1, y1, x2, y2 = detection["box"]
    center_x = ((x1 + x2) / 2) / max(image_width, 1)
    center_y = ((y1 + y2) / 2) / max(image_height, 1)
    return (
        zone["x"] <= center_x <= zone["x"] + zone["width"]
        and zone["y"] <= center_y <= zone["y"] + zone["height"]
    )


def estimate_motion(frame_detections: list[list[dict[str, Any]]]) -> str:
    tracked: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None
    for detections in frame_detections:
        if not detections:
            continue
        if previous is None:
            selected = max(
                detections,
                key=lambda item: (item["box"][2] - item["box"][0])
                * (item["box"][3] - item["box"][1]),
            )
        else:
            prev_x = (previous["box"][0] + previous["box"][2]) / 2
            prev_y = (previous["box"][1] + previous["box"][3]) / 2
            matching = [
                item for item in detections
                if item["class_id"] == previous["class_id"]
            ] or detections
            selected = min(
                matching,
                key=lambda item: (
                    ((item["box"][0] + item["box"][2]) / 2 - prev_x) ** 2
                    + ((item["box"][1] + item["box"][3]) / 2 - prev_y) ** 2
                ),
            )
        tracked.append(selected)
        previous = selected

    if len(tracked) < 2:
        return "unknown"

    first, last = tracked[0]["box"], tracked[-1]["box"]
    first_x, first_y = (first[0] + first[2]) / 2, (first[1] + first[3]) / 2
    last_x, last_y = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2
    dx, dy = last_x - first_x, last_y - first_y
    first_area = max(1.0, (first[2] - first[0]) * (first[3] - first[1]))
    last_area = max(1.0, (last[2] - last[0]) * (last[3] - last[1]))

    if abs(dx) >= 18 or abs(dy) >= 18:
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"
    if last_area >= first_area * 1.2:
        return "approaching"
    if last_area <= first_area / 1.2:
        return "receding"
    return "stationary"
