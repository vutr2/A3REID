import numpy as np
from ultralytics import YOLO
from src.schemas import Detection
from pathlib import Path

PERSON_CLASS_ID = 0  # COCO class index of "person"


def boxes_to_detections(boxes_xyxy: np.ndarray, confidences: np.ndarray, class_ids: np.ndarray, frame_id: int,
                        frame_width: int, frame_height: int) -> list[Detection]:
    # Clip boxes to the image and drop boxes that become empty after clipping
    detections = []

    for box, confidence, class_id in zip(boxes_xyxy, confidences, class_ids):
        x1 = float(np.clip(box[0], 0, frame_width))
        y1 = float(np.clip(box[1], 0, frame_height))
        x2 = float(np.clip(box[2], 0, frame_width))
        y2 = float(np.clip(box[3], 0, frame_height))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append(Detection(
            frame_id=frame_id,
            bbox=(x1, y1, x2, y2),
            confidence=float(confidence),
            class_id=int(class_id),
        ))

    return detections


class PersonDetector:
    def __init__(self, model_path: str | Path = "yolo11s.pt", confidence: float = 0.1, iou_threshold: float = 0.7, imgsz: int = 640, device: str | int = "cpu"):
        #Validate model_path
        if not isinstance(model_path, (str, Path)):
            raise TypeError("Invalid model path type")

        if not str(model_path).strip():
            raise ValueError("Model path cannot be empty")

        #2. Validate confidence threshold
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")

        if not 0 <= iou_threshold <= 1:
            raise ValueError("Iou threshold must be between 0 and 1")

        if type(imgsz) is not int or imgsz <= 0:
            raise ValueError("Image size must be a positive integer")

        if type(device) is int:
            if device < 0:
                raise ValueError("GPU index must be non-negative")

        elif isinstance(device, str):
            valid_device = (
                device in ("cpu", "mps", "cuda")
                or device.isdigit()
                or (
                    device.startswith("cuda:")
                    and device[5:].isdigit()
                )
            )

            if not valid_device:
                raise ValueError(f"Invalid device: {device}")
        else:
            raise TypeError(f"Invalid Device type")
        #set parameter
        self.model_path = model_path
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device


        self.model = self.load_model()



    def load_model(self) -> YOLO:
        model = YOLO(self.model_path)

        return model

    def validate_frame(self, frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy array")

        if frame.size == 0:
            raise ValueError("Frame is empty")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Frame must have shape (H, W, 3), got {frame.shape}")

        if frame.dtype != np.uint8:
            raise ValueError(f"Frame must have uint8 data type, got {frame.dtype}")

    def predict(self, frame: np.ndarray, frame_id: int) -> list[Detection]:
        self.validate_frame(frame)

        if frame_id < 0:
            raise ValueError(f"frame_id must be >= 0, got {frame_id}")

        result = self.model.predict(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            classes=[PERSON_CLASS_ID],
            verbose=False,
        )[0]

        boxes = result.boxes
        height, width = frame.shape[:2]

        return boxes_to_detections(
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            boxes.cls.cpu().numpy(),
            frame_id,
            width,
            height,
        )
