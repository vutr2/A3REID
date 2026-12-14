from dataclasses import dataclass
import math

BBox = tuple[float, float, float, float]

def validate_box(bbox: BBox) -> None:
    if len(bbox) != 4:
        raise ValueError(f"bbox must have 4 values (x1, y1, x2, y2), got {len(bbox)}: {bbox}")

    for v in bbox:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"bbox values must be numbers, got {type(v).__name__}: {bbox}")
        if not math.isfinite(v):
            raise ValueError(f"bbox values must be finite, got {bbox}")

    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox must satisfy x2 > x1 and y2 > y1, got {bbox}")


def xyxy_to_xywh(bbox: BBox) -> BBox:
    validate_box(bbox)

    x1, y1, x2, y2 = bbox

    width = x2 - x1
    height = y2 - y1

    return x1, y1, width, height



def bbox_area(bbox: BBox) -> float:
    _, _, w, h = xyxy_to_xywh(bbox)
    return float(w * h)


@dataclass(frozen=True)
class Detection:

    frame_id: int
    bbox: BBox
    confidence: float
    class_id: int = 0

    def __post_init__(self):
        validate_box(self.bbox)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f'confidence must be in [0, 1], got {self.confidence}')
        if self.frame_id < 0:
            raise ValueError(f'Frame must be >= 0, got {self.frame_id}')
        


@dataclass(frozen=True)
class Track(Detection):

    track_id: int = 1

    def __post_init__(self):
        super().__post_init__()
        if self.track_id < 1:
            raise ValueError(f"track_id must be >= 1, got {self.track_id}")
