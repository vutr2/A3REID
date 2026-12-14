import numpy as np
import pytest

from src.detector import PersonDetector, boxes_to_detections
from src.tracker import result_to_tracks


def test_boxes_are_clipped_to_image():

    detections = boxes_to_detections(
        np.array([[-5.0, 10.0, 50.0, 700.0]]), np.array([0.8]), np.array([0]),
        frame_id=3, frame_width=640, frame_height=480,
    )

    assert len(detections) == 1
    assert detections[0].bbox == (0.0, 10.0, 50.0, 480.0)
    assert detections[0].frame_id == 3


def test_empty_boxes_are_dropped():

    detections = boxes_to_detections(
        np.array([[700.0, 10.0, 800.0, 50.0]]), np.array([0.8]), np.array([0]),
        frame_id=0, frame_width=640, frame_height=480,
    )

    assert detections == []


def test_result_to_tracks():

    tracks = result_to_tracks(
        np.array([[10.0, 10.0, 50.0, 100.0], [0.0, 0.0, 5.0, 5.0]]),
        np.array([4.0, 9.0]), np.array([0.9, 1.2]),
        frame_id=1, frame_width=640, frame_height=480,
    )

    assert [t.track_id for t in tracks] == [4, 9]
    assert tracks[1].confidence == 1.0


@pytest.mark.parametrize("kwargs", [
    {"confidence": 1.5},
    {"iou_threshold": -0.1},
    {"imgsz": 0},
    {"device": "gpu"},
    {"model_path": ""},
])
def test_invalid_detector_arguments(kwargs):

    with pytest.raises((ValueError, TypeError)):
        PersonDetector(**kwargs)
