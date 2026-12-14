
import pytest

from src.schemas import (
    validate_box,
    xyxy_to_xywh,
    bbox_area,
    Detection,
    Track
)


def test_valid_bbox():

    assert validate_box(
        (10, 20, 100, 200)
    ) is None


@pytest.mark.parametrize("bbox", [
    (100, 20, 10, 200),
    (10, 200, 100, 20),
    (10, 20, 10, 200),
    (float("nan"), 20, 100, 200)
])
def test_invalid_bbox(bbox):

    with pytest.raises(ValueError):
        validate_box(bbox)


def test_xyxy_to_xywh():

    assert xyxy_to_xywh(
        (100, 50, 250, 300)
    ) == (100, 50, 150, 250)


def test_bbox_area():

    assert bbox_area(
        (100, 50, 250, 300)
    ) == 37500


def test_detection():

    detection = Detection(
        frame_id=0,
        bbox=(10, 20, 100, 200),
        confidence=0.95
    )

    assert detection.class_id == 0
    assert detection.frame_id == 0


def test_invalid_confidence():

    with pytest.raises(ValueError):

        Detection(
            frame_id=0,
            bbox=(10, 20, 100, 200),
            confidence=1.5
        )


def test_track():

    track = Track(
        frame_id=0,
        bbox=(10, 20, 100, 200),
        confidence=0.95,
        track_id=5
    )

    assert track.track_id == 5
    assert isinstance(track, Detection)


def test_invalid_track_id():

    with pytest.raises(ValueError):

        Track(
            frame_id=0,
            bbox=(10, 20, 100, 200),
            confidence=0.95,
            track_id=-1
        )