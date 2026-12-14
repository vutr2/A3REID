from pathlib import Path

import cv2
import numpy as np
import pytest

from src.video import (
    get_video_metadata,
    validate_data,
    iter_frame,
    extract_frame
)


@pytest.fixture
def sample_video(tmp_path):

    path = tmp_path / "sample.avi"

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (64, 48)
    )

    assert writer.isOpened()

    for i in range(10):

        frame = np.full(
            (48, 64, 3),
            i * 20,
            dtype=np.uint8
        )

        writer.write(frame)

    writer.release()

    return path


def test_metadata(sample_video):

    metadata = get_video_metadata(sample_video)

    assert metadata["width"] == 64
    assert metadata["height"] == 48
    assert metadata["frame_count"] == 10
    assert metadata["fps"] == pytest.approx(10)
    assert metadata["duration_sec"] == pytest.approx(1)
    assert metadata["size_mb"] > 0


def test_validate_video(sample_video):

    assert validate_data(sample_video) is True

    assert validate_data(
        "nonexistent.mp4"
    ) is False


def test_missing_video():

    with pytest.raises(FileNotFoundError):

        get_video_metadata("nonexistent.mp4")


def test_iter_frames(sample_video):

    frames = list(iter_frame(sample_video))

    assert len(frames) == 10

    assert frames[0][0] == 0

    assert frames[-1][0] == 9

    assert frames[0][1].shape == (48, 64, 3)


def test_extract_frames(sample_video):

    frames = extract_frame(
        sample_video,
        [0, 3, 9]
    )

    assert set(frames.keys()) == {0, 3, 9}