import hashlib
import json

import numpy as np
import pytest

from scripts.analyze_data import (
    sample_frame_indices,
    create_contact_sheet,
    compute_sha256,
    save_json
)


def test_sample_frame_indices():

    assert sample_frame_indices(100, 4) == [0, 33, 66, 99]


def test_single_sample():

    assert sample_frame_indices(100, 1) == [0]


def test_insufficient_frames():

    assert sample_frame_indices(3, 8) == [0, 1, 2]


def test_invalid_frame_count():

    with pytest.raises(ValueError):
        sample_frame_indices(0, 8)


def test_invalid_sample_count():

    with pytest.raises(ValueError):
        sample_frame_indices(100, 0)


def test_contact_sheet():

    frames = {
        i: np.zeros(
            (720, 1270, 3),
            dtype=np.uint8
        )
        for i in range(8)
    }

    sheet = create_contact_sheet(frames)

    assert sheet.shape == (408, 1280, 3)

    assert sheet.dtype == np.uint8


def test_sha256(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_bytes(b"abc")

    expected = hashlib.sha256(b"abc").hexdigest()

    assert compute_sha256(path) == expected


def test_save_json(tmp_path):

    path = tmp_path / "reports" / "test.json"

    data = {"frame_count": 1283}

    save_json(data, path)

    assert path.exists()

    assert json.loads(path.read_text()) == data