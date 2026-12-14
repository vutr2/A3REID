import pytest

from src.mot_io import filter_frames, group_by_frame, group_by_id, read_mot, write_mot
from src.schemas import Track


def make_track(frame_id: int, track_id: int, bbox=(10.0, 20.0, 50.0, 120.0), confidence: float = 0.9) -> Track:
    return Track(frame_id=frame_id, bbox=bbox, confidence=confidence, track_id=track_id)


def test_write_then_read(tmp_path):

    tracks = [make_track(0, 1), make_track(0, 2, (100.0, 100.0, 140.0, 220.0)), make_track(5, 1)]
    path = tmp_path / "tracks.txt"

    write_mot(tracks, path)
    loaded = read_mot(path)

    assert len(loaded) == 3
    assert loaded[0].frame_id == 0
    assert loaded[0].bbox == pytest.approx((10.0, 20.0, 50.0, 120.0))
    assert {t.track_id for t in loaded} == {1, 2}


def test_mot_frames_start_at_one(tmp_path):

    path = tmp_path / "tracks.txt"
    write_mot([make_track(0, 7)], path)

    assert path.read_text().startswith("1,7,10.00,20.00,40.00,100.00")


def test_gt_ignore_flag(tmp_path):

    path = tmp_path / "gt.txt"
    path.write_text("1,1,10,20,40,100,1,1,1\n1,2,10,20,40,100,0,1,1\n")

    gt = read_mot(path, is_gt=True)

    assert [t.track_id for t in gt] == [1]
    assert gt[0].confidence == 1.0


def test_invalid_line(tmp_path):

    path = tmp_path / "bad.txt"
    path.write_text("1,1,10,20\n")

    with pytest.raises(ValueError):
        read_mot(path)


def test_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):
        read_mot(tmp_path / "missing.txt")


def test_grouping_and_filter():

    tracks = [make_track(0, 1), make_track(1, 1), make_track(1, 2), make_track(4, 2)]

    assert set(group_by_frame(tracks)) == {0, 1, 4}
    assert [t.frame_id for t in group_by_id(tracks)[2]] == [1, 4]
    assert len(filter_frames(tracks, 1, 4)) == 2

    with pytest.raises(ValueError):
        filter_frames(tracks, 3, 3)
