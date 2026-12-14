import sys
from pathlib import Path
from contextlib import closing
from pprint import pprint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.video import (
    get_video_metadata,
    validate_data,
    iter_frame,
    extract_frame
)


def main():

    videos = sorted((PROJECT_ROOT / "data" / "videos").glob("*.mp4"))

    if not videos:
        raise FileNotFoundError("No videos found")

    for video in videos:

        print(f"\n{'=' * 50}")
        print(f"Testing: {video.name}")
        print("=" * 50)

        # Test 1: Validation
        print("\n[1] Video validation")

        assert validate_data(video)
        print("PASSED")

        # Test 2: Metadata
        print("\n[2] Video metadata")

        metadata = get_video_metadata(video)
        pprint(metadata)

        # Test 3: Frame generator
        print("\n[3] Frame generator")

        with closing(iter_frame(video)) as generator:

            frame_id, frame = next(generator)

            print("Frame ID:", frame_id)
            print("Frame shape:", frame.shape)
            print("Data type:", frame.dtype)

            assert frame_id == 0

        # Test 4: Frame extraction
        print("\n[4] Frame extraction")

        last = metadata["frame_count"] - 1
        indices = sorted({0, min(50, last), min(100, last)})
        frames = extract_frame(video, indices)

        assert set(frames.keys()) == set(indices)

        print("Extracted frames:", list(frames.keys()))
        print("PASSED")

    print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
