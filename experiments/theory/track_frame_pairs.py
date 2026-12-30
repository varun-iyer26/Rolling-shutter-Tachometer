"""Follow corners between consecutive frames of a camera archive of the TII racing dataset.

    python track_frame_pairs.py camera_flight-02a-ellipse.zip

The archive is the file ``camera_<flight>.zip`` inside the dataset release. New corners are
detected in every frame and followed to the next one with a pyramidal Lucas-Kanade tracker; those
that return to within 0.5 px in a backward pass are kept. The output is
``$RSTACH_DATA/tracks/frame_pairs/<flight>.npz`` in the format described in
``recorded_tracks.py``. Nothing is unpacked to disk.
"""

import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np
from recorded_tracks import DATA

LUCAS_KANADE = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 40, 0.002), minEigThreshold=1e-4)


def read_frames(archive):
    """Yield (time stamp in us, gray image) in frame order; names are ``<number>_<stamp>.jpg``."""
    with zipfile.ZipFile(archive) as z:
        names = sorted((Path(name).name, name) for name in z.namelist() if name.endswith(".jpg"))
        for base, name in names:
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            yield int(Path(base).stem.split("_")[1]), image


def follow_corners(first, second):
    """Corners of one frame followed to the next.

    Parameters
    ----------
    first, second : ndarray, uint8
        Gray images.

    Returns
    -------
    ndarray, shape (n, 5)
        Column and row in the first frame, column and row in the second frame, and largest
        coordinate of the forward-backward error (px).
    """
    p = cv2.goodFeaturesToTrack(first, 450, 0.004, 9, blockSize=5)
    if p is None or len(p) < 20:
        return np.empty((0, 5), np.float32)
    q, found, _ = cv2.calcOpticalFlowPyrLK(first, second, p, None, **LUCAS_KANADE)
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(second, first, q, None, **LUCAS_KANADE)
    error = np.abs(back - p).max((1, 2))
    good = (found[:, 0] == 1) & (found_back[:, 0] == 1) & (error < 0.5)
    return np.concatenate([p[good, 0], q[good, 0], error[good, None]], 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path, help="camera_<flight>.zip")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    flight = args.archive.stem.removeprefix("camera_")
    stamps = []
    tracks = []
    previous = None
    for stamp, image in read_frames(args.archive):
        if previous is not None:
            moved = follow_corners(previous, image)
            pair = np.full((len(moved), 1), len(stamps) - 1)
            tracks.append(np.concatenate([pair, moved], 1).astype(np.float32))
        stamps.append(stamp)
        previous = image
        if len(stamps) == args.max_frames:
            break
    out = DATA / "tracks" / "frame_pairs" / f"{flight}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, T=np.concatenate(tracks), ts=np.array(stamps))
    print(f"{out}: {len(stamps)} frames, {sum(map(len, tracks))} displacements")


if __name__ == "__main__":
    main()
