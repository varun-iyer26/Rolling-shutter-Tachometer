"""Persistent sparse feature tracks from a camera zip.

A track starts at a detected corner and is followed from frame to frame with pyramidal Lucas-Kanade,
always from its own sub-pixel position, so it keeps its identity until it fails the forward-backward
check. New corners fill empty image areas.
"""

import cv2
import numpy as np

from .tiidata import frames

LUCAS_KANADE = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 30, 0.003), minEigThreshold=1e-4)


def track(path, max_points=350, spacing=11, max_return_error=0.4, detect_every=2, seconds=None):
    """Track features through one flight video.

    Parameters
    ----------
    path : str or Path
        Camera zip of the dataset.
    max_points : int
        Number of features to keep alive.
    spacing : int
        Smallest distance between a new corner and other features, px.
    max_return_error : float
        Largest error after tracking forward and back, px.
    detect_every : int
        Look for new corners every this many frames.
    seconds : float, optional
        Length of video to use, s. All of it if missing.

    Returns
    -------
    dict of arrays
        id, fr, x, y : track number, frame number and position (px), one row per observation, sorted
        by frame and then by track. ts : arrival time of each frame, us. br : mean brightness of
        each frame, 0 to 255.
    """
    cv2.setNumThreads(1)  # keeps the result independent of the number of cores
    stamps, brightness, rows = [], [], []
    points, ids, next_id = np.zeros((0, 2), np.float32), np.zeros(0, int), 0
    previous = None
    for i, (stamp, jpeg) in enumerate(frames(path)):
        if seconds and stamps and stamp - stamps[0] > seconds * 1e6:
            break
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), 0)
        stamps.append(stamp)
        brightness.append(image.mean())
        if len(points) >= 8:
            points, ids = _follow(previous, image, points, ids, max_return_error)
        else:
            points, ids = points[:0], ids[:0]
        if i % detect_every == 0 and len(points) < max_points:
            mask = np.full(image.shape, 255, np.uint8)
            for x, y in points:
                cv2.circle(mask, (int(x), int(y)), spacing, 0, -1)
            corners = cv2.goodFeaturesToTrack(
                image, max_points - len(points), 0.004, spacing, mask=mask, blockSize=5
            )
            if corners is not None:
                points = np.concatenate([points, corners.reshape(-1, 2)])
                ids = np.concatenate([ids, next_id + np.arange(len(corners))])
                next_id += len(corners)
        rows.append(np.column_stack([ids, np.full(len(points), i), points]))
        previous = image
    table = np.concatenate(rows)
    return dict(
        id=table[:, 0].astype(np.int32),
        fr=table[:, 1].astype(np.int32),
        x=table[:, 2].astype(np.float32),
        y=table[:, 3].astype(np.float32),
        ts=np.array(stamps),
        br=np.array(brightness, np.float32),
    )


def _follow(previous, image, points, ids, max_return_error):
    """Move the points to the next image and drop those that fail a check or reach the border."""
    forward, found, _ = cv2.calcOpticalFlowPyrLK(
        previous, image, points[:, None], None, **LUCAS_KANADE
    )
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(image, previous, forward, None, **LUCAS_KANADE)
    forward, back = forward[:, 0], back[:, 0]
    h, w = image.shape
    ok = (
        (found[:, 0] == 1)
        & (found_back[:, 0] == 1)
        & (np.abs(back - points).max(1) < max_return_error)
        & (forward[:, 0] > 2)
        & (forward[:, 0] < w - 3)
        & (forward[:, 1] > 2)
        & (forward[:, 1] < h - 3)
    )
    return forward[ok], ids[ok]
