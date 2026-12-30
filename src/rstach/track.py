"""Video to feature tracks: corners followed from frame to frame.

The tracker is pyramidal Lucas-Kanade with a forward-backward check.
"""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

LUCAS_KANADE = dict(
    winSize=(21, 21), maxLevel=4, criteria=(3, 30, 0.005), minEigThreshold=1e-4
)  # criteria 3: stop after 30 iterations or a step below 0.005 px
MAX_ROUND_TRIP = 0.5  # px, forward-backward error
GRID_ROWS, GRID_COLS = 6, 8  # cells that each get an equal share of the features
CACHE_FORMAT = 2


def _new_corners(gray, have, n, min_distance):
    """Strong corners in the image cells that have lost their share of tracks.

    `have` holds the [m, 2] positions already tracked, `n` is the wanted total for the whole image
    and `min_distance` is in px. Returns [k, 2] float32 positions.
    """
    s = 2 if gray.shape[1] >= 1600 else 1  # search large frames at half size
    if s > 1:
        small = cv2.resize(gray, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    else:
        small = gray
    H, W = small.shape
    ny, nx, margin = GRID_ROWS, GRID_COLS, 12 // s
    per_cell = max(3, int(np.ceil(n / (nx * ny))))
    cx = np.clip((have[:, 0] / gray.shape[1] * nx).astype(int), 0, nx - 1)
    cy = np.clip((have[:, 1] / gray.shape[0] * ny).astype(int), 0, ny - 1)
    cell = cy * nx + cx
    count = np.bincount(cell, minlength=nx * ny)
    out = []
    for c in np.flatnonzero(count < 0.8 * per_cell):
        j, i = divmod(int(c), nx)
        y0, y1 = max(margin, H * j // ny), min(H - margin, H * (j + 1) // ny)
        x0, x1 = max(margin, W * i // nx), min(W - margin, W * (i + 1) // nx)
        mask = np.full((y1 - y0, x1 - x0), 255, np.uint8)
        for x, y in have[cell == c]:
            cv2.circle(mask, (int(x / s) - x0, int(y / s) - y0), int(min_distance / s), 0, -1)
        found = cv2.goodFeaturesToTrack(
            small[y0:y1, x0:x1],
            int(per_cell - count[c]),
            0.02,
            min_distance / s,
            mask=mask,
            blockSize=5,
        )
        if found is not None:
            out.append((found[:, 0] + [x0, y0]) * s + (s - 1) / 2)
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 2), np.float32)


def _follow(a, b, p):
    """Track points `p` from image `a` to `b`: (new positions, round-trip error, keep mask)."""
    q, found, _ = cv2.calcOpticalFlowPyrLK(a, b, p[:, None], None, **LUCAS_KANADE)
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **LUCAS_KANADE)
    q, error = q[:, 0], np.abs(back[:, 0] - p).max(1)
    h, w = a.shape
    ok = (
        (found[:, 0] == 1)
        & (found_back[:, 0] == 1)
        & (error < MAX_ROUND_TRIP)
        & (q > 3).all(1)
        & (q[:, 0] < w - 4)
        & (q[:, 1] < h - 4)
    )
    return q, error, ok


def _read_gray(video, max_width):
    """Next frame as an 8-bit gray image no wider than `max_width` (0: any), or None at the end."""
    ok, image = video.read()
    if not ok:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if max_width and gray.shape[1] > max_width:
        s = max_width / gray.shape[1]
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return gray


def _open(path):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise RuntimeError(f"cannot open {path}")
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)  # keep sensor rows as rows
    return video


def cache_key(path, cfg):
    """Short hash of the file's name, size and time and of the settings that change the tracks."""
    stat = os.stat(path)
    facts = json.dumps(
        [
            os.path.basename(path),
            stat.st_size,
            int(stat.st_mtime),
            cfg["features"],
            cfg["max_width"],
            cfg["max_seconds"],
            CACHE_FORMAT,
        ]
    )
    return hashlib.sha256(facts.encode()).hexdigest()[:16]


def _load_cache(cache_file):
    with np.load(cache_file) as z:
        arrays = {k: z[k] for k in z.files}
    return {k: (v if v.ndim else v.item()) for k, v in arrays.items()} | {"cached": True}


def track(path, cfg, cache=None, log=print):
    """Follow features through a video.

    Parameters
    ----------
    path : str
    cfg : dict
        Uses features, max_width, max_seconds and threads (see config.py).
    cache : str, optional
        Folder in which to keep the result; a second call with the same video and settings reads it.
    log : callable
        Receives progress messages.

    Returns
    -------
    dict
        T : [n, 7] one row per feature and frame pair (i, i+1): frame i, x0, y0, x1, y1 (px),
        forward-backward error (px), track id. A feature keeps its id for as long as it survives.
        n_frames, w, h : number of frames and size of the tracked image, px.
        luma : [n_frames] mean brightness, 0 to 255.
        secs : time taken, s.
        cached : whether the result was read from the cache.
    """
    cache_file = None
    if cache:
        os.makedirs(cache, exist_ok=True)
        stem = os.path.splitext(os.path.basename(path))[0]
        cache_file = os.path.join(cache, f"{stem}_{cache_key(path, cfg)}.npz")
        if os.path.exists(cache_file):
            return _load_cache(cache_file)
    result = _track_frames(path, cfg, log)
    if cache_file:
        partial = cache_file + ".tmp.npz"
        np.savez(partial, **result)
        os.replace(partial, cache_file)
    return result | {"cached": False}


def _track_frames(path, cfg, log):
    started = last_message = time.time()
    video = _open(path)
    cv2.setNumThreads(cfg["threads"] or max(1, (os.cpu_count() or 2) - 1))
    fps = video.get(cv2.CAP_PROP_FPS) or 60
    max_frames = int(cfg["max_seconds"] * fps) if cfg["max_seconds"] else 10**9
    wanted = cfg["features"]

    rows, luma = [], []
    points, ids, next_id = np.zeros((0, 2), np.float32), np.zeros(0, int), 0
    n_frames, previous = 0, None
    with ThreadPoolExecutor(1) as decoder:  # decode one frame ahead
        upcoming = decoder.submit(_read_gray, video, cfg["max_width"])
        while n_frames < max_frames:
            frame = upcoming.result()
            if frame is None:
                break
            upcoming = decoder.submit(_read_gray, video, cfg["max_width"])
            luma.append(float(frame[::8, ::8].mean()))
            if previous is not None:
                # Top up on every second frame, or at once if half of the tracks are gone.
                few = len(points) < wanted
                if (n_frames % 2 == 1 and few) or len(points) < wanted / 2:
                    new = _new_corners(previous, points, wanted, max(8, previous.shape[1] // 90))
                    points = np.concatenate([points, new])
                    ids = np.r_[ids, next_id + np.arange(len(new))]
                    next_id += len(new)
                if len(points):
                    moved, error, ok = _follow(previous, frame, points)
                    pair = np.full(ok.sum(), n_frames - 1)
                    row = np.c_[pair, points[ok], moved[ok], error[ok], ids[ok]]
                    rows.append(row.astype(np.float32))
                    points, ids = moved[ok], ids[ok]
            previous = frame
            n_frames += 1
            if time.time() - last_message > 20:
                last_message = time.time()
                speed = n_frames / (last_message - started)
                log(f"    {n_frames} frames tracked, {speed:.0f} per second")
        upcoming.result()
    video.release()
    h, w = previous.shape if previous is not None else (0, 0)
    return dict(
        T=np.concatenate(rows) if rows else np.zeros((0, 7), np.float32),
        n_frames=n_frames,
        w=w,
        h=h,
        luma=np.array(luma, np.float32),
        secs=time.time() - started,
    )


def row_profiles(path, limit=600):
    """Mean brightness of each image row over the middle half of the width: [frames, rows]."""
    video = _open(path)
    out = []
    while len(out) < limit:
        ok, image = video.read()
        if not ok:
            break
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        out.append(gray[:, gray.shape[1] // 4 : 3 * gray.shape[1] // 4].mean(1))
    video.release()
    return np.array(out)
