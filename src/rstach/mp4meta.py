"""Read what an MP4 file says about itself, in plain Python (no ffprobe, no network).

* frame times from the sample tables, so that no frame rate is assumed;
* codec, size and rotation flag;
* DJI's `djmd` telemetry track when present: stabilization (EIS) state, shutter per frame, readout
  time, focal length and lens coefficients.

The telemetry field numbers follow dvtm_wm169.proto and dvtm_library.proto in
github.com/AdrianEddy/telemetry-parser and docs/HANDOFF.md in github.com/parhipov/DJIFix (one O4 Pro
clip). DJI does not publish them, so every value is range-checked and dropped if implausible.
"""

import os
import struct

import numpy as np

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"}
TRACK_BOXES = {
    b"tkhd",  # track header: rotation matrix
    b"mdhd",  # time scale
    b"hdlr",  # kind of track
    b"stsd",  # codec and image size
    b"stts",  # sample durations
    b"ctts",  # presentation offsets
    b"stsz",  # sample sizes
    b"stsc",  # samples per chunk
    b"stco",  # chunk offsets, 32 or 64 bit
    b"co64",
}
EIS = {
    0: "OFF",
    1: "RockSteady",
    2: "HorizonSteady",
    3: "Hyper",
    4: "Tradeoff",
    5: "HorizonBalancing",
    6: "Deepspace",
    7: "OFF (cropped)",
    8: "HorizonCorrection",
    9: "RockSteady auto",
}


# ---- MP4 boxes and sample tables


def _boxes(f, start, end):
    """Yield (type, first byte, end) of the contents of each box in a byte range of the file."""
    p = start
    while p + 8 <= end:
        f.seek(p)
        head = f.read(16)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head[:8])
        head_size = 8
        if size == 1 and len(head) == 16:  # 64-bit size
            size, head_size = struct.unpack(">Q", head[8:16])[0], 16
        elif size == 0:  # up to the end of the file
            size = end - p
        if size < head_size:
            return
        yield kind, p + head_size, min(p + size, end)
        p += size


def _tracks(f, file_size):
    """One dict per track: {box name: contents} for the boxes in TRACK_BOXES."""
    tracks = []

    def walk(start, end, track):
        for kind, a, b in _boxes(f, start, end):
            if kind == b"trak":
                track = {}
                tracks.append(track)
                walk(a, b, track)
            elif kind in CONTAINERS:
                walk(a, b, track)
            elif track is not None and kind in TRACK_BOXES:
                f.seek(a)
                track[kind.decode()] = f.read(b - a)

    walk(0, file_size, None)
    return tracks


def _u32(b, offset=0, n=1):
    return np.frombuffer(b, ">u4", n, offset).astype(np.int64)


def _sample_sizes(track):
    b = track["stsz"]
    fixed, n = _u32(b, 4, 2)
    return np.full(n, fixed) if fixed else _u32(b, 12, n)


def _sample_durations(track):
    b = track["stts"]
    runs = _u32(b, 8, 2 * int(_u32(b, 4)[0])).reshape(-1, 2)  # (count, duration)
    return np.repeat(runs[:, 1], runs[:, 0])


def _add_presentation_offsets(track, t):
    """Decoding times to presentation times; they differ when frames are stored out of order."""
    if "ctts" not in track:
        return t
    b = track["ctts"]
    runs = np.frombuffer(b, ">i4", 2 * int(_u32(b, 4)[0]), 8).reshape(-1, 2)  # (count, offset)
    return t + np.repeat(runs[:, 1], runs[:, 0])[: len(t)]


def _sample_positions(track):
    """Byte offset in the file and size of every sample."""
    sizes = _sample_sizes(track)
    if "co64" in track:
        n = int(_u32(track["co64"], 4)[0])
        chunks = np.frombuffer(track["co64"], ">u8", n, 8).astype(np.int64)
    else:
        chunks = _u32(track["stco"], 8, int(_u32(track["stco"], 4)[0]))
    # runs of (first chunk counted from 1, samples per chunk, description)
    runs = _u32(track["stsc"], 8, 3 * int(_u32(track["stsc"], 4)[0])).reshape(-1, 3)
    per_chunk = np.zeros(len(chunks), np.int64)
    for i, (first, count, _) in enumerate(runs):
        end = runs[i + 1, 0] - 1 if i + 1 < len(runs) else len(chunks)
        per_chunk[first - 1 : end] = count
    offsets = np.empty(len(sizes), np.int64)
    i = 0
    for chunk, count in zip(chunks, per_chunk):
        position = chunk
        for _ in range(int(count)):
            if i >= len(sizes):
                break
            offsets[i] = position
            position += sizes[i]
            i += 1
    return offsets[:i], sizes[:i]


def _frame_pattern(track, shortest=2, longest=8, block=240):
    """Period of the compressed frame sizes (I B B B P ... repeats every 4 frames), or 1.

    Frames of different type are blurred differently, which leaves false lines at multiples of the
    frame rate divided by this length. `block` is the number of frames judged at a time.
    """
    t = _add_presentation_offsets(track, np.cumsum(_sample_durations(track)))
    x = np.log(np.maximum(_sample_sizes(track).astype(float), 1))
    n = min(len(x), len(t))
    x = x[:n][np.argsort(t[:n], kind="stable")]
    x = np.clip(x - np.median(x), -3, 3)
    if n < 2 * block:
        return 1
    share = []  # share of the size variation explained by the position within each trial length
    for k in range(shortest, longest + 1):
        per_block = []
        for a in range(0, n - block + 1, block):
            y = x[a : a + block] - x[a : a + block].mean()
            explained = sum(y[i::k].mean() ** 2 * len(y[i::k]) for i in range(k))
            per_block.append(explained / max(y @ y, 1e-12))
        share.append(np.median(per_block))
    share = np.array(share)
    if share.max() <= 0.3:
        return 1
    # A multiple of the true length explains as much, so take the shortest that comes close.
    return int(shortest + np.flatnonzero(share >= 0.85 * share.max())[0])


def _presentation_times(track):
    """Frame times in display order, s, starting at 0."""
    b = track["mdhd"]
    scale = _u32(b, 20)[0] if b[0] == 1 else _u32(b, 12)[0]
    d = _sample_durations(track)
    t = np.r_[0, np.cumsum(d)[:-1]].astype(float) if len(d) else np.zeros(0)
    t = np.sort(_add_presentation_offsets(track, t)) / scale
    return t - t[0] if len(t) else t


# ---- protobuf wire format


def _fields(b):
    """List of (field number, value) of a message; a value is an int, 4 or 8 raw bytes, or bytes.

    Raises ValueError if the bytes are not a valid message.
    """
    out, p, n = [], 0, len(b)

    def varint(p):
        value = shift = 0
        while True:
            if p >= n or shift > 63:
                raise ValueError
            c = b[p]
            p += 1
            value |= (c & 127) << shift
            if c < 128:
                return value, p
            shift += 7

    while p < n:
        key, p = varint(p)
        wire_type = key & 7
        if wire_type == 0:
            value, p = varint(p)
        elif wire_type == 1:
            value, p = b[p : p + 8], p + 8
        elif wire_type == 5:
            value, p = b[p : p + 4], p + 4
        elif wire_type == 2:
            size, p = varint(p)
            value, p = b[p : p + size], p + size
        else:
            raise ValueError
        if p > n:
            raise ValueError
        out.append((key >> 3, value))
    return out


def _get(b, *path):
    """Last value at a path of field numbers, or None."""
    for number in path:
        if not isinstance(b, (bytes, bytearray)):
            return None
        try:
            values = [value for k, value in _fields(b) if k == number]
        except ValueError:
            return None
        if not values:
            return None
        b = values[-1]
    return b


def _packed_varints(b):
    out, value, shift = [], 0, 0
    for c in b or b"":
        value |= (c & 127) << shift
        shift += 7
        if c < 128:
            out.append(value)
            value = shift = 0
    return out


def _text(value):
    return value.decode("latin1") if isinstance(value, bytes) else None


def _float32(value):
    """The number in 4 raw bytes, or None for anything else."""
    if isinstance(value, bytes) and len(value) == 4:
        return struct.unpack("<f", value)[0]
    return None


# ---- DJI telemetry


def _dji_clip(clip):
    """Values that DJI stores once per clip."""
    d = dict(schema=_text(_get(clip, 1, 1)), product=_text(_get(clip, 1, 10)))
    readout_ns = _get(clip, 4, 1)
    if isinstance(readout_ns, int) and 1e6 < readout_ns < 4e7:
        d["readout_s"] = readout_ns * 1e-9
    eis = _get(clip, 9)
    if isinstance(eis, bytes):  # an empty message means the default value, 0 = off
        code = _get(eis, 1)
        d["eis"] = EIS.get(code or 0, f"code {code}")
    focal = _float32(_get(clip, 8, 1))
    if focal is not None and 100 < focal < 1e5:
        d["focal_px"] = focal
    lens = _get(clip, 3, 1)
    if isinstance(lens, bytes) and len(lens) == 16:
        lens = struct.unpack("<4f", lens)
        if max(abs(v) for v in lens) < 5:
            d["fisheye_k"] = list(lens)
    sensor_fps = _float32(_get(clip, 11, 1))
    if sensor_fps is not None and 10 < sensor_fps < 1000:
        d["sensor_fps"] = sensor_fps
    return d


def _dji_frames(read_sample, n, limit):
    """Exposure, ISO and measured frame rate from up to `limit` frames spread over the clip."""
    exposures, isos, stamps = [], [], []
    for i in np.unique(np.linspace(0, n - 1, min(n, limit)).astype(int)):
        frame = _get(read_sample(i), 3)
        fraction = _get(frame, 2, 4, 1)
        fraction = _packed_varints(fraction) if isinstance(fraction, bytes) else []
        if len(fraction) == 2 and fraction[0] > 0 and fraction[1] > 0:
            if 1e-6 < fraction[0] / fraction[1] < 1:
                exposures.append(fraction[0] / fraction[1])
        iso = _get(frame, 2, 3, 1)
        if isinstance(iso, bytes) and len(iso) == 4:
            iso = _float32(iso)
        if isinstance(iso, (int, float)) and 10 < iso < 1e6:
            isos.append(float(iso))
        stamp_us = _get(frame, 1, 2)
        if isinstance(stamp_us, int):
            stamps.append((int(i), stamp_us * 1e-6))
    d = {}
    if exposures:
        d["exposure_s"] = float(np.median(exposures))
        d["exposure_min_s"], d["exposure_max_s"] = float(min(exposures)), float(max(exposures))
    if isos:
        d["iso_min"], d["iso_max"] = min(isos), max(isos)
    if len(stamps) > 20:
        i, t = np.array(stamps).T
        line = np.polyfit(i, t, 1)
        r = t - np.polyval(line, i)
        if 1e-3 < line[0] < 0.1 and np.abs(r).max() < 0.5 * line[0]:
            d["measured_fps"] = float(1 / line[0])
    return d


def _dji(f, track, limit=400):
    offsets, sizes = _sample_positions(track)
    if not len(offsets):
        return {}

    def read_sample(i):
        f.seek(int(offsets[i]))
        return f.read(int(sizes[i]))

    clip = _get(read_sample(0), 1)
    d = _dji_clip(clip) if isinstance(clip, bytes) else {}
    return d | _dji_frames(read_sample, len(offsets), limit)


def read(path):
    """Read an MP4 file's own description of its video.

    Returns
    -------
    dict
        pts : frame times in display order, s, or None if the file has no readable video track.
        width, height (px), codec, rotation (deg) : present with `pts`.
        fps, irregular : mean frame rate and number of irregular intervals, for more than 10 frames.
        frame_pattern : period of the compressed frame types, 1 if none was found.
        dji : DJI telemetry; any of schema, product, eis, readout_s, exposure_s, exposure_min_s,
        exposure_max_s, iso_min, iso_max, focal_px, fisheye_k, sensor_fps, measured_fps.
    """
    out = dict(path=str(path), dji={}, pts=None, frame_pattern=1)
    with open(path, "rb") as f:
        for track in _tracks(f, os.path.getsize(path)):
            kind = track.get("hdlr", b"\0" * 12)[8:12]
            codec = track.get("stsd", b"\0" * 16)[12:16]
            if kind == b"vide" and out["pts"] is None and "stts" in track:
                out["codec"] = codec.decode("latin1")
                out["width"], out["height"] = struct.unpack(">HH", track["stsd"][40:44])
                out["pts"] = _presentation_times(track)
                try:
                    out["frame_pattern"] = _frame_pattern(track)
                except (KeyError, IndexError, ValueError):
                    pass
                m = np.frombuffer(track["tkhd"][-44:-8], ">i4") / 65536.0
                out["rotation"] = int(round(np.degrees(np.arctan2(m[1], m[0])))) % 360
            elif codec == b"djmd":
                try:
                    out["dji"] = _dji(f, track)
                except (KeyError, struct.error, IndexError, ValueError):
                    out["dji"] = {}
    pts = out["pts"]
    if pts is not None and len(pts) > 10:
        d = np.diff(pts)
        out["fps"] = float((len(pts) - 1) / (pts[-1] - pts[0]))
        out["irregular"] = int((np.abs(d - np.median(d)) > 0.25 * np.median(d)).sum())
    return out
