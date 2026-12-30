"""Tracks and logs made straight from a synthetic flight, without rendering video. SIMULATED."""

import struct

import numpy as np
from synth import FPS

from rstach import data
from rstach.camera import Camera


def tracks(
    flight,
    readout=7.5e-3,
    duration=None,
    n=150,
    noise=0.12,
    fps=FPS,
    w=1280,
    h=720,
    vibration=True,
    seed=0,
):
    """`VideoData` as a tracker would measure it.

    The image motion is J [theta(t1) - theta(t0)] plus translation, noise and 3% outliers.

    Parameters
    ----------
    flight : synth.Flight
    readout, duration : float
        In s; the default duration is that of the flight.
    n : int
        Features per frame.
    noise : float
        Standard deviation per axis, px.
    vibration : bool
        False leaves the rotor vibration out.
    """
    r = np.random.default_rng(seed)
    camera = Camera(w, h)
    n_frames = int((duration or flight.duration) * fps)
    angle = flight.camera_angle
    if vibration:
        angle = angle + flight.vibration @ flight.body_to_camera.T
    frame = np.repeat(np.arange(n_frames - 1), n)
    slot = np.tile(np.arange(n), n_frames - 1)
    life = 16  # a feature keeps its id, depth and rough position for 16 frames
    _, track_id = np.unique((frame + slot % life) // life * n + slot, return_inverse=True)
    n_tracks = track_id.max() + 1
    x = r.uniform(20, w - 20, n_tracks)[track_id]
    y = r.uniform(20, h - 20, n_tracks)[track_id]
    depth = 3 + 2 * r.uniform(size=n_tracks)[track_id]
    x, y = x + r.uniform(-1, 1, len(frame)), y + r.uniform(-1, 1, len(frame))
    J = camera.jac(x, y)

    def angle_at(t):
        return np.stack([np.interp(t, flight.t, angle[:, k]) for k in range(3)], 1)

    before = angle_at(frame / fps + (y / h - 0.5) * readout)
    d = np.zeros((len(frame), 2))
    for _ in range(3):  # the feature is seen again on a slightly different row
        after = angle_at((frame + 1) / fps + ((y + d[:, 1]) / h - 0.5) * readout)
        d = np.einsum("nab,nb->na", J, after - before)
    velocity = [np.gradient(flight.position[:, k], flight.t) for k in (0, 1)]
    velocity = np.stack([np.interp(frame / fps, flight.t, v) for v in velocity], 1)
    parallax = velocity / fps * camera.f / depth[:, None]
    d = d + parallax + r.normal(0, noise, d.shape)
    bad = r.uniform(size=len(frame)) < 0.03
    d[bad] += r.normal(0, 4, (bad.sum(), 2))
    T = np.c_[frame, x, y, x + d[:, 0], y + d[:, 1], np.zeros(len(frame)), track_id]
    t = np.arange(n_frames) / fps
    return data.build(dict(T=T, w=w, h=h), t, camera, readout, "test")


# ---- a small blackbox writer, enough to test both decoders


def _varint(v):
    out = b""
    while v > 127:
        out += bytes([v & 127 | 128])
        v >>= 7
    return out + bytes([v])


def _unsigned_vb(v):
    return _varint(v & 0xFFFFFFFF)


def _signed_vb(v):
    return _unsigned_vb((int(v) << 1) ^ (int(v) >> 31))


def write_bbl(path, names, values, extra):
    """Write a blackbox file.

    `names` and `values` are as from `synth.Flight.log` (the first column is loopIteration, the
    second time), and `extra` holds more header lines.
    """
    names = [name.split(" ")[0] for name in names]
    n = len(names)
    signed = [name.startswith(("gyro", "acc")) for name in names]
    header = {
        "Product": "Blackbox flight data recorder by Nicholas Sherlock",
        "Data version": "2",
        "I interval": "128",
        "P interval": "1/1",
        "Field I name": ",".join(names),
        "Field I signed": ",".join("1" if s else "0" for s in signed),
        "Field I predictor": ",".join(["0"] * n),
        "Field I encoding": ",".join("0" if s else "1" for s in signed),
        "Field P predictor": ",".join(["6", "2"] + ["1"] * (n - 2)),
        "Field P encoding": ",".join(["9", "0"] + ["0"] * (n - 2)),
        "Firmware type": "Cleanflight",
        "Firmware revision": "Betaflight 2025.12.2 (test)",
        "minthrottle": "1070",
        "maxthrottle": "2000",
        "vbatref": "0",
        "gyro_scale": "0x3f800000",
        "acc_1G": "2048",
        "motorOutput": "158,2047",
    } | extra
    values = values.astype(np.int64)
    values = np.c_[np.arange(len(values)), values[:, 1:]]
    with open(path, "wb") as f:
        f.write("".join(f"H {name}:{value}\n" for name, value in header.items()).encode())
        for i, row in enumerate(values):
            if i % 128 == 0:
                cells = [_signed_vb(v) if s else _unsigned_vb(int(v)) for v, s in zip(row, signed)]
                f.write(b"I" + b"".join(cells))
            else:
                last = values[i - 1]
                # After an I frame, both history slots hold the I frame.
                before = values[i - 2] if i % 128 > 1 else last
                time = _signed_vb(row[1] - 2 * last[1] + before[1])
                f.write(b"P" + time + b"".join(_signed_vb(v) for v in row[2:] - last[2:]))
        f.write(b"E\xffEnd of log\0")


# ---- a hand-made MP4 with a DJI-style telemetry track


def _message(*fields):
    """Protobuf message from (field number, value) pairs; the type follows from the value."""
    out = b""
    for number, value in fields:
        if isinstance(value, int):
            out += _varint(number << 3 | 0) + _varint(value)
        elif isinstance(value, float):
            out += _varint(number << 3 | 5) + struct.pack("<f", value)
        else:
            out += _varint(number << 3 | 2) + _varint(len(value)) + value
    return out


def _box(kind, *contents):
    contents = b"".join(contents)
    return struct.pack(">I4s", 8 + len(contents), kind) + contents


def _u32(*values):
    return struct.pack(f">{len(values)}I", *values)


def write_dji_mp4(path, n=200, fps=120, eis=0, readout_ns=7500000, shutter=(1, 2000)):
    """An MP4 without pictures: only the tables and the telemetry that `mp4meta` reads.

    It has `n` frames of 3840x2160 at `fps`. `eis` is DJI's stabilization code (0: off) and
    `shutter` the exposure time as a fraction, s.
    """
    clip = _message(
        (1, _message((1, b"dvtm_wm169.proto"), (10, b"DJI O4 Air Unit Pro"))),
        (3, _message((1, struct.pack("<4f", 0.1, 0.2, -0.1, 0.01)))),
        (4, _message((1, readout_ns))),
        (8, _message((1, 1457.0))),
        (9, _message((1, eis)) if eis else b""),
        (11, _message((1, 119.88))),
    )
    samples = []
    for i in range(n):
        iso = _message((1, 200.0))
        exposure = _message((1, _varint(shutter[0]) + _varint(shutter[1])))
        frame = _message(
            (1, _message((2, 1000 + int(i * 1e6 / fps)))),
            (2, _message((3, iso), (4, exposure))),
        )
        samples.append((_message((1, clip)) if i == 0 else b"") + _message((3, frame)))
    sizes = [len(s) for s in samples]
    ftyp = _box(b"ftyp", b"isom\0\0\0\0")
    first_sample = len(ftyp) + 8

    def track(kind, description):
        identity = struct.pack(">9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
        tables = _box(
            b"stbl",
            _box(b"stsd", description),
            _box(b"stts", _u32(0, 1, n, 120000 // fps)),
            _box(b"stsc", _u32(0, 1, 1, n, 1)),
            _box(b"stsz", _u32(0, 0, n, *sizes)),
            _box(b"stco", _u32(0, 1, first_sample)),
        )
        media = _box(
            b"mdia",
            _box(b"mdhd", _u32(0, 0, 0, 120000, 0, 0)),
            _box(b"hdlr", _u32(0, 0), kind, bytes(12)),
            _box(b"minf", tables),
        )
        header = _box(b"tkhd", bytes(40), identity, _u32(3840 << 16, 2160 << 16))
        return _box(b"trak", header, media)

    size = struct.pack(">HH", 3840, 2160)
    video = _u32(0, 1) + _box(b"hvc1", bytes(24), size, bytes(50))
    telemetry = _u32(0, 1) + _box(b"djmd", bytes(8))
    with open(path, "wb") as f:
        f.write(ftyp + _box(b"mdat", *samples))
        f.write(_box(b"moov", track(b"vide", video), track(b"meta", telemetry)))
