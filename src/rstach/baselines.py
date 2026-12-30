"""Simpler ways to look for the rotor line, scored by the same rules.

constant tone
    One fixed frequency per window (glrt.py).
row bands
    Camera rotation is measured in six row bands of every frame, and a spectrum is taken of those
    unevenly spaced samples. This is the obvious thing to do with band-wise motion such as Gyroflow
    1.7 computes. It is our own code, not Gyroflow's, and it leaves slow motion to a simple
    high-pass step.
audio
    Harmonic comb on a sound recording. The DJI O4 Pro records no sound, so this needs a phone or
    another recorder. Put `<video name>.wav` (or .m4a, .mp3, .aac) next to the video and,
    optionally, `<video name>.audio.txt` holding one number, the video time in seconds at which the
    recording starts.
"""

import os
import shutil
import subprocess
import tempfile
import wave

import numpy as np

from .data import Window
from .glrt import BlindGLRT, frequencies

SOUND_EXTENSIONS = (".wav", ".m4a", ".mp3", ".aac")


# ---- constant tone


def constant_tone(V, cfg):
    """Best peak of the constant-tone search in every window, without its own threshold."""
    return BlindGLRT().estimate(V, dict(cfg, n_null=0), log=lambda *a: None)


# ---- row bands


def band_series(V, n_bands=6):
    """Camera rotation rate measured separately in bands of image rows.

    Returns
    -------
    t : [frame pairs, n_bands]
        Capture time of the band centers, s.
    rate : [frame pairs, n_bands, 3]
        Rotation rate about the camera axes, rad/s; NaN where a band has too few features.
    """
    n = V.n_frames - 1
    d = V.T[:, 3:5] - V.T[:, 1:3]
    band = np.clip((V.T[:, 2] / V.h * n_bands).astype(int), 0, n_bands - 1)
    rotation = np.full((n, n_bands, 3), np.nan)
    for i in range(n):
        pair = slice(V.ptr[i], V.ptr[i + 1])
        J, y, b = V.J[pair], d[pair], band[pair]
        if len(b) < 40:
            continue
        for k in range(n_bands):
            own = b == k
            if own.sum() < 6:
                continue
            A, r = J[own].reshape(-1, 3), y[own].reshape(-1)
            first = np.linalg.lstsq(A, r, rcond=None)[0]
            e = np.abs(r - A @ first)
            good = e < 4 * 1.48 * np.median(e) + 1e-3
            if good.sum() >= 8:
                rotation[i, k] = np.linalg.lstsq(A[good], r[good], rcond=None)[0]
    dt = np.diff(V.t)[:, None]
    row_offset = ((np.arange(n_bands) + 0.5) / n_bands - 0.5) * V.readout
    t = (V.t[:-1, None] + V.t[1:, None]) / 2 + row_offset
    return t, rotation / dt[..., None]


class BandSpectrum:
    """Strongest line in the spectrum of the row-band rotation, one per window."""

    name = "row-band motion spectrum"

    def estimate(self, V, cfg):
        t_all, rate = band_series(V)
        L = cfg["window_s"]
        grid = frequencies(cfg, V.fps, cfg["grid"] / L)
        windows = []
        for a in np.arange(V.t[0], V.t[-1] - L + 1e-6, L):
            window = Window(float(a), float(a + L))
            windows.append(window)
            pairs = (V.t[:-1] >= a) & (V.t[1:] < a + L)
            t, x = t_all[pairs], rate[pairs]
            if len(t) < 20:
                continue
            x = x - np.nanmedian(x, 1, keepdims=True)  # drop what all rows share: slow motion
            x = x - np.nanmean(x, 0, keepdims=True)  # and each band's fixed offset
            good = np.isfinite(x).all(2)
            t, x = t[good] - a - L / 2, x[good]
            if len(t) < 100:
                continue
            taper = np.cos(np.pi * t / L) ** 2
            noise = 1.48 * np.median(np.abs(x), 0) + 1e-12
            x = np.clip(x / noise, -5, 5) * taper[:, None]
            tone = np.exp(-2j * np.pi * grid[:, None] * t)
            power = (np.abs(tone @ x) ** 2).sum(1)
            i = int(power.argmax())
            window.f, window.stat = float(grid[i]), float(power[i] / np.median(power))
        return windows


# ---- sound


def find_audio(video):
    """(path, video time in s at which it starts) of the sound beside a video, or (None, 0.0)."""
    base = os.path.splitext(video)[0]
    for extension in SOUND_EXTENSIONS:
        if os.path.exists(base + extension):
            starts_at = 0.0
            if os.path.exists(base + ".audio.txt"):
                with open(base + ".audio.txt") as f:
                    starts_at = float(f.read().split()[0])
            return base + extension, starts_at
    return None, 0.0


def read_audio(path):
    """(sample rate in Hz, mono samples) of a recording.

    Anything but .wav is converted with ffmpeg or, on a Mac, the built-in afconvert.
    """
    if path.lower().endswith(".wav"):
        return _read_wav(path)
    with tempfile.TemporaryDirectory() as folder:
        converted = os.path.join(folder, "sound.wav")
        if shutil.which("ffmpeg"):
            command = ["ffmpeg", "-y", "-loglevel", "error", "-i", path]
            command += ["-ac", "1", "-c:a", "pcm_s16le", converted]
        elif shutil.which("afconvert"):
            command = ["afconvert", "-f", "WAVE", "-d", "LEI16", "-c", "1", path, converted]
        else:
            raise RuntimeError("convert the recording to .wav first")
        subprocess.run(command, check=True)
        return _read_wav(converted)


def _read_wav(path):
    with wave.open(path) as w:
        width, channels, rate = w.getsampwidth(), w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if width == 2:
        x = np.frombuffer(raw, "<i2").astype(float)
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        x = ((b[:, 0] << 8 | b[:, 1] << 16 | b[:, 2] << 24) >> 8).astype(float)
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(float)
    else:
        raise RuntimeError("8-bit sound is not supported")
    return rate, x.reshape(-1, channels).mean(1)


def audio(rate, x, spans, cfg, blades=3, harmonics=4):
    """Strongest rotor speed in each span of a recording.

    The sound of a rotor is strongest at `blades` times its speed and at multiples of that. The comb
    adds the log power there, above the local background.

    Parameters
    ----------
    rate, x
        From `read_audio`.
    spans : list of (start, end)
        Times in the recording, s.
    cfg : dict
    blades : int
        Blades per propeller.
    harmonics : int
        Multiples of the blade rate to add.

    Returns
    -------
    list of Window
        One per span; without an estimate where the recording does not cover it.
    """
    windows = []
    for start, end in spans:
        window = Window(float(start), float(end))
        windows.append(window)
        i, j = int(start * rate), int(end * rate)
        if i < 0 or j > len(x) or j - i < rate // 4:
            continue
        y = x[i:j] - x[i:j].mean()
        n = int(2 ** np.ceil(np.log2(4 * len(y))))
        P = np.log(np.abs(np.fft.rfft(y * np.hanning(len(y)), n)) ** 2 + 1e-9)
        f = np.fft.rfftfreq(n, 1 / rate)
        k = int(120 / (f[1]))  # background: mean log power over +/-60 Hz
        c = np.cumsum(np.r_[np.zeros(1), np.pad(P, k // 2, mode="edge")])
        P = P - ((c[k:] - c[:-k]) / k)[: len(P)]
        speeds = np.arange(cfg["fmin"], cfg["fmax"], 0.1)
        comb = sum(
            np.interp(speeds * blades * h, f, P)
            for h in range(1, harmonics + 1)
            if cfg["fmin"] * blades * h < 0.45 * rate
        ) + np.interp(speeds, f, P)
        best = int(comb.argmax())
        window.f, window.stat, window.called = float(speeds[best]), float(comb[best]), True
    return windows
