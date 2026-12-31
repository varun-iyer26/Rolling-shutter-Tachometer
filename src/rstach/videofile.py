"""Videos on disk: find them, judge their settings and turn them into tracks."""

import glob
import os

import numpy as np

from . import data, egomotion, mp4meta, track
from .camera import Camera
from .errors import StopRun

VIDEO_EXTENSIONS = (".mp4", ".mov")


def find(folder, results=None):
    """Sorted paths of the videos in a folder and its sub-folders.

    Hidden files, the folder `results` and folders called `calibration` are left out: calibration
    clips are never scored.
    """
    paths = []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
        parents = os.path.relpath(path, folder).lower().split(os.sep)[:-1]
        if (
            path.lower().endswith(VIDEO_EXTENSIONS)
            and not os.path.basename(path).startswith(".")
            and "calibration" not in parents
            and not (results and _is_inside(path, results))
        ):
            paths.append(path)
    return paths


def _is_inside(path, folder):
    return os.path.abspath(path).startswith(os.path.abspath(folder) + os.sep)


def read_metadata(path):
    """`mp4meta.read`, or StopRun if the file has no usable video."""
    if not os.path.isfile(path):
        raise StopRun(f"no such file: {path}")
    meta = mp4meta.read(path)
    if meta["pts"] is None or len(meta["pts"]) < 11:
        raise StopRun(f"{os.path.basename(path)} is not a readable MP4 (incomplete copy?)")
    return meta


def judge(meta, cfg):
    """Judge the camera settings from the file's own metadata.

    Returns
    -------
    problems, warnings, facts : lists of str
        Problems make a flight invalid.
    """
    problems, warnings, dji = [], [], meta["dji"]
    facts = [
        f"{meta['width']}x{meta['height']}",
        f"{meta['fps']:.3f} fps",
        meta["codec"],
        f"{meta['pts'][-1]:.1f} s",
    ]
    if meta["fps"] < cfg["want_fps"]:
        warnings.append(
            f"{meta['fps']:.1f} fps: more blind bands (every multiple of the frame rate) than at "
            "120 fps"
        )
    if meta["height"] < 1500:
        warnings.append("low resolution: smaller vibration in pixels")
    if meta["irregular"]:
        warnings.append(f"{meta['irregular']} irregular frame intervals (dropped frames)")
    if meta["frame_pattern"] > 1:
        warnings.append(
            f"compression repeats every {meta['frame_pattern']} frames: false lines can appear at "
            f"multiples of {meta['fps'] / meta['frame_pattern']:.2f} Hz"
        )
    if "eis" in dji:
        facts.append("stabilization " + dji["eis"])
        if not dji["eis"].startswith("OFF"):
            problems.append(f"stabilization is {dji['eis']}")
    else:
        warnings.append(
            "the file does not say whether stabilization was off: photograph the goggles setting"
        )
    if "exposure_s" in dji:
        exposure, hover = dji["exposure_s"], cfg["hover_hz"]
        kept = 100 * abs(np.sinc(exposure * hover))
        facts.append(f"shutter 1/{1 / exposure:.0f} s")
        facts.append(f"blur keeps {kept:.0f}% of a {hover:.0f} Hz line")
        if exposure > cfg["max_shutter_s"]:
            warnings.append(
                f"shutter 1/{1 / exposure:.0f} s is slower than the limit of "
                f"1/{1 / cfg['max_shutter_s']:.0f} s"
            )
        if dji["exposure_max_s"] > 1.05 * dji["exposure_min_s"]:
            warnings.append(
                f"shutter changed during the clip (1/{1 / dji['exposure_max_s']:.0f} to "
                f"1/{1 / dji['exposure_min_s']:.0f} s): use manual exposure"
            )
    else:
        warnings.append("the file does not state the shutter speed: write it down from the menu")
    if "iso_max" in dji:
        facts.append(f"ISO {dji['iso_min']:.0f}-{dji['iso_max']:.0f}")
    if "readout_s" in dji:
        facts.append(f"readout {1e3 * dji['readout_s']:.2f} ms")
    return problems, warnings, facts


def prepare(path, cfg, cache, focal=None):
    """Track a video and measure its slow rotation.

    Parameters
    ----------
    path : str
    cfg : dict
    cache : str
        Folder for the tracker's results.
    focal : float, optional
        Focal length, px, at the full width of the video. It replaces the file's own lens data.

    Returns
    -------
    meta : dict
        From `mp4meta.read`.
    V : VideoData
        Without a readout time.
    rates : tuple
        From `egomotion.rates`.
    tracks : dict
        From `track.track`.
    """
    meta = read_metadata(path)
    dji = meta["dji"]
    tracks = track.track(path, cfg, cache)
    t = meta["pts"][: min(tracks["n_frames"], len(meta["pts"]))]
    # DJI's frame stamps give the true rate; the file states a nominal one.
    measured = dji.get("measured_fps")
    if measured and abs(measured / meta["fps"] - 1) < 0.02:
        t = t * meta["fps"] / measured
    full_focal = focal or dji.get("focal_px")
    camera = Camera(
        tracks["w"],
        tracks["h"],
        full_focal * (tracks["w"] / meta["width"]) if full_focal else None,
        dji.get("fisheye_k") if not focal else None,
    )
    V = data.build(tracks, t, camera, 0.0, "", dji.get("exposure_s"), os.path.basename(path))
    V.lens, V.frame_pattern = camera.source, meta["frame_pattern"]
    return meta, V, egomotion.rates(V), tracks
