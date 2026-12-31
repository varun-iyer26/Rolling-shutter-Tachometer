"""Command line: `rstach run`, `rstach check` and `rstach calibrate`."""

import argparse
import sys

from .config import DEFAULT


def _parser():
    parser = argparse.ArgumentParser(
        prog="rstach", description="Rotor speed from onboard video, scored against Betaflight eRPM."
    )
    commands = parser.add_subparsers(dest="cmd", required=True)
    run = commands.add_parser("run", help="process every video and log in a folder")
    check = commands.add_parser(
        "check", help="only read and judge the video and log settings (seconds, no tracking)"
    )
    calibrate = commands.add_parser(
        "calibrate", help="measure the camera's readout time for one video mode, propellers off"
    )
    run.add_argument("folder")
    check.add_argument("folder")
    _add_settings(check)
    _add_calibrate_options(calibrate)
    _add_run_options(run)
    return parser


def _add_calibrate_options(parser):
    parser.add_argument(
        "kind",
        choices=["shake", "led"],
        help="shake: clip + blackbox log of a hand shake. "
        "led: clip of a light flashing at a known rate",
    )
    parser.add_argument("video")
    parser.add_argument("log", nargs="?", help="the .bbl or .csv recorded during the shake")
    parser.add_argument("--hz", type=float, help="flash frequency of the light")
    parser.add_argument(
        "-o", "--out", help="calibration file (default: calibration.json next to the clip)"
    )


def _add_run_options(parser):
    parser.add_argument("-o", "--out", help="results folder (default: <folder>/rstach_results)")
    parser.add_argument(
        "--method",
        default="path",
        help="'path' (default), 'glrt' (constant tone) or /path/file.py:Class",
    )
    parser.add_argument(
        "--readout-ms",
        type=float,
        help="signed readout time, if known by other means (negative: bottom row first)",
    )
    parser.add_argument(
        "--calibration",
        help="calibration.json to use (default: looked for in the folder, its `calibration` "
        "sub-folder, or beside it)",
    )
    parser.add_argument(
        "--uncalibrated",
        action="store_true",
        help="exploration only: use the file's own readout value; the result is marked INVALID",
    )
    parser.add_argument("--focal-px", type=float, help="focal length in pixels at full video width")
    parser.add_argument(
        "--video-only",
        action="store_true",
        help="never open the logs: estimates only, no matching or scoring",
    )
    _add_settings(parser)


def _add_settings(parser):
    """One option for each entry of `config.DEFAULT`."""
    for name, value in DEFAULT.items():
        option = "--" + name.replace("_", "-")
        if isinstance(value, tuple):
            parser.add_argument(option, type=float, nargs="+", default=value)
        else:
            parser.add_argument(option, type=type(value), default=value, help=f"default {value:g}")


def _settings(args):
    return {name: getattr(args, name) for name in DEFAULT}


def main(argv=None):
    """Run a command; returns the exit status (0: done, 2: stopped with a message)."""
    args = _parser().parse_args(argv)
    # Imported here so that `--help` does not wait for the numerical libraries.
    from .calibrate import calibrate
    from .check import check
    from .errors import StopRun
    from .pipeline import run

    if args.cmd == "check":
        return check(args.folder, _settings(args))
    try:
        if args.cmd == "calibrate":
            if args.kind == "shake" and not args.log:
                raise StopRun(
                    "shake needs the blackbox log too: rstach calibrate shake CLIP.MP4 LOG.BBL"
                )
            return calibrate(args.kind, args.video, args.log, args.out, dict(DEFAULT), args.hz)
        return run(
            args.folder,
            args.out,
            _settings(args),
            args.method,
            readout_ms=args.readout_ms,
            focal=args.focal_px,
            video_only=args.video_only,
            calibration=args.calibration,
            uncalibrated=args.uncalibrated,
        )
    except StopRun as e:
        print("STOP:", e, file=sys.stderr)
        return 2
