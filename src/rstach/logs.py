"""Blackbox logs.

Motion (gyro, accelerometer) and reference (eRPM) are loaded by different functions, so that the
estimator can run before the rotor speeds are ever read.

A log is passed around as a dict: `name`, `csv` (path of the decoded log) and `header` (dict of
strings from the log's header).
"""

import csv
import glob
import hashlib
import os
import shutil
import subprocess

import numpy as np

from . import bbl
from .errors import UnusableLog

LOG_EXTENSIONS = (".bbl", ".bfl", ".txt")
SKIPPED_FOLDERS = {"calibration", "rstach_results", "rstach_cache"}


# ---- finding and decoding


def headers(raw):
    """The header, as a dict, of every log inside the bytes of a .bbl file."""
    out, start = [], raw.find(bbl.MARK)
    while start >= 0:
        header, p = {}, start
        while raw[p : p + 2] == b"H ":
            end = raw.find(b"\n", p)
            if end < 0:
                break
            name, _, value = raw[p + 2 : end].decode("latin1").partition(":")
            header[name.strip()] = value.strip()
            p = end + 1
        out.append(header)
        start = raw.find(bbl.MARK, max(p, start + 1))
    return out


def _is_blackbox(path):
    with open(path, "rb") as f:
        return b"H Product:Blackbox" in f.read(4096)


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_csv(names, values, path):
    """Same layout as `blackbox_decode` writes."""
    unit = {"time": "time (us)"}
    with open(path, "w") as f:
        f.write(", ".join(unit.get(n, n) for n in names) + "\n")
        np.savetxt(f, values, fmt="%d", delimiter=", ")


def _log_files(folder, work):
    """Files below `folder` that may be logs, without calibration, results and hidden files."""
    results = os.path.dirname(os.path.abspath(work)) + os.sep
    files = []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
        parents = set(os.path.relpath(path, folder).lower().split(os.sep)[:-1])
        if (
            os.path.isfile(path)
            and not os.path.basename(path).startswith(".")
            and not SKIPPED_FOLDERS & parents
            and not os.path.abspath(path).startswith(results)
        ):
            files.append(path)
    return files


def _run_blackbox_decode(exe, path, folder, log):
    """Decode a copy of `path` in `folder` with the external program; returns the CSV files."""
    copy = os.path.join(folder, os.path.basename(path))
    shutil.copy(path, copy)
    r = subprocess.run([exe, copy], capture_output=True, text=True)
    os.remove(copy)
    decoded = sorted(
        p
        for p in glob.glob(os.path.join(folder, _stem(path) + ".*.csv"))
        if ".gps." not in p and "event" not in p
    )
    if not decoded:
        output = (r.stdout + r.stderr).strip()[-300:]
        log(f"  blackbox_decode produced nothing for {os.path.basename(path)}: {output}")
    return decoded


def _decode_file(path, work, log):
    """Decode one .bbl file into a sub-folder of `work`, or reuse what is there."""
    stem, name = _stem(path), os.path.basename(path)
    with open(path, "rb") as f:
        header_list = headers(f.read())
    folder = os.path.join(work, f"{stem}_{_sha256(path)[:8]}")
    os.makedirs(folder, exist_ok=True)
    decoded = sorted(glob.glob(os.path.join(folder, stem + ".*.csv")))
    exe = shutil.which("blackbox_decode")
    if not decoded and exe:
        decoded = _run_blackbox_decode(exe, path, folder, log)
    if decoded:
        log(f"  {name}: {len(decoded)} log(s)")
    else:
        for i, (_, names, values, _) in enumerate(bbl.read(path)):
            csv_path = os.path.join(folder, f"{stem}.{i + 1:02d}.csv")
            _write_csv(names, values, csv_path)
            decoded.append(csv_path)
        log(f"  {name}: decoded with the built-in decoder ({len(decoded)} log(s))")
    logs = []
    for csv_path in decoded:
        try:  # <stem>.<number from 1>.csv
            i = int(os.path.basename(csv_path).split(".")[-2]) - 1
        except ValueError:
            i = 0
        header = header_list[i] if i < len(header_list) else {}
        logs.append(dict(name=os.path.basename(csv_path)[:-4], csv=csv_path, header=header))
    return logs


def decode(folder, work, log=print, files=None):
    """Find and decode every log in a folder.

    Parameters
    ----------
    folder : str
        Searched with its sub-folders, except those for calibration clips and results.
    work : str
        Folder for the decoded logs.
    log : callable
        Receives messages.
    files : list of str, optional
        Use these files instead of searching.

    Returns
    -------
    list of dict(name, csv, header)
    """
    os.makedirs(work, exist_ok=True)
    if files is None:
        files = _log_files(folder, work)
    blackbox = [p for p in files if p.lower().endswith(LOG_EXTENSIONS) and _is_blackbox(p)]
    logs = []
    for path in blackbox:
        logs += _decode_file(path, work, log)
    stems = {_stem(p) for p in blackbox}
    for path in files:
        # A CSV beside a .bbl of the same name is that log, decoded by the user.
        if path.lower().endswith(".csv") and os.path.basename(path).split(".")[0] not in stems:
            with open(path, errors="replace") as f:
                first_line = f.readline()
            if "gyro" in first_line and "time" in first_line:
                name = os.path.basename(path)[:-4]
                logs.append(dict(name=name, csv=path, header=side_header(path)))
    return logs


def decode_one(path, work, log=print):
    """The logs in one .bbl or .csv file, as from `decode`; empty if there is no such file."""
    if not os.path.isfile(path):
        return []
    return decode(None, work, log, [path])


def side_header(csv_path):
    """Header for a log supplied only as .csv.

    Read from the optional file `<log>.header.txt`, with lines such as `motor_poles:12`.
    """
    path = csv_path[:-4] + ".header.txt"
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        pairs = [line.partition(":") for line in f]
    return {name.strip(): value.strip() for name, _, value in pairs if value}


# ---- reading


def _columns(path, wanted):
    """({name: values}, all column names) for the wanted columns; missing ones are left out.

    A column matches if its title is the name, alone or followed by a unit. Damaged lines are
    skipped.
    """
    with open(path, newline="", errors="replace") as f:
        titles = [c.strip() for c in next(csv.reader(f))]
        index = {}
        for name in wanted:
            for i, title in enumerate(titles):
                if title == name or title.startswith(name + " "):
                    index[name] = i
                    break
        rows = []
        last = max(index.values()) if index else 0
        for line in f:
            cells = line.split(",")
            if len(cells) > last:
                try:
                    rows.append([float(cells[i]) for i in index.values()])
                except ValueError:
                    pass
    values = np.array(rows).reshape(-1, len(index))
    return dict(zip(index, values.T)), titles


def _clean_time(t_us):
    """Keep strictly increasing samples: (seconds from the first sample, mask)."""
    t = t_us * 1e-6
    ok = np.r_[True, t[1:] > np.maximum.accumulate(t)[:-1]]
    kept = np.flatnonzero(ok)
    if len(kept) > 10:  # a corrupt jump forward would spoil everything after it
        jumps = np.flatnonzero(np.diff(t[kept]) > 5)
        if len(jumps):
            ok[kept[jumps[0] + 1] :] = False
    return t - t[ok][0], ok


def motion(log):
    """Gyro and accelerometer of a log. eRPM is never read.

    Returns
    -------
    dict
        t : [n] s on the flight controller's clock, from the first sample
        rate, duration, gaps : samples per second, length in s, number of gaps
        gyro : [n, 3] deg/s, before the software filters if that was logged
        unfiltered : whether it was
        acc : [n, 3] in g, or None
        hires : whether the log uses Betaflight's high-resolution units
        has_erpm : whether eRPM columns exist

    Raises
    ------
    UnusableLog
        If the log is too short or lacks time or gyro.
    """
    names = [f"{a}[{i}]" for a in ("gyroADC", "gyroUnfilt", "accSmooth") for i in range(3)]
    columns, titles = _columns(log["csv"], ["time"] + names)
    if "time" not in columns or len(columns["time"]) < 1000:
        raise UnusableLog("log is empty or has no time column")
    t, ok = _clean_time(columns["time"])

    def three_axes(name):
        if f"{name}[2]" not in columns:
            return None
        return np.stack([columns[f"{name}[{i}]"][ok] for i in range(3)], 1)

    unfiltered, filtered = three_axes("gyroUnfilt"), three_axes("gyroADC")
    if unfiltered is None and filtered is None:
        raise UnusableLog("log has no gyro columns")
    acc = three_axes("accSmooth")
    acc_1g = float(log["header"].get("acc_1G", 2048) or 2048)
    gyro_scale = 10.0 if log["header"].get("blackbox_high_resolution") == "1" else 1.0
    t = t[ok]
    dt = np.median(np.diff(t))
    return dict(
        t=t,
        rate=1 / dt,
        duration=t[-1],
        gaps=int((np.diff(t) > 5 * dt).sum()),
        gyro=(unfiltered if unfiltered is not None else filtered) / gyro_scale,
        unfiltered=unfiltered is not None,
        acc=acc / acc_1g if acc is not None else None,
        hires=gyro_scale == 10,
        has_erpm=any(c.startswith("eRPM[") for c in titles),
    )


def poles(log, cfg):
    """(number of motor poles or None, where the number came from)."""
    if cfg["motor_poles"]:
        return int(cfg["motor_poles"]), "command line"
    v = log["header"].get("motor_poles")
    if v and v.isdigit() and int(v) > 0:
        return int(v), "log header"
    return None, "unknown"


def truth(log, n_poles):
    """Logged rotor speeds, the reference for scoring.

    Betaflight logs electrical speed in units of 100 rev/min; one mechanical turn is `n_poles` / 2
    electrical turns.

    Returns
    -------
    (t, speeds) or None
        t : [n] s on the same clock as `motion`
        speeds : [n, rotors] Hz (revolutions per second)

        None if eRPM was not logged or was always zero.
    """
    columns, _ = _columns(log["csv"], ["time"] + [f"eRPM[{i}]" for i in range(8)])
    names = [k for k in columns if k.startswith("eRPM")]
    if not names:
        return None
    t, ok = _clean_time(columns["time"])
    f = np.stack([columns[k][ok] for k in names], 1) * 100 / 60 / (n_poles / 2)
    spinning = f.max(0) > 0
    return (t[ok], f[:, spinning]) if spinning.any() else None


def advice(log, motion):
    """Plain-language warnings about how a log was recorded."""
    notes, header = [], log["header"]
    if not motion["has_erpm"]:
        notes.append(
            "no eRPM in this log: turn on bidirectional DShot and leave blackbox_disable_rpm OFF; "
            "the flight cannot be scored"
        )
    if not motion["unfiltered"]:
        notes.append(
            "no gyroUnfilt: using the filtered gyro, whose RPM notch removes the rotor line"
        )
    if motion["rate"] < 1900:
        notes.append(
            f"log rate {motion['rate']:.0f} Hz: gyro lines above {motion['rate'] / 2:.0f} Hz "
            "fold back (eRPM itself is unaffected)"
        )
    if motion["gaps"]:
        notes.append(f"{motion['gaps']} gaps in the log")
    if header.get("gyro_hardware_lpf") == "0":
        notes.append(
            "gyro_hardware_lpf NORMAL: the gyro chip attenuates lines above about 250 Hz even in "
            "gyroUnfilt"
        )
    if header.get("motor_poles") == "14":
        notes.append(
            "motor_poles is 14, the firmware default: count the magnets, a wrong count scales "
            "every eRPM value"
        )
    return notes
