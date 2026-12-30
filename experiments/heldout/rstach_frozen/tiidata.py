"""Download of single files from the TII Racing drone-racing dataset.

The dataset (E. Bosello et al., IEEE RA-L 9(4), 2024, doi 10.1109/LRA.2024.3371288, CC BY 4.0) is
published as two zip archives of several gigabytes, each split into chunks. HTTP range requests read
the archive index and then only the files that are needed. The program `curl` must be installed.
"""

import io
import os
import shutil
import subprocess
import zipfile

BASE_URL = "https://github.com/tii-racing/drone-racing-dataset/releases/download/v3.0.0/"
CHUNKS = {"autonomous": 3, "piloted": 7}
SENSORS = ("imu", "motors_thrust", "battery")  # the files that reference.py reads

MAX_REQUEST = 64 << 20  # bytes per range request
ATTEMPTS = 6


def archive_of(flight):
    """Archive that holds a flight: "autonomous" or "piloted"."""
    return "autonomous" if flight.split("-")[1].endswith("a") else "piloted"


class RemoteZip(io.RawIOBase):
    """Seekable read-only view of one chunked archive, for use with `zipfile.ZipFile`.

    Parameters
    ----------
    kind : {"autonomous", "piloted"}
    block : int
        Bytes fetched at once for small reads. The last few blocks are cached.
    """

    def __init__(self, kind, block=16 << 20):
        self.urls = [f"{BASE_URL}{kind}_zipchunk{i:02d}" for i in range(1, CHUNKS[kind] + 1)]
        self.sizes = [_remote_size(url) for url in self.urls]
        self.total, self.pos, self.block, self.cache = sum(self.sizes), 0, block, {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [offset, self.pos + offset, self.total + offset][whence]
        return self.pos

    def fetch(self, start, stop):
        """Bytes start..stop-1 of the joined archive."""
        out, base = [], 0
        for url, size in zip(self.urls, self.sizes):
            lo, hi = max(start, base), min(stop, base + size)
            while lo < hi:
                end = min(hi, lo + MAX_REQUEST)
                out.append(_get_range(url, lo - base, end - base))
                lo = end
            base += size
        return b"".join(out)

    def read(self, n=-1):
        n = self.total - self.pos if n < 0 else min(n, self.total - self.pos)
        if n >= 4 * self.block:
            data = self.fetch(self.pos, self.pos + n)
            self.pos += n
            return data
        out = b""
        while n > 0:
            b = self.pos // self.block
            if b not in self.cache:
                if len(self.cache) > 3:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[b] = self.fetch(b * self.block, min((b + 1) * self.block, self.total))
            start = self.pos - b * self.block
            data = self.cache[b][start : start + n]
            out += data
            self.pos += len(data)
            n -= len(data)
        return out

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _remote_size(url):
    """Size of a file in bytes; the last header counts because GitHub redirects the request."""
    headers = subprocess.run(["curl", "-sIL", "-m", "60", url], capture_output=True, text=True)
    sizes = [
        int(line.split(":")[1])
        for line in headers.stdout.splitlines()
        if line.lower().startswith("content-length")
    ]
    if not sizes:
        raise OSError(f"no answer from {url}")
    return sizes[-1]


def _get_range(url, start, stop):
    """Bytes start..stop-1 of one file."""
    for _ in range(ATTEMPTS):
        command = ["curl", "-sL", "-m", "600", "-r", f"{start}-{stop - 1}", url]
        data = subprocess.run(command, capture_output=True).stdout
        if len(data) == stop - start:
            return data
    raise OSError(f"range request failed: {url}")


def save_camera_zip(flight, path):
    """Save the zip of camera images of one flight, for example "flight-02a-ellipse", to `path`."""
    kind = archive_of(flight)
    archive = zipfile.ZipFile(RemoteZip(kind))
    member = f"{kind}/{flight}/camera_{flight}.zip"
    with archive.open(member) as source, open(path, "wb") as target:
        shutil.copyfileobj(source, target, 8 << 20)


def save_sensor_csv(flights, folder):
    """Save the inertial, motor-command and battery CSV files of the given flights.

    Files that exist already are skipped. Returns the paths of the new files.
    """
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for kind in CHUNKS:
        names = [
            f"{sensor}_{f}.csv" for f in flights if archive_of(f) == kind for sensor in SENSORS
        ]
        names = [n for n in names if not (folder / n).exists()]
        if not names:
            continue
        archive = zipfile.ZipFile(RemoteZip(kind, block=1 << 20))
        members = {os.path.basename(m): m for m in archive.namelist()}
        for name in names:
            (folder / name).write_bytes(archive.read(members[name]))
            saved.append(folder / name)
    return saved


def frames(path):
    """Yield (arrival time in us, JPEG bytes) in frame order from a camera zip.

    Nothing is unpacked to disk. The names inside the zip are `<frame>_<arrival time>.jpg`.
    """
    archive = zipfile.ZipFile(path)
    members = sorted(
        (os.path.basename(i.filename), i.filename)
        for i in archive.infolist()
        if i.filename.endswith(".jpg")
    )
    for base, name in members:
        yield int(base.split("_")[1][:-4]), archive.read(name)
