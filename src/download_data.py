"""Download selected countries of RDD2022 from the authors' official FigShare copy.

The full archive is 13 GB, but it only stores one uncompressed zip per country.
This script uses HTTP range requests to fetch just the countries that are needed
(about 1.4 GB), checks them against the archive's CRC-32 values and extracts the
annotated training images.

Usage: python src/download_data.py --out <raw data folder>
"""
import argparse
import http.client
import io
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://ndownloader.figshare.com/files/38030910"
COUNTRIES = ["China_MotorBike", "Czech", "India", "United_States"]
CHUNK = 16 * 1024 * 1024


def fetch(start, end):
    """Return bytes start..end (inclusive) of the remote archive."""
    for attempt in range(6):
        try:
            request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise OSError(f"range requests not supported (HTTP {response.status})")
                data = response.read()
            if len(data) != end - start + 1:
                raise OSError("incomplete response")
            return data
        except (OSError, http.client.HTTPException):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


class RemoteFile(io.RawIOBase):
    """Seekable read-only view of the remote archive, used to read its file list."""

    def __init__(self):
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + {0: 0, 1: self.position, 2: self.size}[whence]
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        buffer[:count] = fetch(self.position, self.position + count - 1)
        self.position += count
        return count


def download(info, target):
    if info.compress_type != zipfile.ZIP_STORED:
        raise RuntimeError(f"{info.filename} is compressed, so it cannot be fetched directly")
    header = fetch(info.header_offset, info.header_offset + 29)
    name_length, extra_length = struct.unpack("<HH", header[26:30])
    start = info.header_offset + 30 + name_length + extra_length
    ranges = [(start + o, start + min(o + CHUNK, info.file_size) - 1) for o in range(0, info.file_size, CHUNK)]
    crc = 0
    with ThreadPoolExecutor(6) as pool, open(target, "wb") as file:
        for i in range(0, len(ranges), 12):  # small groups, so that little is held in memory
            for data in pool.map(lambda r: fetch(*r), ranges[i:i + 12]):
                crc = zlib.crc32(data, crc)
                file.write(data)
    if crc != info.CRC:
        target.unlink()
        raise RuntimeError(f"{info.filename}: checksum does not match, download again")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(), 1 << 20)) as archive:
        infos = {Path(i.filename).stem: i for i in archive.infolist()}
    for country in COUNTRIES:
        if (out / country / "train").is_dir():
            print(f"{country}: already there", flush=True)
            continue
        started, target = time.time(), out / f"{country}.zip"
        download(infos[country], target)
        with zipfile.ZipFile(target) as archive:
            members = [n for n in archive.namelist() if "/train/" in n]
            if not members:
                raise RuntimeError(f"{country}: no training files found, first names: {archive.namelist()[:5]}")
            archive.extractall(out, members)
        target.unlink()
        print(f"{country}: {infos[country].file_size / 1e6:.0f} MB verified, {len(members)} files, "
              f"{time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
