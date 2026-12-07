"""Download RDD2022 (Road Damage Dataset 2022) zip files.

Usage:
    python scripts/download_rdd2022.py --countries India Czech
    python scripts/download_rdd2022.py --countries all        # ~13 GB, Norway alone is 9.9 GB

Dataset: https://github.com/sekilab/RoadDamageDetector
Mirror : https://figshare.com/articles/dataset/21431547
The original S3 links now often return 403. When S3 fails, the script falls back to the
figshare mirror. Figshare only has ONE combined 13 GB zip (RDD2022_released_through_CRDDC2022.zip)
that contains one zip per country (RDD2022/India.zip, ...). Those inner zips are "stored"
(not compressed), so we read the outer zip's directory with HTTP Range requests and download
only the byte range of the country zip we need (India = ~0.5 GB, not 13 GB).
If everything fails, download the zip manually from one of the pages above,
put it in data/raw/ and run this script again with --skip-download.
"""
import argparse
import io
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = ("https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/"
        "RDD2022/Country_Specific_Data_CRDDC2022/")
COUNTRIES = {
    "India": "RDD2022_India.zip",                       # ~0.5 GB
    "Japan": "RDD2022_Japan.zip",                       # ~1.0 GB
    "Czech": "RDD2022_Czech.zip",                       # ~0.25 GB
    "United_States": "RDD2022_United_States.zip",       # ~0.4 GB
    "China_MotorBike": "RDD2022_China_MotorBike.zip",   # ~0.2 GB
    "China_Drone": "RDD2022_China_Drone.zip",           # ~0.15 GB
    "Norway": "RDD2022_Norway.zip",                     # ~9.9 GB (big!)
}


def progress(block, block_size, total):
    if total > 0:
        pct = min(100, block * block_size * 100 / total)
        sys.stdout.write(f"\r  {pct:5.1f}%")
        sys.stdout.flush()


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already downloaded: {dest}")
        return True
    print(f"  downloading {url}")
    tmp = dest.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp, progress)
        tmp.rename(dest)
        print()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"\n  FAILED: {e}")
        tmp.unlink(missing_ok=True)
        return False


# figshare article 21431547, file id 38030910: one zip with RDD2022/<Country>.zip inside
FIGSHARE_URL = "https://ndownloader.figshare.com/files/38030910"
FIGSHARE = {name: f"RDD2022/{name}.zip" for name in COUNTRIES}  # country -> member in big zip


def _range(url: str, start: int, end: int) -> bytes:
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print(f"\n  retry {attempt + 1}: {e}")
            time.sleep(2 ** attempt)
    raise RuntimeError(f"range request failed: {url}")


class _HttpFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests (enough for zipfile)."""

    def __init__(self, url: str):
        self.url, self.pos, self.buf_start, self.buf = url, 0, -1, b""
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            if not (self.buf_start <= self.pos < self.buf_start + len(self.buf)):
                end = min(self.size, self.pos + max(1 << 20, n)) - 1
                self.buf_start, self.buf = self.pos, _range(self.url, self.pos, end)
            i = self.pos - self.buf_start
            piece = self.buf[i:i + n]
            out += piece
            self.pos += len(piece)
            n -= len(piece)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def download_from_figshare(country: str, dest: Path) -> bool:
    """Copy RDD2022/<country>.zip out of the big figshare zip using byte ranges."""
    print(f"  trying figshare mirror ({FIGSHARE[country]} inside the 13 GB zip)")
    tmp = dest.with_suffix(".part")
    try:
        f = _HttpFile(FIGSHARE_URL)
        info = zipfile.ZipFile(f).getinfo(FIGSHARE[country])
        if info.compress_type != zipfile.ZIP_STORED:
            raise RuntimeError("inner zip is compressed; cannot range-copy it")
        header = _range(FIGSHARE_URL, info.header_offset, info.header_offset + 29)
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        start = info.header_offset + 30 + name_len + extra_len
        total, chunk, done = info.compress_size, 16 << 20, 0
        with open(tmp, "wb") as out:
            while done < total:
                end = start + min(done + chunk, total) - 1
                out.write(_range(FIGSHARE_URL, start + done, end))
                done = min(done + chunk, total)
                sys.stdout.write(f"\r  {done * 100 / total:5.1f}%  ({done >> 20} / {total >> 20} MB)")
                sys.stdout.flush()
        tmp.rename(dest)
        print()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"\n  figshare FAILED: {e}")
        tmp.unlink(missing_ok=True)
        return False


def extract(zip_path: Path, out_dir: Path):
    print(f"  extracting {zip_path.name} -> {out_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    # Some archives contain more zips inside (e.g. the full RDD2022.zip)
    for inner in out_dir.rglob("*.zip"):
        marker = inner.with_suffix(".extracted")
        if not marker.exists():
            with zipfile.ZipFile(inner) as zf:
                zf.extractall(inner.parent)
            marker.touch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=["India"],
                    help=f"Any of {list(COUNTRIES)} or 'all'. Default: India")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--extract-dir", default="data/rdd2022")
    ap.add_argument("--skip-download", action="store_true",
                    help="Only extract zips already present in --raw-dir")
    args = ap.parse_args()

    raw, out = Path(args.raw_dir), Path(args.extract_dir)
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    names = list(COUNTRIES) if "all" in args.countries else args.countries
    failed = []
    for name in names:
        if name not in COUNTRIES:
            sys.exit(f"Unknown country '{name}'. Choose from {list(COUNTRIES)}")
        print(f"[{name}]")
        zp = raw / COUNTRIES[name]
        if not args.skip_download and not (download(BASE + COUNTRIES[name], zp)
                                           or download_from_figshare(name, zp)):
            failed.append(name)
            continue
        if zp.exists():
            extract(zp, out)
        else:
            failed.append(name)

    if failed:
        print("\nCould not get:", ", ".join(failed))
        print("Download those zips by hand from https://github.com/sekilab/RoadDamageDetector")
        print(f"or https://figshare.com/articles/dataset/21431547, put them in {raw}/, "
              "then run again with --skip-download.")
    print("\nNext step: python scripts/convert_to_yolo.py")


if __name__ == "__main__":
    main()
