"""Download RDD2022 (Road Damage Dataset 2022) zip files.

Usage:
    python scripts/download_rdd2022.py --countries India Czech
    python scripts/download_rdd2022.py --countries all        # ~13 GB, Norway alone is 9.9 GB

Dataset: https://github.com/sekilab/RoadDamageDetector
Mirror : https://figshare.com/articles/dataset/21431547
If a link fails (403/404), download the zip manually from one of the pages above,
put it in data/raw/ and run this script again with --skip-download.
"""
import argparse
import sys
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
        if not args.skip_download and not download(BASE + COUNTRIES[name], zp):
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
