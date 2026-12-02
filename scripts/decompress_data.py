from __future__ import annotations

import argparse
import gzip
import shutil
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or extract gzip-compressed datasets in data/.")
    parser.add_argument("--check", action="store_true", help="Verify gzip integrity without extracting.")
    args = parser.parse_args()

    gz_files = sorted(DATA_DIR.glob("*.gz"))
    if not gz_files:
        print("No .gz files found in data/.")
        return

    for gz_path in gz_files:
        if args.check:
            with gzip.open(gz_path, "rb") as f:
                while f.read(1024 * 1024):
                    pass
            print(f"[OK] Verified gzip integrity: {gz_path.name}")
        else:
            out_path = gz_path.with_suffix("")
            with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            print(f"[Extracted] {gz_path.name} -> {out_path.name}")


if __name__ == "__main__":
    main()
