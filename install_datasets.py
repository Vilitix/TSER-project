"""Install the 63 TSER datasets from https://zenodo.org/records/11236865."""

import hashlib
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
URL = "https://zenodo.org/records/11236865/files/TSER%20Archive%20Datasets%202024.zip"
MD5 = "7f115fd9b716a584e25749d4eff883f9"


def complete(root):
    folders = [p for p in root.glob("*") if p.is_dir()]
    for folder in folders:
        for split in ("TRAIN", "TEST"):
            path = folder / f"{folder.name}_{split}.ts"
            if not path.is_file() or not path.stat().st_size:
                return False
    return len(folders) == 63


def main():
    target = DATA / "TSER"
    if complete(target):
        print(f"All 63 datasets already installed in {target}")
        return
    if target.exists():
        raise SystemExit(f"Incomplete installation. Move {target} aside and retry.")

    # The published ZIP uses Deflate64, unsupported by Python zipfile.
    seven_zip = shutil.which("7z") or shutil.which("7zz")
    if not seven_zip and not shutil.which("unzip"):
        raise SystemExit("Add 7-Zip or unzip with Deflate64 support to PATH and retry.")

    DATA.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as temp:
        archive = Path(temp) / "tser.zip"
        print("Downloading TSER from Zenodo (~900 MB)...", flush=True)
        checksum = hashlib.md5(usedforsecurity=False)
        with urllib.request.urlopen(URL, timeout=120) as response:
            with archive.open("wb") as out:
                while chunk := response.read(4 * 1024 * 1024):
                    checksum.update(chunk)
                    out.write(chunk)
                    print(f"\r{out.tell() // 1_000_000} MB", end="", flush=True)
        print()
        if checksum.hexdigest() != MD5:
            raise SystemExit("Zenodo checksum mismatch. Please retry.")

        print("Extracting datasets...", flush=True)
        staging = Path(temp) / "TSER"
        if seven_zip:
            subprocess.run([seven_zip, "x", archive, f"-o{staging}"], check=True)
        else:
            subprocess.run(["unzip", "-q", archive, "-d", staging], check=True)
        if not complete(staging):
            raise SystemExit("Expected 63 TSER datasets with train and test splits.")
        staging.rename(target)
    print(f"Installed all 63 datasets in {target}")


if __name__ == "__main__":
    main()
