"""Download and extract the STAC situated negotiation corpus (no data in git).

Source: https://www.irit.fr/STAC/stac-situated-2018-05-04.zip

Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
(CC BY-NC-SA 4.0). See the archive LICENSE.txt after download.

Citation:
  Asher, N., Hunter, J., Morey, M., Benamara, F. & Afantenos, S. (2016).
  Discourse structure and dialogue acts in multiparty dialogue: the STAC corpus.
  In Proceedings of LREC 2016, pp. 2721-2727.

Usage:
  python scripts/download_stac.py
  python scripts/download_stac.py --dest data/stac
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

STAC_URL = "https://www.irit.fr/STAC/stac-situated-2018-05-04.zip"
ARCHIVE_NAME = "stac-situated-2018-05-04.zip"
EXTRACT_DIR = "stac-situated-2018-05-04"


def download(dest: Path, force: bool = False) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / ARCHIVE_NAME
    out_root = dest / EXTRACT_DIR

    if out_root.is_dir() and not force:
        soclogs = list(out_root.rglob("*.soclog"))
        if soclogs:
            print(f"Already extracted at {out_root} ({len(soclogs)} .soclog files). Use --force to re-download.")
            return out_root

    if not zpath.is_file() or force:
        print(f"Downloading {STAC_URL} -> {zpath}")
        urlretrieve(STAC_URL, zpath)
    else:
        print(f"Using existing zip {zpath}")

    if out_root.is_dir() and force:
        shutil.rmtree(out_root)

    print(f"Extracting to {dest}")
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(dest)

    if not out_root.is_dir():
        raise SystemExit(f"Expected extract folder {out_root} not found after unzip")

    n = len(list(out_root.rglob("*.soclog")))
    print(f"Done. Found {n} .soclog files under {out_root}")
    return out_root


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Download STAC situated negotiation corpus.")
    p.add_argument("--dest", type=Path, default=repo / "data" / "stac", help="Directory for zip and extract")
    p.add_argument("--force", action="store_true", help="Re-download and re-extract")
    args = p.parse_args()
    download(args.dest.resolve(), force=args.force)


if __name__ == "__main__":
    main()