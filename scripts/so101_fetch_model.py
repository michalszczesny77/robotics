"""Download the SO-101 MuJoCo model (MuJoCo Menagerie, Apache-2.0) into data/models/so101/."""

import argparse
import json
import socket
import urllib.request
from pathlib import Path

REPO = "google-deepmind/mujoco_menagerie"
MODEL_DIR = "robotstudio_so101"
API = f"https://api.github.com/repos/{REPO}/contents"


def list_files(path: str) -> list[dict]:
    with urllib.request.urlopen(f"{API}/{path}", timeout=30) as resp:
        entries = json.load(resp)
    files = []
    for entry in entries:
        if entry["type"] == "dir":
            files.extend(list_files(entry["path"]))
        elif not entry["name"].endswith(".png"):
            files.append(entry)
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/models/so101")
    args = parser.parse_args()
    socket.setdefaulttimeout(60)
    out = Path(args.out)
    for entry in list_files(MODEL_DIR):
        dest = out / Path(entry["path"]).relative_to(MODEL_DIR)
        if dest.exists() and dest.stat().st_size == entry["size"]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(entry["download_url"], dest)
        print(f"downloaded {dest}")
    print(f"model ready: {out / 'scene.xml'}")


if __name__ == "__main__":
    main()
