"""Download open-source football/soccer ball detection YOLO weights from Hugging Face."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

MODELS_DIR = Path("outputs/bench/models")

CANDIDATES: list[dict[str, str]] = [
    {
        "name": "martinjolif_ball_v11n.pt",
        "repo": "martinjolif/yolo-football-ball-detection",
        "url": "https://huggingface.co/martinjolif/yolo-football-ball-detection/resolve/main/yolo-football-ball-detection.pt",
    },
    {
        "name": "acatorcini_ball_v9.pt",
        "repo": "acatorcini/yolov9-soccer-ball",
        "url": "https://huggingface.co/acatorcini/yolov9-soccer-ball/resolve/main/v9b_best.pt",
    },
    {
        "name": "uisikdag_football_v8.pt",
        "repo": "uisikdag/yolo-v8-football-players-detection",
        "url": "https://huggingface.co/uisikdag/yolo-v8-football-players-detection/resolve/main/best.pt",
    },
    {
        "name": "easychamp_football_v8.pt",
        "repo": "aabyzov/easychamp-player-detection-yolov8",
        "url": "https://huggingface.co/aabyzov/easychamp-player-detection-yolov8/resolve/main/player_detection_best.pt",
    },
]


def discover_pt_file(repo: str) -> str | None:
    """Fallback: query HF repo tree API to find the first .pt file if the expected filename differs."""
    api_url = f"https://huggingface.co/api/models/{repo}/tree/main"
    req = urllib.request.Request(api_url, headers={"User-Agent": "football-highlight-bench/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        for item in items:
            path = item.get("path", "")
            if path.endswith(".pt"):
                return f"https://huggingface.co/{repo}/resolve/main/{path}"
    except Exception:
        return None
    return None


def download_file(url: str, dest: Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "football-highlight-bench/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if len(data) < 100_000:
            return False
        dest.write_bytes(data)
        return True
    except urllib.error.HTTPError as exc:
        print(f"  HTTP {exc.code} for {url}")
        return False


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for item in CANDIDATES:
        dest = MODELS_DIR / item["name"]
        if dest.exists() and dest.stat().st_size > 100_000:
            print(f"[cached] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue

        print(f"[download] {item['name']} from {item['repo']} ...")
        ok = download_file(item["url"], dest)
        if not ok:
            alt = discover_pt_file(item["repo"])
            if alt:
                print(f"  Retrying discovered URL: {alt}")
                ok = download_file(alt, dest)

        if ok:
            print(f"  OK -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"  FAILED -> skipping {item['name']}")


if __name__ == "__main__":
    main()
