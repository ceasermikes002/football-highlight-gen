"""Download the official macOS arm64 Metal llama.cpp release binary and Qwen2.5-VL GGUF weights.

Stores everything locally under ``outputs/bin/llama-cpp`` and ``outputs/models/vlm`` so nothing
depends on Homebrew or global system packages—matching how Tauri 2 sidecars are packaged.
"""

from __future__ import annotations

import argparse
import stat
import tarfile
import time
import zipfile
from pathlib import Path

import requests

BIN_DIR = Path("outputs/bin/llama-cpp")
VLM_DIR = Path("outputs/models/vlm")

HF_REPOS = {
    "7b": "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
    "3b": "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
}


def stream_download(session: requests.Session, url: str, dest: Path, max_retries: int = 10) -> None:
    """Resumable streaming download using HTTP Range headers and automatic retry on transient timeouts."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, max_retries + 1):
        existing = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        t0 = time.perf_counter()
        session_bytes = 0

        try:
            with session.get(url, headers=headers, stream=True, timeout=60) as resp:
                if resp.status_code == 416:
                    # Already complete on disk.
                    tmp.rename(dest)
                    print(f"  OK (resumed complete) -> {dest}", flush=True)
                    return
                resp.raise_for_status()

                # If server honored Range (206), append; otherwise restart from 0.
                resuming = resp.status_code == 206 and existing > 0
                mode = "ab" if resuming else "wb"
                base_offset = existing if resuming else 0
                content_len = int(resp.headers.get("content-length", "0"))
                total = (base_offset + content_len) if content_len > 0 else 0

                if resuming:
                    print(f"  Resuming {dest.name} from {base_offset / 1e6:.1f}/{total / 1e6:.1f} MB ...", flush=True)

                last_print = t0
                with tmp.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 512):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        session_bytes += len(chunk)
                        now = time.perf_counter()
                        if now - last_print >= 5.0:
                            cur = base_offset + session_bytes
                            speed = (session_bytes / 1e6) / max(now - t0, 1e-6)
                            if total > 0:
                                pct = 100.0 * cur / total
                                eta = (total - cur) / max(session_bytes / max(now - t0, 1e-6), 1.0)
                                print(
                                    f"  {dest.name}: {pct:5.1f}% ({cur/1e6:.1f}/{total/1e6:.1f} MB) @ {speed:.1f} MB/s ETA {eta:.0f}s",
                                    flush=True,
                                )
                            else:
                                print(f"  {dest.name}: {cur/1e6:.1f} MB @ {speed:.1f} MB/s", flush=True)
                            last_print = now

            final_size = tmp.stat().st_size
            if total > 0 and final_size < total:
                raise requests.exceptions.ConnectionError(f"Short read: {final_size}/{total} bytes")

            tmp.rename(dest)
            elapsed = time.perf_counter() - t0
            print(
                f"  OK -> {dest} ({final_size / 1e6:.1f} MB; this leg {session_bytes / 1e6:.1f} MB in {elapsed:.1f}s)",
                flush=True,
            )
            return
        except (requests.exceptions.RequestException, TimeoutError) as exc:
            if attempt >= max_retries:
                raise
            wait_s = min(15, 2 * attempt)
            print(f"  [retry {attempt}/{max_retries}] {exc} — resuming in {wait_s}s ...", flush=True)
            time.sleep(wait_s)


def install_llama_binary(session: requests.Session) -> Path:
    existing = list(BIN_DIR.rglob("llama-server"))
    if existing:
        print(f"[cached] llama-server at {existing[0]}")
        return existing[0]

    print("Fetching latest ggml-org/llama.cpp macOS arm64 release ...", flush=True)
    rel = session.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
        headers={"User-Agent": "football-highlight-gen/0.1"},
        timeout=30,
    )
    rel.raise_for_status()
    releases = rel.json()

    tag = ""
    asset = None
    for data in releases:
        for a in data.get("assets", []):
            name = a["name"].lower()
            if "macos-arm64" in name and (name.endswith(".tar.gz") or name.endswith(".zip")):
                tag = data["tag_name"]
                asset = a
                break
        if asset is not None:
            break
    if asset is None:
        raise RuntimeError("Could not find macos-arm64 asset in recent llama.cpp releases")

    archive_path = BIN_DIR / asset["name"]
    print(f"Downloading {asset['name']} ({asset['size'] / 1e6:.1f} MB) from {tag} ...", flush=True)
    stream_download(session, asset["browser_download_url"], archive_path)

    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(BIN_DIR)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(BIN_DIR)
    archive_path.unlink(missing_ok=True)

    found = list(BIN_DIR.rglob("llama-server"))
    if not found:
        raise RuntimeError("llama-server binary not found after extraction")
    server_bin = found[0]
    server_bin.chmod(server_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Installed llama-server at {server_bin}", flush=True)
    return server_bin


def download_vlm_weights(session: requests.Session, size: str) -> tuple[Path, Path]:
    repo = HF_REPOS[size]
    print(f"Inspecting Hugging Face repo {repo} ...", flush=True)
    tree = session.get(f"https://huggingface.co/api/models/{repo}/tree/main", timeout=30)
    tree.raise_for_status()
    items = tree.json()

    model_item = None
    mmproj_item = None
    for item in items:
        p = item.get("path", "")
        low = p.lower()
        if low.endswith(".gguf"):
            if "mmproj" in low and ("q8_0" in low or "f16" in low or mmproj_item is None):
                if mmproj_item is None or "q8_0" in low:
                    mmproj_item = item
            elif "q4_k_m" in low:
                model_item = item

    if model_item is None or mmproj_item is None:
        raise RuntimeError(f"Missing Q4_K_M or mmproj GGUF in {repo}: {[i.get('path') for i in items]}")

    mmproj_path = VLM_DIR / mmproj_item["path"]
    model_path = VLM_DIR / model_item["path"]

    for item, dest in ((mmproj_item, mmproj_path), (model_item, model_path)):
        expected = int(item.get("size", 0))
        if dest.exists() and (expected == 0 or dest.stat().st_size >= expected * 0.99):
            print(f"[cached] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            continue
        url = f"https://huggingface.co/{repo}/resolve/main/{item['path']}"
        print(f"Downloading {item['path']} ({expected / 1e6:.1f} MB) ...", flush=True)
        stream_download(session, url, dest)

    return model_path, mmproj_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Set up local llama.cpp Metal binary and Qwen2.5-VL GGUF.")
    parser.add_argument("--size", choices=["3b", "7b"], default="7b", help="Qwen2.5-VL model size")
    parser.add_argument("--bin-only", action="store_true", help="Only install llama.cpp binary")
    args = parser.parse_args()

    with requests.Session() as session:
        server_bin = install_llama_binary(session)
        if not args.bin_only:
            model_path, mmproj_path = download_vlm_weights(session, args.size)
            print(f"\nReady:\n  server: {server_bin}\n  model:  {model_path}\n  mmproj: {mmproj_path}")


if __name__ == "__main__":
    main()
