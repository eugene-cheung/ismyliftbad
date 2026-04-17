#!/usr/bin/env python3
"""
Step 1: Download **lifting / powerlifting meet** footage from YouTube (or any yt-dlp URL),
then slice with FFmpeg into 5–10s clips under ``data/clips/``.

Use official meet channels, federation playlists, or weight-class search results
as ``--url`` / ``config/meets.json`` sources so the dataset stays on-topic (squat
platforms, IPF-style meets, etc.). yt-dlp pulls the stream; you are responsible
for rights and YouTube Terms of Service.

Requires **ffmpeg** and **ffprobe** (https://ffmpeg.org/download.html): on PATH, or set
``FFMPEG`` / ``FFPROBE`` to the full path to each ``.exe``, or pass ``--ffmpeg`` / ``--ffprobe``.

Examples:
  python scripts/step1_download_clips.py --url "https://www.youtube.com/watch?v=VIDEO_ID" \\
    --meet "IPF Worlds" --weight-class "93kg"

  python scripts/step1_download_clips.py --config config/meets.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import yt_dlp
except ImportError:
    print("Install yt-dlp: pip install -r requirements.txt", file=sys.stderr)
    raise


def _resolve_tool(name: str, cli_path: str | None, env_keys: tuple[str, ...]) -> str:
    """Resolve ffmpeg or ffprobe: CLI flag > env vars > PATH."""
    if cli_path:
        p = Path(cli_path)
        if p.is_dir():
            p = p / f"{name}.exe" if sys.platform == "win32" else p / name
        if p.is_file():
            return str(p.resolve())
        raise FileNotFoundError(f"CLI path for {name} not found: {cli_path}")
    for k in env_keys:
        raw = os.environ.get(k)
        if raw:
            p = Path(raw)
            if p.is_file():
                return str(p.resolve())
    found = shutil.which(name)
    if found:
        return found
    exe = f"{name}.exe" if sys.platform == "win32" else name
    raise FileNotFoundError(
        f"{exe} not found. Install FFmpeg, add its bin folder to PATH, or set "
        f"{' / '.join(env_keys)} to the full path of {exe} (see https://ffmpeg.org/download.html)."
    )


def resolve_ffmpeg_tools(
    ffmpeg_cli: str | None,
    ffprobe_cli: str | None,
) -> tuple[str, str]:
    ffmpeg = _resolve_tool(
        "ffmpeg",
        ffmpeg_cli,
        ("FFMPEG", "FFMPEG_PATH"),
    )
    if ffprobe_cli is None:
        sibling = Path(ffmpeg).parent / ("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
        if sibling.is_file():
            ffprobe_cli = str(sibling)
    ffprobe = _resolve_tool(
        "ffprobe",
        ffprobe_cli,
        ("FFPROBE", "FFPROBE_PATH"),
    )
    return ffmpeg, ffprobe


def sanitize_segment(s: str, max_len: int = 80) -> str:
    s = s.strip()
    s = re.sub(r'[<>:"/\\|?*]', "_", s)
    s = re.sub(r"\s+", "_", s)
    return s[:max_len] if len(s) > max_len else s


def probe_duration_seconds(video_path: Path, ffprobe_exe: str) -> float:
    cmd = [
        ffprobe_exe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def segment_video_variable(
    video_path: Path,
    out_dir: Path,
    seg_min: float,
    seg_max: float,
    stem_prefix: str,
    *,
    ffmpeg_exe: str,
    ffprobe_exe: str,
    copy_codec: bool = True,
) -> int:
    """Slice video into clips of random length in [seg_min, seg_max] seconds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total = probe_duration_seconds(video_path, ffprobe_exe)
    start = 0.0
    idx = 0
    while start < total:
        seg_len = random.uniform(seg_min, seg_max)
        end = min(start + seg_len, total)
        actual = end - start
        if actual < min(seg_min * 0.5, 2.0):
            break
        out_file = out_dir / f"{stem_prefix}_clip_{idx:04d}.mp4"
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            str(start),
            "-i",
            str(video_path),
            "-t",
            str(actual),
        ]
        if copy_codec:
            cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
        else:
            cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "fast", "-c:a", "aac", "-b:a", "192k"]
        cmd.append(str(out_file))
        subprocess.run(cmd, check=True)
        start = end
        idx += 1
    return idx


def download_video(url: str, out_dir: Path) -> dict:
    """Download one video; return dict with path, id, title for naming clip folders."""
    out_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(out_dir / "%(id)s.%(ext)s")
    ydl_opts = {
        "outtmpl": outtmpl,
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if not info:
            raise RuntimeError(f"No info returned for {url}")
        vid = info.get("id") or "unknown"
        title = info.get("title") or "video"
        ext = (info.get("ext") or "mp4").lower()
        expected = out_dir / f"{vid}.{ext}"
        if expected.is_file():
            path = expected
        elif (out_dir / f"{vid}.mp4").is_file():
            path = out_dir / f"{vid}.mp4"
        else:
            path = None
            for p in out_dir.iterdir():
                if p.is_file() and p.name.startswith(vid + ".") and p.suffix.lower() in {".mp4", ".webm", ".mkv"}:
                    path = p
                    break
            if path is None:
                for p in sorted(out_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                    if p.is_file() and p.suffix.lower() in {".mp4", ".webm", ".mkv"}:
                        path = p
                        break
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Could not locate downloaded file for {url} in {out_dir}")
    return {"path": path, "id": vid, "title": title}


def load_sources_from_config(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    sources = data.get("sources")
    if not isinstance(sources, list):
        raise ValueError("Config must contain a 'sources' array")
    out = []
    for i, s in enumerate(sources):
        if not isinstance(s, dict) or "url" not in s:
            raise ValueError(f"sources[{i}] must be an object with 'url'")
        out.append(
            {
                "url": s["url"],
                "meet": s.get("meet") or "unknown_meet",
                "weight_class": s.get("weight_class") or "open",
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download meet videos and slice into short clips.")
    p.add_argument("--url", help="Single YouTube (or yt-dlp supported) URL")
    p.add_argument("--meet", default="unknown_meet", help="Meet label for folder layout")
    p.add_argument("--weight-class", default="open", dest="weight_class", help="Weight class label")
    p.add_argument("--config", type=Path, help="JSON config with sources[].url, meet, weight_class")
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Root folder for raw/ and clips/ (default: ./data)",
    )
    p.add_argument(
        "--segment-min",
        type=float,
        default=5.0,
        help="Minimum clip length in seconds (default: 5)",
    )
    p.add_argument(
        "--segment-max",
        type=float,
        default=10.0,
        help="Maximum clip length in seconds (default: 10)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducible clip boundaries",
    )
    p.add_argument(
        "--reencode",
        action="store_true",
        help="Re-encode clips instead of stream copy (slower, more accurate cuts)",
    )
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="Only segment: use existing file at --existing-video (per run or single)",
    )
    p.add_argument(
        "--existing-video",
        type=Path,
        help="Video file to segment when using --skip-download with a single URL/config entry",
    )
    p.add_argument(
        "--ffmpeg",
        metavar="PATH",
        help="Path to ffmpeg.exe (or folder containing it); else FFMPEG env or PATH",
    )
    p.add_argument(
        "--ffprobe",
        metavar="PATH",
        help="Path to ffprobe.exe (or folder containing it); else FFPROBE env or PATH",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    if args.segment_min > args.segment_max:
        print("--segment-min must be <= --segment-max", file=sys.stderr)
        return 2

    try:
        ffmpeg_exe, ffprobe_exe = resolve_ffmpeg_tools(args.ffmpeg, args.ffprobe)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2

    if args.config:
        sources = load_sources_from_config(args.config)
    elif args.url:
        sources = [{"url": args.url, "meet": args.meet, "weight_class": args.weight_class}]
    else:
        print("Provide --url or --config", file=sys.stderr)
        return 2

    raw_root = args.data_root / "raw"
    clips_root = args.data_root / "clips"

    if args.skip_download:
        if not args.existing_video:
            print("--skip-download requires --existing-video", file=sys.stderr)
            return 2
        if len(sources) != 1:
            print("--skip-download supports only one source; use a single --url or one entry in config", file=sys.stderr)
            return 2

    for src in sources:
        url = src["url"]
        meet = sanitize_segment(str(src["meet"]))
        wc = sanitize_segment(str(src["weight_class"]))
        raw_dir = raw_root / meet / wc

        if args.skip_download:
            video_path = args.existing_video.resolve()
            meta_stem = sanitize_segment(video_path.stem, max_len=120)
        else:
            print(f"Downloading: {url} -> {raw_dir}")
            meta = download_video(url, raw_dir)
            video_path = meta["path"]
            meta_stem = sanitize_segment(f"{meta['title']}_{meta['id']}", max_len=120)

        if not video_path.is_file():
            print(f"Missing file: {video_path}", file=sys.stderr)
            return 2

        stem = meta_stem
        clip_dir = clips_root / meet / wc / stem
        print(f"Segmenting ({args.segment_min}-{args.segment_max}s): {video_path.name} -> {clip_dir}")
        n = segment_video_variable(
            video_path,
            clip_dir,
            args.segment_min,
            args.segment_max,
            stem_prefix=stem,
            ffmpeg_exe=ffmpeg_exe,
            ffprobe_exe=ffprobe_exe,
            copy_codec=not args.reencode,
        )
        print(f"  wrote {n} clip(s)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
