"""Join the rendered clips into one video with cross-fades (needs ffmpeg).

    python video/assemble.py CLIP_DIR OUTPUT.mp4 [--demo DEMO.mp4]

CLIP_DIR must contain the numbered clips (01_*.mp4 ... 10_*.mp4). Without
--demo, a 5-second placeholder card marks where the live demo goes.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

FADE = 0.5
SERIF = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
SANS = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"


def duration(p: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def placeholder(path: Path, seconds: float = 5.0) -> None:
    draw = (
        f"drawtext=fontfile={SERIF}:text='Live demo':fontcolor=0xECEFF1:fontsize=96:x=(w-text_w)/2:y=h/2-120,"
        f"drawtext=fontfile={SANS}:text='Insert your screen recording here (about 2 minutes)':fontcolor=0xFFD34D:fontsize=40:x=(w-text_w)/2:y=h/2+20,"
        f"drawtext=fontfile={SANS}:text='terminal + dashboard · success case Hazara · failure case Diamer':fontcolor=0x9AA5AE:fontsize=32:x=(w-text_w)/2:y=h/2+90"
    )
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=0x111418:s=1920x1080:r=30:d={seconds}", "-vf", draw, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)


def normalise(src: Path, dst: Path) -> None:
    """Same size, frame rate and pixel format for every clip (needed by xfade)."""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x111418,fps=30,format=yuv420p,setsar=1", "-c:v", "libx264", "-crf", "18", str(dst)],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir")
    ap.add_argument("output")
    ap.add_argument("--demo")
    a = ap.parse_args()
    clip_dir = Path(a.clip_dir)
    work = Path(a.output).with_suffix("")
    work = work.parent / (work.name + "_parts")
    work.mkdir(parents=True, exist_ok=True)
    clips = sorted(p for p in clip_dir.glob("[0-9][0-9]_*.mp4"))
    demo = work / "06_demo.mp4"
    if a.demo:
        normalise(Path(a.demo), demo)
    else:
        placeholder(demo)
    ordered = [c for c in clips if c.name[:2] < "06"] + [demo] + [c for c in clips if c.name[:2] > "06"]
    norm = []
    for c in ordered:
        n = work / f"n_{c.name}"
        if c != demo:
            normalise(c, n)
        else:
            n = demo
        norm.append(n)
    durs = [duration(p) for p in norm]
    inputs = sum([["-i", str(p)] for p in norm], [])
    filt, prev, offset = [], "[0:v]", 0.0
    for i in range(1, len(norm)):
        offset += durs[i - 1] - FADE
        out = f"[v{i}]"
        filt.append(f"{prev}[{i}:v]xfade=transition=fade:duration={FADE}:offset={offset:.3f}{out}")
        prev = out
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filt), "-map", prev, "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.output]
    subprocess.run(cmd, check=True)
    total = duration(Path(a.output))
    print(f"wrote {a.output}: {int(total // 60)}:{int(total % 60):02d}")
    for c, d in zip(ordered, durs):
        print(f"  {c.name:28s} {d:5.1f}s")


if __name__ == "__main__":
    sys.exit(main())
