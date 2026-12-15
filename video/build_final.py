"""Cut the final ALERT-GSG video: Gemini (Veo) live-action clips + Manim
animations, with chapter titles, colour matching, AI-content labels,
cross-fades, soft ambient sound and an end-credits card. Needs ffmpeg.

    python video/build_final.py GEMINI_DIR ANIM_DIR OUT.mp4 [--demo DEMO.mp4] [--short]

GEMINI_DIR: g0.mp4 (drone), g1.mp4 (logging), g4.mp4 (satellite),
            g6.mp4 (rangers), g7.mp4 (cleared hillside), g8.mp4 (sunrise/sapling)
ANIM_DIR:   01_Intro_3D.mp4 ... 10_Conclusion_3D.mp4
Without --demo a short "Live demo" card marks where the screen recording goes.
--short makes a ~5 minute cut: live-action clips 1.25x, animations 1.5x,
and the fair-test and model-in-action animations left out.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

W, H, FPS, FADE = 1920, 1080, 30, 0.6
SERIF = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
SANS = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
SANS_B = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
GRADE = "eq=saturation=0.88:contrast=1.05:brightness=-0.015,colorbalance=bs=0.04:bm=0.02:rs=-0.02"
TMP = Path(tempfile.mkdtemp(prefix="alertgsg_build_"))


def run(cmd):
    subprocess.run(cmd, check=True)


def txt(s: str) -> str:
    p = TMP / f"t{abs(hash(s))}.txt"
    p.write_text(s)
    return str(p)


def fade_alpha(start: float, end: float, ramp: float = 0.6) -> str:
    return f"if(lt(t,{start}),0,if(lt(t,{start + ramp}),(t-{start})/{ramp},if(lt(t,{end - ramp}),1,if(lt(t,{end}),({end}-t)/{ramp},0))))"


def chapter(num: int, title: str, dur: float) -> str:
    a = fade_alpha(0.5, dur - 0.3)
    return ",".join([
        f"drawbox=x=0:y=ih-330:w=iw:h=330:color=black@0.38:t=fill",
        f"drawtext=fontfile={SANS_B}:textfile={txt(f'CHAPTER {num}')}:fontcolor=0xFFD34D:fontsize=30:x=110:y=h-250:alpha='{a}'",
        f"drawtext=fontfile={SERIF}:textfile={txt(title)}:fontcolor=white:fontsize=92:x=110:y=h-205:shadowcolor=black@0.6:shadowx=3:shadowy=3:alpha='{a}'",
    ])


def ai_label(dur: float) -> str:
    a = fade_alpha(0.2, dur - 0.1, 0.4)
    return f"drawtext=fontfile={SANS}:textfile={txt('AI-generated illustration (Google Gemini)')}:fontcolor=white@0.75:fontsize=24:x=48:y=40:alpha='{a}'"


def center_line(text: str, size: int, y: str, start: float, dur: float, font: str = SERIF, color: str = "white") -> str:
    a = fade_alpha(start, dur - 0.3)
    return f"drawtext=fontfile={font}:textfile={txt(text)}:fontcolor={color}:fontsize={size}:x=(w-text_w)/2:y={y}:shadowcolor=black@0.7:shadowx=3:shadowy=3:alpha='{a}'"


SPEED = {"gemini": 1.0, "anim": 1.0}


def gemini_seg(src: Path, ss: float, dur: float, overlay: str, out: Path, has_audio: bool, gain_db: float = 8.0):
    sp = SPEED["gemini"]
    vf = f"setpts=PTS/{sp},scale={W}:{H}:flags=lanczos,fps={FPS},{GRADE},{overlay},format=yuv420p,setsar=1"
    if has_audio:
        af = f"atempo={sp},volume={gain_db}dB,afade=t=in:d=0.6,afade=t=out:st={dur - 0.8}:d=0.8,aresample=48000,aformat=channel_layouts=stereo"
        run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(ss), "-t", str(dur * sp), "-i", str(src), "-t", str(dur), "-vf", vf, "-af", af, "-c:v", "libx264", "-crf", "17", "-c:a", "aac", "-b:a", "192k", str(out)])
    else:
        run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(ss), "-t", str(dur * sp), "-i", str(src), "-f", "lavfi", "-t", str(dur), "-i", "anullsrc=r=48000:cl=stereo", "-vf", vf, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "17", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)])


def anim_seg(src: Path, out: Path, speed: float | None = None):
    sp = SPEED["anim"] if speed is None else speed
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-vf", f"setpts=PTS/{sp},scale={W}:{H},fps={FPS},format=yuv420p,setsar=1", "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "17", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)])


def card_seg(dur: float, overlay: str, out: Path):
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=0x111418:s={W}x{H}:r={FPS}:d={dur}", "-f", "lavfi", "-t", str(dur), "-i", "anullsrc=r=48000:cl=stereo", "-vf", f"{overlay},format=yuv420p,setsar=1", "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "17", "-c:a", "aac", "-shortest", str(out)])


def duration(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True)
    return float(r.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gemini_dir")
    ap.add_argument("anim_dir")
    ap.add_argument("out")
    ap.add_argument("--demo")
    ap.add_argument("--short", action="store_true", help="~5 minute cut")
    a = ap.parse_args()
    if a.short:
        SPEED.update(gemini=1.25, anim=1.5)
    G, A = Path(a.gemini_dir), Path(a.anim_dir)
    anim = {p.name[:2]: p for p in A.glob("[0-9][0-9]_*.mp4")}
    segs: list[Path] = []

    def seg(name):
        p = TMP / f"{len(segs):02d}_{name}.mp4"
        segs.append(p)
        return p

    k = 0.8 if a.short else 1.0  # shorter live-action shots in the short cut
    # 1 · opening drone shot with the hook line
    d = 6.0 * k
    gemini_seg(G / "g0.mp4", 0.3, d, ",".join([ai_label(d), center_line("Every week, satellites watch the world's forests.", 62, "h*0.76", 1.0, d)]), seg("open"), True)
    # 2 · satellite
    d = 5.0 * k
    gemini_seg(G / "g4.mp4", 2.0, d, ",".join([ai_label(d), center_line("Can they tell rangers where to go next?", 54, "h*0.78", 0.8, d)]), seg("sat"), True)
    anim_seg(anim["01"], seg("a01"))
    # chapter 1 · the problem
    d = 5.5 * k
    gemini_seg(G / "g1.mp4", 1.0, d, ",".join([ai_label(d), chapter(1, "The problem", d)]), seg("ch1"), True)
    anim_seg(anim["02"], seg("a02"))
    # chapter 2 · approach: the HMM and the pipeline (title card over the opening forest, later part)
    d = 4.5 * k
    gemini_seg(G / "g0.mp4", 5.3, d, ",".join([ai_label(d), chapter(2, "Our approach", d)]), seg("ch2"), True)
    anim_seg(anim["03"], seg("a03"))
    anim_seg(anim["04"], seg("a04"))
    # chapter 3 · planning
    d = 5.5 * k
    gemini_seg(G / "g6.mp4", 1.0, d, ",".join([ai_label(d), chapter(3, "Planning the patrols", d)]), seg("ch3"), True)
    anim_seg(anim["05"], seg("a05"))
    # chapter 4 · live demo
    if a.demo:
        d = 3.0
        card_seg(d, chapter(4, "Live demo", d), seg("ch4"))
        anim_seg(Path(a.demo), seg("demo"), speed=1.0)
    else:
        d = 4.0
        card_seg(d, ",".join([chapter(4, "Live demo", d), center_line("Insert your screen recording here (about 2 minutes)", 40, "h*0.40", 0.6, d, SANS, "0xFFD34D")]), seg("ch4"))
    # chapter 5 · results
    d = 5.5 * k
    gemini_seg(G / "g7.mp4", 0.4, d, ",".join([ai_label(d), chapter(5, "Results", d)]), seg("ch5"), True)
    if not a.short:
        anim_seg(anim["07"], seg("a07"))
        anim_seg(anim["08"], seg("a08"))
    anim_seg(anim["09"], seg("a09"))
    # chapter 6 · what we learned (sunrise)
    d = 6.0 * k
    gemini_seg(G / "g8.mp4", 0.0, d, ",".join([ai_label(d), chapter(6, "What we learned", d)]), seg("ch6"), False)
    anim_seg(anim["10"], seg("a10"))
    # end credits over the sapling / misty forest
    d = 8.0
    credits = ",".join([
        "drawbox=x=0:y=0:w=iw:h=ih:color=black@0.42:t=fill",
        center_line("ALERT-GSG", 96, "h*0.26", 0.6, d),
        center_line("Patrolling without patrol data", 40, "h*0.26+120", 0.9, d, SANS, "0xD8DEE3"),
        center_line("Bilal Ahmed  ·  Hamza Irfan  ·  Riyan Khalid", 36, "h*0.26+200", 1.2, d, SANS, "white"),
        center_line("github.com/bil332204-code/AI_ESE_PROJECT", 34, "h*0.26+270", 1.5, d, SANS, "0x58C4DD"),
        center_line("Live-action shots: AI-generated with Google Gemini (Veo)  ·  Animations: Manim (by the team)", 26, "h*0.80", 1.8, d, SANS, "0xB7C0C7"),
        center_line("Data: Hansen/UMD Global Forest Change (CC BY 4.0)  ·  Global Forest Watch / WRI (CC BY 4.0)", 26, "h*0.80+40", 1.8, d, SANS, "0xB7C0C7"),
        f"fade=t=out:st={d - 1.2}:d=1.2",
    ])
    gemini_seg(G / "g8.mp4", 7.5, d, credits, seg("credits"), False)

    # join with cross-fades (video) and cross-fades (audio)
    durs = [duration(s) for s in segs]
    inputs = sum([["-i", str(s)] for s in segs], [])
    fv, fa, pv, pa, off = [], [], "[0:v]", "[0:a]", 0.0
    for i in range(1, len(segs)):
        off += durs[i - 1] - FADE
        fv.append(f"{pv}[{i}:v]xfade=transition=fade:duration={FADE}:offset={off:.3f}[v{i}]")
        fa.append(f"{pa}[{i}:a]acrossfade=d={FADE}[a{i}]")
        pv, pa = f"[v{i}]", f"[a{i}]"
    graph = ";".join(fv + fa) + f";{pv}fade=t=in:st=0:d=1.0[vout]"
    run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph, "-map", "[vout]", "-map", pa, "-c:v", "libx264", "-crf", "19", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out])
    t = duration(Path(a.out))
    print(f"wrote {a.out}  {int(t // 60)}:{int(t % 60):02d}  ({len(segs)} segments)")
    acc = 0.0
    for s, dd in zip(segs, durs):
        print(f"  {int(acc // 60)}:{int(acc % 60):02d}  {s.name}")
        acc += dd - FADE


if __name__ == "__main__":
    main()
