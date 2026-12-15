"""Final ~5 minute ALERT-GSG video with the team's voice-over.

    python video/build_voiced.py GEMINI_DIR ANIM_DIR DEMO.mp4 VOICE_DIR OUT.mp4

VOICE_DIR holds the cleaned narration (01_0000_bilal.wav ... 11_0438_bilal.wav, mono, -16 LUFS).
Each animation is sped up just enough to fit its narration (at most 1.6x), the demo
narration is split at sentence pauses and placed on the matching screen action, and the
forest ambience from the live-action clips is ducked under the voices.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import build_final as bf  # noqa: E402

FADE = bf.FADE
MAX_SPEED, LEAD, TAIL = 1.6, 0.6, 0.8

# demo narration: (file, from s, to s, at s into the demo), split at the speakers' own pauses
DEMO_VOICE = [
    ("06_0205_bilal", 0.00, 5.17, 0.6),    # system running live, 36 tests pass
    ("06_0205_bilal", 5.17, 10.38, 8.4),   # our own code: HMM and Stackelberg
    ("06_0205_bilal", 10.38, None, 19.6),  # one command starts the server
    ("07_0230_bilal", 0.00, 6.86, 25.5),   # each week the model sees only published alerts
    ("07_0230_bilal", 6.86, 12.07, 32.6),  # compared with the best baseline
    ("07_0230_bilal", 12.07, 19.13, 39.5), # clicking a cell explains why
    ("07_0230_bilal", 19.13, 21.58, 49.8), # ranger routes
    ("07_0230_bilal", 21.58, None, 56.6),  # offenders move 2-3 km
    ("08_0310_hamza", 0.00, 4.87, 65.5),   # real data: Hazara
    ("08_0310_hamza", 4.87, 8.33, 70.6),   # planned only from earlier years
    ("08_0310_hamza", 8.33, None, 79.6),   # 29 vs 28 percent, within noise
    ("09_0334_riyan", 0.00, 8.95, 89.5),   # here our method fails: Diamer
    ("09_0334_riyan", 8.95, 14.62, 99.6),  # hotspot rule covers twice as much
    ("09_0334_riyan", 14.62, None, 110.9), # also online
]
# narration that runs over a whole animation: (file, segment it starts on, offset into that segment)
ANIM_VOICE = {"a01": ("01_0000_bilal", "open", 0.8), "a02": ("02_0031_hamza", "a02", 0.5),
              "a03": ("03_0050_riyan", "a03", 0.5), "a04": ("04_0123_hamza", "a04", 0.5),
              "a05": ("05_0144_bilal", "a05", 0.5), "a09": ("10_0405_riyan", "a09", 0.5),
              "a10": ("11_0438_bilal", "a10", 0.5)}


def forest_bed(G: Path, seconds: float, out: Path):
    """Quiet wind-and-birdsong bed: the drone and hillside shots' own sound, alternated with 2 s cross-fades."""
    def load(name):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(G / name), "-vn", "-ac", "1", "-ar", "48000",
                              "-af", "highpass=f=120,lowpass=f=9000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32)[int(0.3 * 48000):-int(0.3 * 48000)]
        return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)
    parts, xf = [load("g0.mp4"), load("g7.mp4") * 0.8], 2 * 48000
    ramp = np.sin(np.linspace(0, np.pi / 2, xf)) ** 2
    bed, i = parts[0].copy(), 1
    while len(bed) < seconds * 48000:
        nxt = parts[i % 2]
        bed[-xf:] = bed[-xf:] * (1 - ramp) + nxt[:xf] * ramp
        bed = np.concatenate([bed, nxt[xf:]]); i += 1
    bed = (bed[: int(seconds * 48000)] * 0.012).astype(np.float32)  # about -38 dBFS RMS
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "-",
                    "-af", "afade=t=in:d=2,areverse,afade=t=in:d=3,areverse", str(out)], input=bed.tobytes(), check=True)


def main():
    G, A, DEMO, V, OUT = (Path(p) for p in sys.argv[1:6])
    anim = {p.name[:2]: p for p in A.glob("[0-9][0-9]_*.mp4")}
    vdur = {p.stem: bf.duration(p) for p in V.glob("*.wav")}
    bf.SPEED.update(gemini=1.25)
    k = 0.8
    segs: list[tuple[str, Path]] = []

    def seg(name):
        p = bf.TMP / f"{len(segs):02d}_{name}.mp4"
        segs.append((name, p))
        return p

    def fit(key, name, extra=0.0):
        """Speed for an animation so it is no shorter than its narration (+ lead/tail)."""
        L = bf.duration(anim[key])
        need = vdur[ANIM_VOICE[name][0]] + LEAD + TAIL - extra
        target = max(need, L / MAX_SPEED)
        return L / target

    d = 6.0 * k
    bf.gemini_seg(G / "g0.mp4", 0.3, d, bf.center_line("Every week, satellites watch the world's forests.", 62, "h*0.76", 1.0, d), seg("open"), True)
    d2 = 5.0 * k
    bf.gemini_seg(G / "g4.mp4", 2.0, d2, bf.center_line("Can they tell rangers where to go next?", 54, "h*0.78", 0.8, d2), seg("sat"), True)
    bf.anim_seg(anim["01"], seg("a01"), speed=fit("01", "a01", extra=d + d2 - 2 * FADE - 0.8))
    d = 5.5 * k
    bf.gemini_seg(G / "g1.mp4", 1.0, d, bf.chapter(1, "The problem", d), seg("ch1"), True)
    bf.anim_seg(anim["02"], seg("a02"), speed=fit("02", "a02"))
    d = 4.5 * k
    bf.gemini_seg(G / "g0.mp4", 5.3, d, bf.chapter(2, "Our approach", d), seg("ch2"), True)
    bf.anim_seg(anim["03"], seg("a03"), speed=fit("03", "a03"))
    bf.anim_seg(anim["04"], seg("a04"), speed=fit("04", "a04"))
    d = 5.5 * k
    bf.gemini_seg(G / "g6.mp4", 1.0, d, bf.chapter(3, "Planning the patrols", d), seg("ch3"), True)
    bf.anim_seg(anim["05"], seg("a05"), speed=fit("05", "a05"))
    d = 3.0
    bf.card_seg(d, bf.chapter(4, "Live demo", d), seg("ch4"))
    bf.anim_seg(DEMO, seg("demo"), speed=1.0)
    d = 5.5 * k
    bf.gemini_seg(G / "g7.mp4", 0.4, d, bf.chapter(5, "Results", d), seg("ch5"), True)
    bf.anim_seg(anim["09"], seg("a09"), speed=fit("09", "a09"))
    d = 6.0 * k
    bf.gemini_seg(G / "g8.mp4", 0.0, d, bf.chapter(6, "What we learned", d), seg("ch6"), False)
    bf.anim_seg(anim["10"], seg("a10"), speed=min(1.0 * bf.duration(anim["10"]) / (vdur["11_0438_bilal"] + LEAD + TAIL), MAX_SPEED))
    d = 8.0
    credits = ",".join([
        "drawbox=x=0:y=0:w=iw:h=ih:color=black@0.42:t=fill",
        bf.center_line("ALERT-GSG", 96, "h*0.26", 0.6, d),
        bf.center_line("Patrolling without patrol data", 40, "h*0.26+120", 0.9, d, bf.SANS, "0xD8DEE3"),
        bf.center_line("Bilal Ahmed  ·  Hamza Irfan  ·  Riyan Khalid", 36, "h*0.26+200", 1.2, d, bf.SANS, "white"),
        bf.center_line("github.com/bil332204-code/AI_ESE_PROJECT", 34, "h*0.26+270", 1.5, d, bf.SANS, "0x58C4DD"),
        bf.center_line("Live-action shots: AI-generated with Google Gemini (Veo)  ·  Animations: Manim (by the team)", 26, "h*0.80", 1.8, d, bf.SANS, "0xB7C0C7"),
        bf.center_line("Data: Hansen/UMD Global Forest Change (CC BY 4.0)  ·  Global Forest Watch / WRI (CC BY 4.0)", 26, "h*0.80+40", 1.8, d, bf.SANS, "0xB7C0C7"),
        f"fade=t=out:st={d - 1.2}:d=1.2",
    ])
    bf.gemini_seg(G / "g8.mp4", 7.5, d, credits, seg("credits"), False)

    # timeline
    start, t = {}, 0.0
    durs = [bf.duration(p) for _, p in segs]
    for (name, _), dd in zip(segs, durs):
        start[name] = t
        t += dd - FADE

    # picture + ambience, cross-faded (ALERTGSG_PICTURE reuses an earlier render of this step)
    pic = Path(os.environ.get("ALERTGSG_PICTURE", bf.TMP / "picture.mov"))
    inputs = sum([["-i", str(p)] for _, p in segs], [])
    fv, fa, pv, pa, off = [], [], "[0:v]", "[0:a]", 0.0
    for i in range(1, len(segs)):
        off += durs[i - 1] - FADE
        fv.append(f"{pv}[{i}:v]xfade=transition=fade:duration={FADE}:offset={off:.3f}[v{i}]")
        fa.append(f"{pa}[{i}:a]acrossfade=d={FADE}[a{i}]")
        pv, pa = f"[v{i}]", f"[a{i}]"
    graph = ";".join(fv + fa) + f";{pv}fade=t=in:st=0:d=1.0[vout]"
    if "ALERTGSG_PICTURE" not in os.environ:
        bf.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph, "-map", "[vout]", "-map", pa,
                "-c:v", "libx264", "-crf", "19", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", str(pic)])
    bed = bf.TMP / "bed.wav"
    forest_bed(G, bf.duration(pic), bed)

    # voice placements: (file, from, to, at timeline second)
    place = [(f, 0.0, None, start[s] + o) for f, s, o in ANIM_VOICE.values()]
    place += [(f, a, b, start["demo"] + at) for f, a, b, at in DEMO_VOICE]
    vin, vf, labels = ["-i", str(bed)], [], []
    for i, (f, a, b, at) in enumerate(place):
        vin += ["-i", str(V / f"{f}.wav")]
        trim = f"atrim=start={a}" + (f":end={b}" if b else "")
        gate = ",agate=threshold=0.016:range=0.32:ratio=2:attack=10:release=220" if "hamza" in f else ""
        vf.append(f"[{i + 2}:a]{trim},asetpts=PTS-STARTPTS{gate},afade=t=in:d=0.02,areverse,afade=t=in:d=0.06,areverse,"
                  f"aformat=sample_rates=48000:channel_layouts=stereo,adelay={int(at * 1000)}:all=1[v{i}]")
        labels.append(f"[v{i}]")
        print(f"  {int(at // 60)}:{at % 60:05.2f}  {f}  [{a}-{b or 'end'}]")
    n = len(place)
    total = bf.duration(pic)
    graph = ";".join(vf) + f";{''.join(labels)}amix=inputs={n}:normalize=0:duration=longest,apad=whole_dur={total:.3f},asplit=2[vo][key];" \
        f"[0:a]volume=-4dB[clip];[1:a]aformat=sample_rates=48000:channel_layouts=stereo[bed];" \
        f"[clip][bed]amix=inputs=2:normalize=0:duration=first[amb];[amb][key]sidechaincompress=threshold=0.02:ratio=8:attack=40:release=500:makeup=1[duck];" \
        f"[duck][vo]amix=inputs=2:normalize=0:duration=first,highpass=f=40,alimiter=limit=0.89,loudnorm=I=-15:TP=-1.5:LRA=11[mix]"
    bf.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(pic), *vin, "-filter_complex", graph,
            "-map", "0:v", "-map", "[mix]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(OUT)])
    tt = bf.duration(OUT)
    print(f"wrote {OUT}  {int(tt // 60)}:{int(tt % 60):02d}")
    for name, s0 in start.items():
        print(f"  {int(s0 // 60)}:{int(s0 % 60):02d}  {name}")


if __name__ == "__main__":
    main()
