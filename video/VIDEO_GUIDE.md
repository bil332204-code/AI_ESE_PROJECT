# ALERT-GSG video guide (about 7–7.5 minutes)

Animated explainer scenes (Manim, rendered at 1080p, including 3D scenes and a time-lapse of the
model's real output) plus a live screen recording of the working system, narrated by all three
team members. **Keep the live demo to about 2 minutes so the whole video stays under 8 minutes.**

**Speakers:** Bilal Ahmed (B) · Hamza Irfan (H) · Riyan Khalid (R)

## Running order (matches the required sections)

| # | Section (required) | Clip | Length | Speaker |
|---|---|---|---|---|
| 1 | Introduction (≈30 s) | `01_Intro_3D.mp4`: Earth, satellite, dive into 3D forest, title | 0:31 | B |
| 2 | Approach (1–2 min) | `02_Problem_3D.mp4`: archives collapse, satellite scan beam | 0:25 | H |
| 3 | Approach | `03_HiddenMarkovModel_3D.mp4`: state spheres, falling alerts, displacement, delay tanks | 0:50 | R |
| 4 | Approach | `04_Pipeline.mp4`: data flowing through the steps | 0:27 | H |
| 5 | Approach | `05_Planner_3D.mp4`: risk landscape, patrol pillars, walking rangers | 0:29 | B |
| 6 | **Live demo (2–3 min)** | your screen recording | ≈2:00 | B, H, R |
| 7 | Results & conclusion (1–2 min) | `07_FairTest_3D.mp4`: 30 worlds, conveyor of weeks | 0:26 | R |
| 8 | Results & conclusion | `08_ModelInAction.mp4`: 12 real weeks of model output | 0:35 | H |
| 9 | Results & conclusion | `09_Results_3D.mp4`: 3D bars, Hazara, Diamer, findings | 0:45 | R |
| 10 | Results & conclusion | `10_Conclusion_3D.mp4`: camera rises over the forest | 0:23 | B |
| | | **Total** | **≈ 6:50** | everyone speaks |

`ALERT-GSG_video_animations.mp4` is all of the clips already joined with cross-fades, with a 5-second
"Live demo" card in place of clip 6: cut your demo recording in there.
For real-looking footage between the animations, see `GEMINI_PROMPTS.md` (or free stock footage from
Pexels / Pixabay, credited at the end).

## Narration (read at a calm pace; each fits its clip)

**1 · S1Intro_3D (Bilal)**
> Assalam-o-Alaikum. Satellites now scan every forest on Earth, every week, including the Galiyat and Hazara forests of Pakistan. When trees are cut, an alert appears. I'm Bilal Ahmed, and with Hamza Irfan and Riyan Khalid, this is ALERT-GSG: patrolling without patrol data. Our question: with only a few rangers, where should they go next week?

**2 · S2Problem (Hamza)**
> I'm Hamza. The standard AI tool for this, the Green Security Game, learns from years of ranger patrol records, and most forest departments in Pakistan don't have them. What they do have is free satellite alerts. But alerts are noisy, they arrive late, and they only show the past. So our idea: treat alerts as noisy, delayed glimpses of what offenders are really doing.

**3 · S3HiddenStates (Riyan)**
> I'm Riyan. For every one-kilometre cell we use a hidden Markov model with three hidden states: dormant, displaced and active. We never see the state, only the alerts. Each week the model updates its belief. A single low-confidence alert barely changes it, because isolated alerts are often noise. A cluster of high-confidence alerts does. The model is also coupled to neighbouring cells: when rangers disturb a site, logging often moves next door, so risk rises next to busy areas. And because alerts are published late, an empty recent week counts as weak evidence, not proof that nothing happened.

**4 · S4Pipeline (Hamza)**
> Here is the whole pipeline. A fuzzy system weighs how reliable each alert is, the hidden Markov model turns alerts into risk, and a Stackelberg linear program allocates patrols. A constraint solver checks that rangers can actually walk the plan, a genetic algorithm orders the visits, and every cell gets a plain-language explanation.

**5 · S5Planner_3D (Bilal)**
> Here the model's risk for next week becomes a landscape: the higher the hill, the more likely logging is. We patrol the six highest cells. We also tested randomised Stackelberg patrols, which game theory recommends, but they did not prevent more logging, so our default is risk-ranked. Then the constraint solver assigns cells to ranger teams within eight-hour shifts, and the genetic algorithm orders each route. All 416 weekly plans were feasible.

**6 · LIVE DEMO (screen recording, see next section)**

**7 · S6Protocol (Riyan)**
> How did we test fairly? Settings were chosen on ten simulated worlds, checked on ten more, and the final numbers come from ten worlds we had never touched. Every method sees only alerts published before each decision, and is scored on the week after.

**8 · S9InAction (Hamza)**
> This is the real output of our model over twelve weeks of the realistic simulated world. Yellow dots are alerts, pink is the predicted risk, and blue squares are that week's patrols. The red rings, which the model never sees, show where logging really happened. Watch the patrols follow the activity as it moves, while lone false alarms are ignored.

**9 · S7Results (Riyan)**
> In the realistic simulated world, ALERT-GSG covers forty percent of next week's alerts with only six cells, more than every baseline, in all ten test worlds, and its risk estimates are far better calibrated. On real forest loss in Hazara from 2009 to 2024, it is again the best, though only one and a half points ahead of the recent-loss rule, which is within noise. In Diamer it fails: loss there is tiny and keeps returning to the same few cells, so a simple hotspot rule wins. Two more honest findings: when offenders react to patrols we tie the best simple rule, and randomised patrols did not help.

**10 · S8Conclusion (Bilal)**
> So, free satellite data can stand in for missing patrol records, and a hidden-state model beats simple alert counts. Our limits: the real data is yearly, and covering alerts is only a proxy for stopping logging. Everything is open source on GitHub. Thank you.

## Live demo (≈ 2:30) — record your own screen

The instructions require running the system on real input, showing **one successful and one
unsuccessful case**, with **code or terminal visible**.

Before recording: close other apps, set the screen to 1920×1080, zoom the browser to 100%.

**A · Terminal (Bilal, ≈ 30 s)**, Command Prompt visible, in the project folder:
```
python -m pytest -q
python -m uvicorn backend.app:app --port 8000
```
> "Here it is running live. All 36 tests pass, and one command starts the web server."

**B · Simulated world (Bilal, ≈ 45 s)**: open `http://localhost:8000`, scenario *Galiyat (simulated): realistic*, base map *Satellite*.
1. Press **Play** for a few weeks. > "Each week the model sees only alerts published so far. Blue squares are our patrol, dashed orange the recent-alerts baseline. The counter shows how many future alerts each would have caught."
2. Pause, click a blue cell. > "Every decision is explained: the hidden state, the evidence and the uncertainty."
3. Tick **Ranger routes** for a second, then click **What if offenders move?** > "Here offenders move two to three kilometres, and both planners re-plan."

**C · Success case: real Hazara data (Hamza, ≈ 40 s)**: choose *Hazara forests (real forest loss, yearly)*.
> "This is real forest loss from the Hansen and University of Maryland satellite dataset. Each year is planned only from earlier years." Press Play over a few years. > "Over 2009 to 2024, our plan covers the most real loss."
Then open **Results → section 6** and point at the Hazara chart.

**D · Failure case: Diamer (Riyan, ≈ 35 s)**: on the same page, scroll to the Diamer chart ("Failure case").
> "Here our method loses. Diamer has very little loss and it keeps coming back to the same cells, so the simple hotspot rule wins. Our three-year memory is too short for that."
Optionally switch the map to *Diamer* and set *Compare against* to *Hotspot (all past loss)*.

## How to make the video (Windows 11, free tools)

1. **Record the demo:** open **Clipchamp** (built into Windows 11) → *Record & create* → *Screen recording*,
   or use **OBS Studio** (free). Record the full screen with your microphone on while you narrate parts A–D.
2. **Record the narration** for clips 1–5 and 7–9: use the Windows **Sound Recorder** app, one file per clip,
   in a quiet room, phone or headset mic close to the mouth.
3. **Edit in Clipchamp:** new video, 16:9. Drag the clips onto the timeline in the numbered order
   (01 → 05, then your demo, then 07 → 10) and each voice file under its clip.
   Add a short cross-fade (*Transitions → Cross fade*) between clips for a smooth flow.
   If a voice file is a little longer than its clip, slow that clip slightly (*Speed* 0.9×), or trim pauses from the audio.
   No music is needed; if you want some, use only royalty-free tracks (e.g. YouTube Audio Library) at low volume.
4. **Export at 1080p.**
5. **Upload to YouTube:**
   * Title: `AI Project: ALERT-GSG | 573512, 553587, 559090`
   * First line of the description: `https://github.com/bil332204-code/AI_ESE_PROJECT`
   * Visibility: **Public** (comments on or off, your choice).
   * Open the link in an **incognito/private window** while signed out and check that it plays.
6. Put the YouTube link on **slide 1** and in the **README**, then tag the final version
   (`git tag final` and `git push origin final`).

Checklist: 5–8 min ✓ · everyone speaks ✓ · 1080p ✓ · public ✓ · works in incognito ✓ · GitHub link first in description ✓ · no copyrighted music ✓

## Re-rendering the animations (optional)

The rendered `.mp4` files are provided separately. To re-create them you need Manim Community
(`pip install manim`; on Windows also follow https://docs.manim.community/en/stable/installation.html):
```
python video/make_timelapse_data.py          # real model output for the time-lapse
manim -r 1920,1080 --fps 30 -a video/alertgsg_video.py
manim -r 1920,1080 --fps 30 video/alertgsg_video_3d.py S1Intro S5Planner S9InAction
```
All numbers in the animations come from `outputs/results/`; the HMM belief bars in scene 3 are marked on screen as an illustration.
