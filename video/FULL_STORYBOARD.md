# ALERT-GSG: full shot list (about 7 minutes 20 seconds)

Every shot of the final video, in order. Three kinds of shots:

* **GEMINI**: a real-looking clip you generate in Gemini (Veo) with the prompt given below. Generate 8 s,
  keep the best **5 seconds**.
* **ANIM**: one of our animation clips (from `ALERT-GSG_video_clips_3D.zip`). These contain all the
  technical content and every number, so they must not be replaced by AI video (AI video cannot draw
  correct charts or text).
* **DEMO**: your own screen recording of the running system (required by the instructions).

Narration: each person records the lines marked for them (**B** = Bilal, **H** = Hamza, **R** = Riyan).
A line continues across the shots in the same block; the voice runs over the Gemini shots too.

---

## Shot list

| # | Time | Len | Type | On screen | Voice-over |
|---|---|---|---|---|---|
| 1 | 0:00 | 5 s | **GEMINI G1** | Drone over misty Himalayan pine forest (your Clip A ✓) | **B:** "Assalam-o-Alaikum. Satellites now scan every forest on Earth, every week, |
| 2 | 0:05 | 5 s | **GEMINI G2** | Satellite orbiting above northern South Asia | including the Galiyat and Hazara forests of Pakistan. When trees are cut, an alert appears. |
| 3 | 0:10 | 31 s | ANIM `01_Intro_3D` | 3D Earth → 3D forest with alerts → title + team | I'm Bilal Ahmed, and with Hamza Irfan and Riyan Khalid, this is ALERT-GSG: patrolling without patrol data. Our question: with only a few rangers, where should they go next week?" |
| 4 | 0:41 | 5 s | **GEMINI G3** | Fresh stumps and felled logs on a slope | **H:** "I'm Hamza. Illegal logging is a real problem in these forests. |
| 5 | 0:46 | 25 s | ANIM `02_Problem_3D` | Archive shelves collapse; satellite scan beam | The standard AI tool for this, the Green Security Game, learns from years of ranger patrol records, and most forest departments in Pakistan don't have them. What they do have is free satellite alerts. But alerts are noisy, they arrive late, and they only show the past. So our idea: treat alerts as noisy, delayed glimpses of what offenders are really doing." |
| 6 | 1:11 | 50 s | ANIM `03_HiddenMarkovModel_3D` | State spheres, falling alerts, displacement, delay tanks | **R:** "I'm Riyan. For every one-kilometre cell we use a hidden Markov model with three hidden states: dormant, displaced and active. We never see the state, only the alerts. Each week the model updates its belief. A single low-confidence alert barely changes it, because isolated alerts are often noise. A cluster of high-confidence alerts does. The model is also coupled to neighbouring cells: when rangers disturb a site, logging often moves next door, so risk rises next to busy areas. And because alerts are published late, an empty recent week counts as weak evidence, not proof that nothing happened." |
| 7 | 2:01 | 27 s | ANIM `04_Pipeline` | 7-step pipeline with flowing data | **H:** "Here is the whole pipeline. A fuzzy system weighs how reliable each alert is, the hidden Markov model turns alerts into risk, and a Stackelberg linear program allocates patrols. A constraint solver checks that rangers can actually walk the plan, a genetic algorithm orders the visits, and every cell gets a plain-language explanation." |
| 8 | 2:28 | 5 s | **GEMINI G4** | Two rangers walking a misty forest trail (from behind) | **B:** "Now, where do the rangers actually go? |
| 9 | 2:33 | 29 s | ANIM `05_Planner_3D` | Risk landscape, patrol pillars, walking rangers | Here the model's risk for next week becomes a landscape: the higher the hill, the more likely logging is. We patrol the six highest cells. We also tested randomised Stackelberg patrols, which game theory recommends, but they did not prevent more logging, so our default is risk-ranked. Then the constraint solver assigns cells to ranger teams within eight-hour shifts, and the genetic algorithm orders each route." |
| 10 | 3:02 | ≈1:50 | **DEMO** | Terminal (tests, server) → dashboard → Hazara (success) → Diamer (failure) | B, H, R: see "Live demo" in `VIDEO_GUIDE.md` |
| 11 | 4:52 | 26 s | ANIM `07_FairTest_3D` | 30 worlds, conveyor of weeks | **R:** "How did we test fairly? Settings were chosen on ten simulated worlds, checked on ten more, and the final numbers come from ten worlds we had never touched. Every method sees only alerts published before each decision, and is scored on the week after." |
| 12 | 5:18 | 35 s | ANIM `08_ModelInAction` | 12 real weeks of model output | **H:** "This is the real output of our model over twelve weeks of the realistic simulated world. Yellow dots are alerts, pink is the predicted risk, and blue squares are that week's patrols. The red rings, which the model never sees, show where logging really happened. Watch the patrols follow the activity as it moves, while lone false alarms are ignored." |
| 13 | 5:53 | 5 s | **GEMINI G5** | Drone pull-back over a cleared patch of hillside | **R:** "And on real satellite data from Pakistan… |
| 14 | 5:58 | 45 s | ANIM `09_Results_3D` | 3D bars: simulation, Hazara, Diamer, findings | In the realistic simulated world, ALERT-GSG covers forty percent of next week's alerts with only six cells, more than every baseline, in all ten test worlds, and its risk estimates are far better calibrated. On real forest loss in Hazara from 2009 to 2024, it is again the best, though only one and a half points ahead of the recent-loss rule, which is within noise. In Diamer it fails: loss there is tiny and keeps returning to the same few cells, so a simple hotspot rule wins. Two more honest findings: when offenders react to patrols we tie the best simple rule, and randomised patrols did not help." |
| 15 | 6:43 | 5 s | **GEMINI G6** | Sunrise over forested mountains | **B:** "So, |
| 16 | 6:48 | 23 s | ANIM `10_Conclusion_3D` | Camera rises over the forest; takeaways; GitHub link | free satellite data can stand in for missing patrol records, and a hidden-state model beats simple alert counts. Our limits: the real data is yearly, and covering alerts is only a proxy for stopping logging. Everything is open source on GitHub. Thank you." |
| 17 | 7:11 | 5 s | **GEMINI G7** | Young pine saplings on a hillside, morning light | *(no voice; end card)* "AI-generated clips: Google Gemini (Veo). Data: Hansen/UMD GFC (CC BY 4.0), Global Forest Watch." |
| | **7:16** | | | **End** | under the 8-minute limit; keep the demo ≤ 2:00 |

Cross-fade every cut by 0.5 s. Put a small "AI-generated illustration" label (bottom-left, white, 60 % opacity)
on each GEMINI shot.

---

## Gemini prompts

**Paste this first (once):**
```
I am making a short university project video about protecting the pine forests of northern Pakistan
(Galiyat, Ayubia, Hazara) from illegal logging using satellite data and AI. I will ask you for several
short cinematic clips, one at a time. For EVERY clip: photorealistic, 16:9, 1080p, about 8 seconds,
documentary style like BBC Earth, natural colours slightly cool and desaturated, slow smooth camera
movement, no text, no captions, no logos, no watermarks, no dialogue and no voice-over (ambient sound
only), no close-up faces. Himalayan landscape: steep ridges, pine and deodar cedar trees, mist in valleys.
```

**G1 · Opening (already done ✓)**: your Clip A drone shot.

**G2 · Satellite over Pakistan**
```
A realistic Earth-observation satellite with large dark-blue solar panels orbiting slowly above Earth.
Below it: the curved horizon of the planet with the brown-green Himalayan and Hindu Kush mountains of
northern Pakistan and white snowy peaks, thin blue atmosphere glow, black space. Slow camera orbit around
the satellite, sunlight glinting on the panels. Ambient sound: soft low hum.
```

**G3 · Illegal logging**
```
A steep pine-forest slope after illegal logging: fresh light-coloured tree stumps with sawdust in the
foreground, several felled pine logs lying down the slope, standing pine trees behind. Overcast light,
serious mood. Slow sideways camera slide with parallax between the trees, shallow depth of field.
No people. Ambient sound: quiet forest, a distant chainsaw that stops.
```

**G4 · Rangers on patrol**
```
Two forest rangers in olive-green uniforms and caps walking away from the camera along a narrow dirt
trail through a misty pine forest on a mountainside. Seen from behind at a distance, faces not visible.
Slow steady tracking shot following them. Soft diffused morning light, mist drifting between the trees.
Ambient sound: footsteps on the trail, birds.
```

**G5 · Cleared hillside**
```
Aerial drone shot slowly pulling back and rising to reveal a patch of cleared forest on a steep mountain
hillside: bare brown ground and scattered tree stumps surrounded by intact dark-green pine forest.
Overcast, sober documentary tone. No people. Ambient sound: wind.
```

**G6 · Sunrise**
```
Wide cinematic shot of sunrise over forested Himalayan mountains: golden light slowly spreading across
pine-covered ridges, low clouds moving through the valleys, very slow push-in. Calm, hopeful mood.
Ambient sound: gentle wind, birds waking up.
```

**G7 · Hope (ending)**
```
Close-to-ground shot of young pine saplings growing on a mountain hillside in soft morning light, dew on
the needles, a mature pine forest blurred in the background. Very slow upward camera tilt towards the
forest and sky. Calm, hopeful mood. Ambient sound: birds, light breeze.
```

If a clip has a mistake (melting trees, warped logs, extra limbs, text appearing), ask Gemini:
`Regenerate this clip with the same prompt, keeping everything realistic and stable.`

---

## Putting it together

Option 1 (you edit): Clipchamp → drag the shots in the order of the table, cross-fade 0.5 s, record or
import the voice-over, export 1080p.

Option 2 (Claude assembles): send the 6 Gemini clips (G2–G7, plus G1), your voice recordings (one file per
speaker block) and the demo recording; the final 1080p MP4 is cut together exactly as in this table.

YouTube: title `AI Project: ALERT-GSG | 573512, 553587, 559090`, GitHub link as the first line of the
description, visibility Public, answer **Yes** to "altered or synthetic content", and upload
`ALERT-GSG_transcript.txt` under Subtitles → Auto-sync.
