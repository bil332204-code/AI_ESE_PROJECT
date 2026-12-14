# Gemini (Veo) prompts for the ALERT-GSG video

Use these in Gemini's video generator (Veo). Each prompt makes one short live-action-style clip
(about 8 seconds, 16:9) that slots into the edited video. Paste **Step 1** first, then each clip prompt.

> **Important (honesty and YouTube rules):** these clips are AI-generated. Do not present them as
> real footage of Pakistan or as evidence of logging. In the video, show a small label such as
> "AI-generated illustration" on these clips, and when uploading, answer **Yes** to YouTube's
> "Altered or synthetic content" question. Mention it on the last slide / in the README credits.

---

## Step 1 · Context prompt (paste first)

```
I am making a 7-minute university AI project video called "ALERT-GSG: Patrolling without patrol data".
The project plans forest patrols in Pakistan's Hazara region (Galiyat, Ayubia, Siran, Kaghan) using free
satellite deforestation alerts, a hidden Markov model, game theory (Stackelberg), constraint satisfaction
and a genetic algorithm. The rest of the video is clean 3D explainer animation in the style of math
explainer channels: dark charcoal background (#111418), deep forest greens, soft cyan (#58C4DD) for our
method, warm gold (#FFD34D) for satellite alerts, pink (#FF4F8B) for risk.

I need short cinematic live-action-style clips (about 8 seconds each, 16:9, 1080p) to cut between the
animations. Style for every clip: photorealistic, natural colours slightly desaturated and cool,
calm and documentary-like (BBC Earth feel), slow smooth camera movement, no text, no logos, no
watermarks, no people's faces in close-up, no music (ambient nature sound only).
Please generate the clips I describe one by one.
```

---

## Step 2 · Clip prompts

### A · Opening shot (goes first, before the 3D Earth) · 8 s
```
Cinematic aerial drone shot slowly gliding forward over a dense Himalayan pine and deodar cedar forest
on steep mountain ridges at early morning. Low mist hangs in the valleys, soft golden sunlight touches
the tree tops, layers of blue mountains fade into the distance. Smooth, slow forward dolly with a gentle
upward tilt revealing the ridgeline. Photorealistic, documentary style, cool natural tones, 16:9.
Ambient sound: wind through pine needles, distant birds.
```

### B · The problem: illegal logging (start of the problem section) · 8 s
```
Moody documentary shot in a pine forest on a mountain slope: a fresh tree stump with sawdust in the
foreground, felled pine logs lying across the slope behind it, slow sideways camera slide (parallax)
through the trees. Overcast light, slightly dark and serious mood, shallow depth of field. No people
visible. Photorealistic, 16:9. Ambient sound: quiet forest, a distant chainsaw that stops.
```

### C · Rangers on patrol (before the 3D planner) · 8 s
```
Two forest rangers in olive-green uniforms and caps walking away from the camera along a narrow dirt
trail through a misty pine forest on a mountainside, seen from behind and from a distance (no faces).
Slow steady tracking shot following them. Soft diffused morning light, mist between the trees.
Photorealistic documentary style, 16:9. Ambient sound: footsteps on the trail, birds.
```

### D · Satellite in orbit (inside the intro, next to the 3D Earth) · 8 s
```
Photorealistic Earth-observation satellite with large solar panels orbiting slowly above Earth, the
planet's curved horizon below with clouds and the green-brown mountains of northern South Asia visible.
Slow camera orbit around the satellite, the Sun glinting off the solar panels, deep black space with a
thin blue atmosphere line. Cinematic, realistic, 16:9. Ambient sound: soft low hum.
```

### E · Deforested hillside (before the real-data results) · 8 s
```
Slow aerial drone pull-back revealing a patch of cleared forest on a steep mountain hillside: bare brown
ground and tree stumps surrounded by intact dark green pine forest. Overcast light, sober documentary
tone. Smooth upward and backward camera movement. Photorealistic, no people, no text, 16:9.
Ambient sound: wind.
```

### F · Closing shot (behind the conclusion / credits) · 8 s
```
Wide cinematic time-lapse of sunrise over forested Himalayan mountains: golden light spreading across
green pine-covered ridges, low clouds moving through the valleys. Very slow camera push-in.
Hopeful, calm mood, photorealistic, 16:9. Ambient sound: gentle wind, birds waking up.
```

### Optional extra: satellite view of a forest with glowing alerts · 8 s
```
Top-down satellite view slowly zooming into a mountain forest; small glowing yellow dots appear one by one
over a few patches of cut forest, like detection markers on a map. Clean, realistic satellite imagery
look, subtle and elegant, dark edges, 16:9. No text.
```

---

## Step 3 · Where each clip goes in the edit

| Order | Clip | Length |
|---|---|---|
| 1 | **A** opening drone shot | 0:08 |
| 2 | `01_S1Intro_3D` (Earth, satellite, 3D forest, title); put **D** right after the Earth part if you like | 0:31 |
| 3 | **B** logging | 0:06 |
| 4 | `02_S2Problem` | 0:28 |
| 5 | `03_S3HMM` | 0:55 |
| 6 | `04_S4Pipeline` | 0:27 |
| 7 | **C** rangers | 0:06 |
| 8 | `05_S5Planner_3D` | 0:29 |
| 9 | your **live demo** recording | ≈2:00 |
| 10 | `07_S6Protocol` | 0:26 |
| 11 | `08_S9InAction` (12 real weeks) | 0:35 |
| 12 | **E** deforested hillside | 0:06 |
| 13 | `09_S7Results` | 0:48 |
| 14 | `10_S8Conclusion` + **F** behind the credits | 0:25 |

Total ≈ 7:30, so keep the demo to about 2 minutes to stay under 8:00.
Trim the AI clips to 5–6 seconds each and add 0.5 s cross-fades between all clips.

## Step 4 · Optional prompts for Gemini (text) to polish the voice-over

```
Here is the narration script for my project video (paste VIDEO_GUIDE.md narration). Make each part
sound natural when spoken by a university student, keep every number exactly the same, keep each part
the same length (it must fit the clip duration), and do not add claims that are not in the text.
```
