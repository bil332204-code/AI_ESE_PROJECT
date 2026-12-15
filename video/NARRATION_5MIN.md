# ALERT-GSG: narration for the 5-minute cut

Built with `python video/build_final.py GEMINI_DIR ANIM_DIR OUT.mp4 --demo DEMO.mp4 --short`.
Each line fits its time window when read at a normal speaking pace (about 2.5 words per second).
Record one audio file per row and place it at the time shown.

| Time | On screen | Speaker | Say |
|---|---|---|---|
| 0:00 – 0:27 | Drone over forest, satellite, title | Bilal | Assalam-o-Alaikum. Satellites now watch every forest on Earth, including Hazara and Galiyat in Pakistan. I'm Bilal Ahmed, with Hamza Irfan and Riyan Khalid, and this is ALERT-GSG: patrolling without patrol data. Our question: with only a few rangers, where should they go next week? |
| 0:31 – 0:47 | Chapter 1 · The problem | Hamza | Patrol AI normally learns from years of ranger records, which Pakistan doesn't have. Free satellite alerts exist, but they are noisy, late, and only show the past. |
| 0:50 – 1:23 | Chapter 2 · Hidden Markov model | Riyan | So for every one-kilometre cell, a hidden Markov model tracks a hidden state: dormant, displaced or active. One weak alert barely changes its belief; a cluster of strong alerts does. Cells are linked to their neighbours, because logging moves next door, and a late, empty week counts as weak evidence, not as proof of nothing. |
| 1:23 – 1:40 | Pipeline | Hamza | Fuzzy logic weighs each alert, the HMM turns alerts into risk, a Stackelberg linear program picks the patrol cells, and a constraint solver and genetic algorithm build the routes. |
| 1:44 – 2:03 | Chapter 3 · Planning (3D landscape) | Bilal | Risk becomes a landscape, and we patrol the highest hills. Every route fits an eight-hour ranger shift: all 416 weekly plans were feasible. |
| 2:05 – 2:30 | Demo: tests, code, server | Bilal | Here is the system running live. All 36 tests pass. This is our own code for the hidden Markov model and the Stackelberg program, and one command starts the web server. |
| 2:30 – 3:10 | Demo: simulated forest, cell, routes, what-if | Bilal | Each week the model sees only alerts already published. Our patrol is compared with the best simple baseline. Clicking a cell explains why it was chosen and how sure the model is. These are the ranger routes, and here offenders move two to three kilometres to test both planners. |
| 3:10 – 3:34 | Demo: success case, Hazara | Hamza | Now real data: forest loss in Hazara measured by Landsat satellites. Each year is planned only from earlier years. Over 2009 to 2024 our plan covers the most real loss, 29 percent against 28, though that lead is within noise. |
| 3:34 – 4:01 | Demo: failure case, Diamer | Riyan | Here our method fails. In Diamer, loss is rare and keeps returning to the same few cells, so the simple hotspot rule covers twice as much. Our three-year memory forgets those old hotspots. The system is also online at alert-gsg dot onrender dot com. |
| 4:05 – 4:34 | Chapter 5 · Results | Riyan | In ten unseen simulated forests, ALERT-GSG covered 40 percent of next week's alerts with six cells, beating every baseline in all ten. On real Hazara data it was again best, but only narrowly, and in Diamer it lost. Randomised patrols did not help either. |
| 4:38 – 4:53 | Chapter 6 · What we learned | Bilal | Free satellite alerts can stand in for missing patrol records. Our limits: real data is yearly, and covering alerts is only a proxy for stopping logging. Thank you. |
| 4:53 – 5:01 | Credits | none | (no narration) |

Every member speaks: Bilal (intro, planning, first half of the demo, conclusion), Hamza (problem,
pipeline, success case), Riyan (HMM, failure case, results).
