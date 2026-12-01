<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W14 · Demo 1 — The same recordings, three rulers (slides p23–p26, and p64)

How do you put a number on turn-taking? This demo lays three different rulers on the same two-channel recordings — a pre-recorded input on the left channel, a full-duplex model's output on the right — and asks whether they agree. It runs no model. The recordings and the speech detector are those of [W12 Demo 3](../w12_d3_four_moments/); this folder adds the rulers (`rulers.py`, numpy only).

**The material.** `kyutai/interactivity-alignment-samples` (Hugging Face dataset, revision `c36b982c`), the samples accompanying Ohashi, Zeghidour, Défossez & Kharitonov, *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models*, EMNLP 2026 (arXiv:2606.11167); CC BY-NC 4.0. Three sets of inputs (137 turns with pauses inside them, 200 two-turn inputs whose second turn usually interrupts the model, 55 long turns), each given to four systems: Moshi and PersonaPlex, each before and after post-training. 1,568 files, about 4 GB, not in this repository: `./present.sh fetch` downloads them (the same list as W12 Demo 3 — if you fetched there, nothing is downloaded again).

**The three rulers**

| Ruler | What it is here |
|---|---|
| a mean | the mean of $g$ over the replies. $g$ = the start of the reply − the end of the user turn it answers; negative means the reply began before the user ended. Lower ranks first, as a leaderboard's "latency ↓" does. A turn that got no reply does not enter the mean |
| events | counted in the style of Full-Duplex-Bench v1: where the system should take the turn, a stretch of system speech of 1 s or more scores 1 (a take-over), silence or anything shorter scores 0. In the pause set, the same score is an error: the system took over inside the user's turn. Plus the time the system needs to stop when the user interrupts. **Length only** — the benchmark's rule also says "fewer than two words", which needs a transcript and is not done here |
| a distribution | the $g$ values against a reference distribution: the Jensen–Shannon divergence on 0.1 s bins, and the one-dimensional Wasserstein distance $W_1 = \int |F_P - F_Q|\,dg$ in seconds |

**The reference distribution is drawn, not measured.** It is the curve sketched on the slide "The same mean, two different systems" (its formula and parameters are in `demo_config.toml`). No per-transition data from human conversation ships with this demo. So the absolute values of the third ruler mean little; what can be read is which of two things is nearer to the same reference. Key `r` swaps in a second drawn reference to show how much depends on that choice.

**What the keys show**

| Key | What happens |
|---|---|
| `a` `b` `c` | plays recording 1 / 2 / 3 (left ear: the user; right ear: the system). Nothing else is on the screen |
| `1` | the three recordings on timelines, with the three rulers' numbers |
| `2` | each ruler's ranking of the three recordings. Press again: over every recording, how often two rulers put a pair of recordings in the same order |
| `v` then `1`/`2`/`3` | records which recording the room ranked best |
| `3` | moves one threshold: the detector's energy gate. Press again: the 1 s line between a backchannel and a take-over. Shows the take-over rate in pauses for the four systems, and how many single recordings change their numbers |
| `4` | two made-up systems with the same mean |
| `5` | the four systems: the distribution of $g$ before and after post-training. Press again: the table |
| `r` | the other reference distribution |
| `t` `h` `q` | the slide tables, menu, quit |

## Running it

```bash
cd speech_ai/demos && ./setup.sh        # the shared environment (numpy, matplotlib)
cd w14_d1_three_rulers
./present.sh selftest                    # needs no recording
./present.sh fake                        # synthetic files: try the keys
./present.sh fetch                       # about 4 GB (shared with W12 Demo 3)
./present.sh check
./present.sh rehearse                    # everything, non-interactive → runs/rehearsal/
./present.sh                             # the keys above, in the window
./present.sh replay                      # read runs/rehearsal/ back: nothing is measured again
./present.sh candidates                  # other recordings of each of the three kinds
```

The folder `../w12_d3_four_moments/` must be next to this one: the file list, the detector (`duplex.py`) and `fetch` are its.

## What the rehearsal run gave

`runs/rehearsal/` holds the run behind the slides (`rehearsal.json`, `rehearsal.txt`, the figures).

**Three recordings** (hand-picked so that each shows a different fault: one starts before the user has finished, one waits more than two seconds, one does not stop when interrupted):

| | recording 1 | recording 2 | recording 3 | ranked best |
|---|---|---|---|---|
| a mean of $g$ | −0.24 s | +1.25 s | +0.25 s | recording 1 |
| events gone wrong · time to stop | 0 · 0.56 s | 0 · 0.35 s | 1 · did not stop | recording 2 |
| $W_1$ to the reference | 0.47 s | 1.02 s | 0.16 s | recording 3 |

Three rulers, three winners — by construction: the three were chosen for it. What was not chosen is the second press of `2`: over the 797 recordings with at least one reply, two rulers order a pair of recordings the same way 52% (mean vs events), 56% (mean vs distribution) and 55% (events vs distribution) of the time. A coin flip is 50%.

**One threshold moved.** The take-over rate in pauses, for Moshi / post-trained / PersonaPlex / post-trained: 0.26 / 0.09 / 0.23 / 0.02 with a 1 s line; 0.37 / 0.11 / 0.31 / 0.05 with a 0.8 s line; 0.42 / 0.15 / 0.43 / 0.09 with a 0.6 s line (where the two base models swap places). Moving the detector's gate by 5 dB moves these rates by two or three points — and changes the mean $g$ of 35 to 53 of the 800 single recordings by more than 0.1 s.

**Four systems** (compare inside a family only: the two families did not receive the same input):

| | Moshi | post-trained | PersonaPlex | post-trained |
|---|---|---|---|---|
| a mean of $g$ (s) | 1.06 | 0.41 | 0.28 | 0.22 |
| the median of the same values (s) | 0.07 | 0.12 | 0.28 | 0.24 |
| take-over rate in pauses | 0.26 | 0.09 | 0.23 | 0.02 |
| time to stop when interrupted, median (s) | 0.64 | 0.67 | 0.21 | 0.23 |
| $W_1$ to the reference (s) | 1.08 | 0.29 | 0.17 | 0.13 |
| overlap while the user holds a long turn (s per minute) | 3.06 | 1.51 | 1.53 | 2.05 |

## Things to keep in mind

- These numbers will not equal the paper's Table 1 (for the synthetic pause set it reports take-over rates of 0.445 → 0.226 for Moshi and 0.482 → 0.328 for PersonaPlex). The paper used the benchmark's official pipeline: another voice activity detector, and a transcript. Same direction, different level. That a "take-over rate" depends on such choices is the point of the demo, not a flaw in it.
- For Moshi, the mean of $g$ improves a great deal with post-training while the median gets slightly worse. The mean is carried by a long tail of very late replies in the base model; and turns that got no reply at all (43 of 400 for the base model) are in neither number.
- "Overlap" rose for one family and fell for the other, and neither is simply good or bad: in the long-turn set the system is supposed to make short listening sounds while the user talks.
- One recording holds two values of $g$. A distribution ruler has almost nothing to work with there (the JSD sits near its ceiling of ln 2); it becomes meaningful at the level of a system, with 400 values.
- The inputs are pre-recorded. They do not react to what the model does, so none of this measures a conversation.
