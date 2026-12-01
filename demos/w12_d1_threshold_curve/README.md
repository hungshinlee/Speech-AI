<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W12 · Demo 1 — One threshold, one curve (slides p22–p24)

The simplest way for a machine to decide that you have finished speaking is to wait for silence: if nothing has been heard for some fixed time, start answering. This demo applies that rule, at twenty different thresholds, to a small set of recorded sentences that have pauses in the middle, and counts two things for each threshold: how long the system waits after the speaker has really finished, and how many mid-sentence pauses it speaks into.

No model is trained and nothing is tuned. The only neural network is the voice activity detector.

**Status (1 December 2026).** `runs/rehearsal/` holds a first rehearsal on the lecturer's 17 recordings, made before the hand marks were corrected: the boundaries in it are still the energy-gate proposals, and the program says so on every screen that uses them. What is computed from the detector's own segmentation — the sweep of key `2` and the first three rows of the table on slide p24 — is usable. Key `3` (the sweep on hand-marked boundaries) and the last row of that table compare the detector with the proposals, not with a person, and are marked "not available".

**The material**

| | |
|---|---|
| recordings | 16 sentences read by the lecturer — 12 Mandarin, 4 English — each with one or two pauses of deliberately different lengths, plus the sentence from W1 Demo 2. The list is `sentences.toml`; `｜` marks a pause |
| hand marks | for each recording, the start and end of every stretch of speech, marked by ear in a small labelling window (`./present.sh label`). The last mark is the true end of the turn. The window opens on an energy-gate proposal; a sentence saved without changing it is flagged everywhere as *not* hand-marked |
| detector | Silero VAD (the one from W10), used only for its per-frame speech probability; a frame counts as speech when the probability is at least 0.5. One frame is 512 samples, 32 ms |

The lecturer's recordings are not in this repository. `./present.sh record` and `./present.sh label` let you make your own set; `./present.sh fake` runs the whole thing on synthetic buzzes with a stand-in detector, to try the keys.

**The rule** (`endpoint.py`, function `rule`). With $a_t \in \{0, 1\}$ the per-frame speech decision and $\Delta$ the frame shift: once speech has been heard, speak as soon as $a_t = 0$ for $T_{\text{sil}}$ frames in a row. The thresholds are $T_{\text{sil}}\Delta = 100, 200, \dots, 2000$ ms; on a 32 ms frame, $T_{\text{sil}} = \lceil \text{threshold} / \Delta \rceil$. The rule is run causally, frame by frame.

**What the keys show**

| Key | What happens |
|---|---|
| `1` | one sentence: plays it and draws the waveform, the hand-marked speech, and the detector's probability. Press again: where the rule speaks at 300, 700 and 1500 ms |
| `]` `[` `w` `p` | next / previous sentence, the W1 sentence, play again |
| `2` | all sentences: for each of the twenty thresholds, the share of mid-turn pauses the rule speaks into. Press again: a second line, computed differently — see below |
| `3` | the same sweep, with the hand-marked boundaries in place of the detector |
| `x` | switches the horizontal axis between the threshold setting and the time actually waited after the hand-marked end |
| `4` | the share of turns cut into at least once, grouped by how many pauses the turn has, next to $1 - (1 - S)^{n}$ |
| `l` | the pause statistics split by language |
| `t` `h` `q` | the table for the slide, menu, quit |

**What is measured**

| Quantity | Definition |
|---|---|
| mid-turn pause | a gap of at least 100 ms between two stretches of speech inside one sentence. The detector's segmentation and the hand-marked one each give their own set of pauses |
| $P_{\text{cut}}(T)$ | the share of mid-turn pauses in which the rule, run frame by frame, speaks |
| pause-length statistics $S(T)$ | the share of the same pauses that are at least $T$ long — obtained by sorting their lengths, without running the rule |
| extra wait | the time from the hand-marked end of the turn to the moment the rule speaks after it. With the detector this includes however long the detector takes to report that speech has stopped |
| cut sentences | sentences in which the rule speaks at least once before the end |

`./present.sh selftest` checks the rule, the segmentation and the two ways of counting on small hand-made cases and on synthetic sentences; it needs no model, microphone or recording.

## Running it

```bash
cd speech_ai/demos && ./setup.sh && ./w03_d3_blank_heatmap/setup.sh   # the shared environment and torch
./w10_d1_echo_nlms/setup.sh                                           # adds silero-vad
cd w12_d1_threshold_curve
./present.sh selftest
./present.sh fake           # synthetic sentences, stand-in detector: try the keys
./present.sh list           # the sentences; edit sentences.toml to use your own
./present.sh record         # 12 s per sentence; stay silent after you finish
./present.sh label          # mark the speech boundaries by hand
./present.sh check
./present.sh rehearse       # everything, non-interactive → runs/rehearsal/
./present.sh                # the keys above, in the window
./present.sh replay         # read runs/rehearsal/ back: no computation
```

## Things to keep in mind

- Sixteen sentences read by one person on purpose are not a sample of conversation, and the script asks for pauses of particular lengths. The curve you get describes those recordings; it is not an estimate of how anyone pauses.
- A pause exactly as long as the threshold counts as spoken into. On whole frames this has to be decided one way or the other.
- The numbers for one language rest on a handful of pauses; with eight pauses, one pause is twelve and a half percentage points.
- Hand marks are a person's judgement, most of all at the trailing end of a word.
