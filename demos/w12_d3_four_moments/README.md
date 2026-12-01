<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W12 · Demo 3 — Four moments, measured on recordings (slides p76–p78)

When turn-taking is decided inside a full-duplex model, there is no threshold left to inspect. What can still be done is to look at what the model did. This demo runs no model. It takes two-channel recordings released with a 2026 paper — a pre-recorded input on the left channel, a full-duplex model's output on the right — finds where each side is speaking, and measures what the model did at four kinds of moment. Each input was given to two models of one family: a base model, and the same model after reinforcement-learning post-training.

**The material**

| | |
|---|---|
| recordings | `kyutai/interactivity-alignment-samples` (Hugging Face dataset, revision `c36b982c`), the samples accompanying Ohashi, Zeghidour, Défossez & Kharitonov, *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models*, EMNLP 2026 (arXiv:2606.11167). Licensed CC BY-NC 4.0 |
| three sets | `synthetic_pause_handling` (137 inputs: one speaker's turn with pauses inside it), `synthetic_user_interruption` (200 inputs: a first user turn, a silence of seven seconds or more, then a second user turn that usually arrives while the model is answering), `icc_backchannel` (55 inputs: one person talking for about half a minute) |
| two families | PersonaPlex and Moshi, each as the base model and after post-training on Fisher. Four files per input, 1,568 files, about 4 GB |
| not used | the two CANDOR-based sets: the dataset ships them without the input channel |

The recordings are not in this repository. `./present.sh fetch` downloads them (the list, with sizes and checksums, is `manifest.toml`); `./present.sh fake` runs everything on synthetic two-channel files, to try the keys.

The paper states that the input given to Moshi had three seconds of silence prepended, so that the model could finish its opening phrase first; PersonaPlex's input had none. The released files of both families start at the same point of the input. Because the two families did not receive the same thing, numbers are compared inside a family only.

**The detector** (`duplex.py`, function `activity`). Each channel separately: the RMS level of 25 ms windows every 10 ms; a frame is speech when its level is above the higher of "30 dB below the loudest frames" and "10 dB above the noise floor"; stretches shorter than 80 ms are dropped and gaps shorter than 200 ms are bridged. A channel whose loudest frames stay under −50 dBFS has no speech. This is an energy gate, not a voice activity model, and what it gives are estimates. `./present.sh check` compares it with Silero VAD.

**What the keys show**

| Key | What happens |
|---|---|
| `1` | a mid-turn pause: one recording, base model — both channels on a timeline, the user's pauses shaded — and plays it (left ear: input; right ear: model). Press again: the same input, post-trained model |
| `2` | the user finishes: the first turn of an interruption recording, and the transition time of the reply. Twice, as above |
| `3` | an interruption: the second turn of the same recording — was the model speaking, how long until it stopped, when it replied |
| `4` | a long user turn: what the model does while the other side keeps talking |
| `n` | the numbers over every recording of the family, with the paper's Table 1 next to them for reference |
| `d` | distributions: starts by pause length, the reply's transition time, the time to stop, short segments per minute |
| `f` | the other model family |
| `]` `[` `p` | next / previous recording of the same kind, play again |
| `g` | measures the current file again on the spot and prints the thresholds and the segments |
| `h` `q` | menu, quit |

**What is measured** (`duplex.py`; every quantity is arithmetic on two lists of speech segments)

| Quantity | Definition |
|---|---|
| mid-turn pause | a gap of at least 200 ms between two stretches of the user's speech. In the pause-handling set the whole file is one turn, so every such gap is a pause |
| long / short segment | a stretch of the model's speech of 1 s or more is "long", anything shorter is "short". Length only: there is no transcript |
| starts inside a pause | some stretch of the model's speech begins inside a mid-turn pause |
| the reply and its $g$ | the first stretch of the model's speech that begins after the user's turn began and is still going when the user has finished. $g$ = its start − the user's end; negative means it began before the user ended |
| time until the model stops | the stretch of model speech that is going when the user's second turn begins: how much longer it lasts. If it is still going when the user has finished, the model "did not stop" |
| short segments per minute | in the long-turn set, short stretches of model speech that begin while the user's turn is under way, per minute of that turn |

Proportions are printed with 95% Wilson intervals; "a long segment, base versus post-trained" on the same inputs also gets an exact sign test on the discordant pairs.

`./present.sh selftest` checks the detector on synthetic signals, each definition on hand-made segment lists, and the whole pipeline on synthetic files with events planted at known times. It needs no recording.

## Running it

```bash
cd speech_ai/demos && ./setup.sh        # the shared environment (numpy, matplotlib)
cd w12_d3_four_moments
./present.sh selftest
./present.sh fake                        # synthetic files: try the keys
./present.sh fetch                       # about 4 GB; --family personaplex or --family moshi for half
./present.sh check                       # files against the list; the energy gate against Silero VAD (needs silero-vad)
./present.sh rehearse                    # everything, non-interactive → runs/rehearsal/
./present.sh                             # the keys above, in the window
./present.sh replay                      # read runs/rehearsal/ back: nothing is measured again
./present.sh measure my.wav --kind pause # any two-channel WAV of your own (channel 0: user, channel 1: system)
```

## What the rehearsal run gave

`runs/rehearsal/` holds the run behind the slide: the numbers (`rehearsal.json`, `rehearsal.txt`), the segments found in every file (`segments.jsonl`), and the figures. For PersonaPlex, base → post-trained:

| | base | post-trained |
|---|---|---|
| mid-turn pauses (137 inputs): the model starts speaking inside a pause | 69 / 137 | 90 / 137 |
| … and produces a segment of 1 s or more | 31 / 137 | 3 / 137 |
| the user finishes (200 inputs): $g$ of the reply, median / 95th percentile | 0.28 / 0.40 s | 0.26 / 0.38 s |
| an interruption: the model was speaking; time until it stops, median / 95th percentile | 0.21 / 0.44 s (147 cases) | 0.23 / 0.47 s (150 cases) |
| a long user turn (55 inputs): short segments per minute, mean | 1.9 | 7.3 |
| … a segment of 1 s or more | 11 / 55 | 7 / 55 |

Press `f` for Moshi.

## Things to keep in mind

- The paper reports this benchmark with its official pipeline, which uses a transcript: a stretch of model speech counts as a backchannel only if it is shorter than one second *and* has fewer than two words. This demo sees length only, so its "long segment" rate is not the paper's take-over rate, and the levels differ. Key `n` prints both; compare directions, not values.
- "Short" does not mean "backchannel". A short segment can be "mm-hm" or the first half-second of an answer; the detector cannot tell.
- The inputs of the pause and interruption sets are synthetic speech with pauses inserted; the long-turn inputs are recordings of people. None of it is a live conversation: the input does not react to what the model does.
- The recordings contain no moment at which the *user* backchannels while the model is speaking, so "does the model stop for a backchannel" (the fourth quantity on slide p79) cannot be measured from them. Key `4` shows the mirror image: the user holds the floor, and the model is the listener.
- Two families, two input conditions: do not put a PersonaPlex number next to a Moshi number.
