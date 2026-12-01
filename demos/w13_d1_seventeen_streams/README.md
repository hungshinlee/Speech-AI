<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W13 · Demo 1 — A conversation laid out in seventeen streams (slides p29–p31)

The slides draw Moshi's frames as tidy boxes. This demo takes a real two-channel recording and lays it out the way Moshi's **training target** is laid out: seventeen parallel streams, one column every 80 ms. **Moshi itself does not run** — nothing is generated. The demo follows the rules in the Moshi paper (Défossez et al., 2024, arXiv:2410.00037, §3.4.3–3.4.4) to rebuild what the model would have been asked to predict for this recording.

**What runs**

| step | what | with |
|---|---|---|
| 1 | a stereo recording: channel 0 is the user, channel 1 is the model | three short samples from `kyutai/interactivity-alignment-samples` (see `audio/SOURCE.md`; **not in this repository**, see below) |
| 2 | each channel becomes 8 levels of tokens at 12.5 frames a second | Mimi's encoder (`transformers`' `MimiModel`, the W6 demo's weights) |
| 3 | the system's channel is transcribed with a start time for every word | Whisper small with token timestamps (the W4 demo's class) |
| 4 | each word is cut into text tokens | Moshi's own SentencePiece tokenizer (one small file; no model weights) |
| 5 | the text stream is built by the paper's Eq. 5: all `PAD`; a word's tokens start in the frame where the word starts; `EPAD` goes in the frame before, unless a token is already there | `streams.py` |
| 6 | acoustic levels 2–8 are shifted one frame later (Eq. 4) and everything is stacked in the order of Eq. 6 | `streams.py` |

The result is a grid of 17 × T cells: text · system semantic · system acoustic 2–8 · user semantic · user acoustic 2–8.

**What is counted**

| | definition |
|---|---|
| speaking / silent | an energy-based detector marks speech in each channel (the same rule as the course's `analyze_duplex_audio.py`); a frame counts as speaking when at least half of its 80 ms is covered. This is an estimate, not a trained detector |
| $p_{\text{sil}}$ | frames in which the system's channel is silent ÷ all frames |
| padding in the text stream | (`PAD` + `EPAD` cells) ÷ all frames; printed a second time counting only the frames in which the system speaks |
| distinct tokens | how many different semantic (level-1) token ids occur among the system's silent frames, next to the same count for its speaking frames |
| the bill | positions if every stream of every frame is laid on one line (17 × T) against one position per frame (T) |

**Three things this is not**

- It is not Moshi's output. The system's channel is audio that Moshi produced, passed through Mimi's *encoder* again; the tokens Moshi actually sampled are not in the recording.
- The word times are a recogniser's estimate. A word's start can land in silence — typically the first word after a long pause — so the demo moves a word to the start of the speech segment it overlaps, and leaves out a word with no speech under it at all. Key `w` shows every word with both times. Set `snap_to_speech = false` in `demo_config.toml` to see the raw placement.
- The paper's "about 65% padding" describes English conversational speech as a whole, in their data. A single ten-second recording, counted over all frames including those in which the system says nothing, is a different quantity.

**Keys** (pressed in the plot window)

| Key | What happens |
|---|---|
| `1` | the grid appears one group at a time; the two bars on top show who is speaking |
| `2` | the three counts |
| `3` | the system's silent frames, enlarged, with the semantic token id written in each |
| `4` | the bill for this recording |
| `p` | play the recording (user on the left, model on the right) |
| `w` | the words: recogniser's time, time used, frame, text tokens |
| `d` | acoustic delay 0 ↔ 1 frame |
| `z` | five seconds of digital zeros through the same encoder, next to the user's channel, which is also digital zero once the user stops (printed in the terminal) |
| `c` | next recording |
| `t` | the table on slide p31 |
| `h` · `q` | menu · quit |

**What the rehearsal gave** (M5 Max, 1 December 2026; every number is the same as in an earlier run on a Linux CPU, and Mimi gives the same tokens on the CPU and on `mps`; the full log is `runs/rehearsal/rehearsal.txt`)

| | `candor_2` (the default) | `candor_3` | `candor_1` |
|---|---|---|---|
| length, frames | 10.80 s, 135 | 14.35 s, 180 | 10.90 s, 137 |
| the system speaks | 5.28–10.33 s | 12.89–14.33 s | never |
| $p_{\text{sil}}$ | 53.3% (72 of 135) | 90.0% | 100% |
| padding in the text stream: all frames · frames in which the system speaks | 85.9% · 69.8% | 98.3% · 83.3% | 100% · — |
| distinct semantic tokens: silent frames · speaking frames | 14 in 72 · 56 in 63 | 12 in 162 · 11 in 18 | 9 in 137 · — |
| positions: flattened · summed | 2,295 · 135 | 3,060 · 180 | 2,329 · 137 |

Three readings.

- **The silent frames do not hold one token, but they are not all different either.** In `candor_2` the three most common ids (1316, 581, 395) cover 46 of the 72 silent frames, in runs of several frames; the 63 speaking frames hold 56 different ids.
- **The same input does not always give the same token.** Five seconds of digital zeros, encoded on their own, settle on one id (1316) after the first second. The user's channel in these samples is also digital zero after the user stops; those frames (196 across the three recordings) are encoded mostly as 948, 752 and 1926, and never as 1316. The encoder does not code each 80 ms frame on its own — what came before changes the token. So "is the system silent?" cannot be read off one token id.
- **A recogniser hears words in silence.** In `candor_1` the system never speaks, yet Whisper returns one word, "you" — the prior with no evidence that the course met in W7. The placement rule leaves it out of the text stream.

The first three frames of every recording (1049, 127, 1880) come from the encoder starting up; they appear for digital zeros too, and they are counted among the silent frames.

**Run it**

```bash
cd demos
./setup.sh                          # once: the shared environment
cd w13_d1_seventeen_streams
./present.sh selftest               # no models needed
./present.sh fetch                  # once, needs the network: the tokenizer file; Mimi and Whisper small if not cached
./present.sh check
./present.sh                        # or: ./present.sh replay  (reads runs/rehearsal/, loads no model)
```

Requirements: the shared `.venv` (torch, transformers, sentencepiece — versions in `../versions.lock` and `../requirements.lock.txt`). Mimi runs on the CPU so that every machine gets the same tokens; ten seconds of audio take about a second.

**Files**

| | |
|---|---|
| `streams.py` | the rules, in numpy only: the energy detector, word placement, Eq. 5, the delay, the counts |
| `demo.py` | models, the window, the subcommands |
| `demo_config.toml` | which recordings, the delay, the placement rule |
| `audio/` | `SOURCE.md` only: where the three recordings came from, and why they are not here |
| `runs/rehearsal/` | the instructor's rehearsal: figures, the transcript of the terminal, `rehearsal.json` with every count and every token of the system's channel |

**The recordings are not published.** The user's channel of all three is a person from the CANDOR corpus, and CANDOR's terms do not allow that audio to be redistributed (the dataset now ships these sets with the model's channel only). For the same reason the user's tokens are taken out of the published `rehearsal.json` — eight levels of Mimi tokens decode back to speech. So `./present.sh replay` stops at the keys that draw the user's rows (`1`, `3`, `z`); the counts (`2`, `4`, `t`) and the figures in `runs/rehearsal/` are complete. To run it yourself, give `[clips]` in `demo_config.toml` any stereo 24 kHz WAV with the user on channel 0 and the system on channel 1 — for example a `synthetic_pause_handling` file fetched by [W12 Demo 3](../w12_d3_four_moments/).

**Audio.** Ohashi, Zeghidour, Défossez & Kharitonov, *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models*, EMNLP 2026 (arXiv:2606.11167); samples from `kyutai/interactivity-alignment-samples`, CC BY-NC 4.0.
