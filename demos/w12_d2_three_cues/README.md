<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W12 · Demo 2 — The same recordings, three kinds of evidence (slides p49–p51)

Demo 1 showed that a system which only waits for silence is stuck on one curve: a short wait cuts into pauses, a long wait is slow. This demo asks whether cues that arrive *before* the silence is long can move a system off that curve. Three "readers" go through Demo 1's recordings, and each one gives a probability over time that the speaker has finished.

Nothing is trained here. All four models are used as released.

**Status (1 December 2026): not rehearsed yet.** The code has been run end to end on test recordings, but the lecturer's recordings have not been through it, so there is no `runs/rehearsal/` and the table on slide p51 holds predictions, not measurements. `./present.sh replay` has nothing to read until you run `rehearse` on recordings of your own.

**The readers**

| | Reads | Model | Output |
|---|---|---|---|
| (a) | the sound, once per pause | Smart Turn v3.2 (`pipecat-ai/smart-turn-v3`): the encoder of Whisper Tiny with a linear classifier, ONNX. It sees the last 8 seconds of audio | the probability that the turn is complete |
| (b) | the sound, every frame | voice activity projection from the MaAI package (`maai`), with its default weights: a Mimi encoder at 12.5 Hz (one frame is 80 ms). The model expects two channels; the system's channel is given silence | `p_now`, the probability that the system is the one speaking in the next 0–600 ms, and `p_future`, the same for 600–2000 ms |
| (c) | the words | a small chat language model, Qwen2.5-0.5B-Instruct. The words so far are placed in the user slot of its chat template, left open, and the next-token distribution is read | the probability that the next token is sentence-final punctuation or the end-of-message token |

Reader (c) runs twice: once on a transcript typed by hand, which is the best the words could possibly do, and once on what a recogniser produces while the sentence is still being spoken. The recogniser is Whisper small, re-decoding everything heard so far every 400 ms; a partial result counts as available at the time of its audio plus the time that decoding took.

These tools are documented by model cards and repository READMEs, not by peer-reviewed papers. The voice activity projection weights are licensed CC BY-NC-ND 4.0; the other models are BSD, Apache-2.0 or CC BY.

**When the readers are asked.** Demo 1's voice activity detector marks the start of every silence: each mid-turn pause, and the real end. Every reader is read 224 ms into that silence (200 ms rounded up to the detector's 32 ms frames). Pauses shorter than that are never asked about, because the speaker has already continued.

**What the keys show**

| Key | What happens |
|---|---|
| `1` | one sentence: the waveform with its words, and the three traces. The terminal lists what each reader says at each silence |
| `2` | the same sentence with a second line for (c): the recogniser's partial results, when each became available, and any words in them that had not been said |
| `3` | Demo 1's plane (extra wait against the share of pauses spoken into), with one line per reader — see below |
| `4` | the sound-only readers on three versions of the sentence: original, resynthesised with the pitch untouched, and resynthesised with the pitch flattened. Press again: averages by language |
| `5` | jumps to the first Taiwanese sentence if the recording list has any (the lecturer's set has none); otherwise, or pressed again: all four readers, averaged by language |
| `]` `[` `w` `p` `f` | next / previous sentence, the W1 sentence, play, play the flattened version |
| `g` | recompute the current sentence now, and report how long each part takes |
| `t` `h` `q` | the table for the slide, menu, quit |

**Putting a reader on Demo 1's plane** (`policy.py`, function `decide`). A reader becomes a turn-taking policy like this: 224 ms into a silence, ask it; if its probability is at least $\theta$, speak; otherwise fall back to a long silence threshold of 1504 ms. With $\theta = 0$ this is Demo 1's rule at 224 ms, and with $\theta > 1$ it is Demo 1's rule at 1504 ms, so both ends of every reader's line lie on Demo 1's curve. Each value of $\theta$ in between is one point. A reader that helps has points below and to the left of the curve. The large marker is the $\theta$ fixed in `demo_config.toml` before any recording was analysed.

**What is measured**

| Quantity | Definition |
|---|---|
| a reader's value at a silence | (a) the model's output on the audio up to that moment; (b) the latest frame already produced; (c) the words whose end time is not later than that moment, or the latest partial result already available |
| time of a word | each stretch of speech has hand-marked boundaries and a typed text. The last word of a stretch ends on the boundary; the others are spaced evenly inside it, which is an interpolation and not an alignment. Values at silences do not depend on it |
| words that had not been said | a partial result is aligned to the words spoken up to its audio time, with 0.3 s of slack; units of the partial left over are counted. A unit is one character in Mandarin and Taiwanese and one word in English. Mismatched units at an aligned position are reported separately |
| pitch flattened | Praat's manipulation (through `praat-parselmouth`): the pitch contour is replaced by a single value, the median of the sentence, and the sound is resynthesised by overlap-add. The control goes through the same resynthesis with the contour untouched |
| operating point | vertical: mid-turn pauses spoken into, over all mid-turn pauses, as in Demo 1. Horizontal: time from the hand-marked end of the turn to the moment the policy speaks, averaged over sentences |

No accuracy is reported. The lecturer's set has 17 sentences from one speaker.

`./present.sh selftest` checks the word timing, the alignment, the decision rule (against Demo 1's own rule, frame by frame) and the whole pipeline on synthetic sentences with stand-in readers; it needs no model, microphone or recording.

## Running it

The recordings and hand marks are Demo 1's: record and label there first. The lecturer's recordings are not in this repository.

```bash
cd speech_ai/demos && ./setup.sh && ./w03_d3_blank_heatmap/setup.sh   # the shared environment, torch, transformers
./w10_d1_echo_nlms/setup.sh                                           # adds silero-vad
cd w12_d1_threshold_curve && ./present.sh record && ./present.sh label
cd ../w12_d2_three_cues
./setup.sh                  # a second environment for readers (a), (b) and the resynthesis
./present.sh selftest
./present.sh fake           # synthetic sentences, stand-in readers: try the keys
./present.sh fetch          # needs the network, about 1.4 GB
./present.sh align          # give each stretch of speech its words
./present.sh check
./present.sh rehearse       # everything, non-interactive → runs/rehearsal/
./present.sh                # the keys above, reading runs/rehearsal/ back
./present.sh replay         # the same, without loading any model
```

The second environment exists because `maai` pins its own version of `transformers` and declares dependencies for live audio and plotting that this demo does not use; `setup.sh` installs it without them.

## Things to keep in mind

- A reader's probability and a decision are different things. A line that passes near the lower-left corner while its marker sits elsewhere means the reader separates pauses from endings, but not at the threshold that was fixed in advance.
- Reader (a) was trained to answer at the start of a silence. Its values in the middle of a word, drawn as the pale line, are outside what it was trained on.
- Reader (b) was trained on two people talking. A second channel that is silent throughout is not something it saw in training.
- Reader (c) uses a general chat model that was never trained for this. Its probabilities are small in absolute terms, so its threshold is 0.05 and not 0.5. Products that use this idea train the model for it.
- The recogniser's delay depends on the machine: the time of one decode is part of every number in that row.
- No model here claims to support Taiwanese, and the lecturer's recordings contain none. If you add Taiwanese sentences of your own (`lang = "nan"`): reader (b) uses its Mandarin weights, the recogniser is told the language is Mandarin, and reader (c) reads Taiwanese written in Han characters.
- With a handful of pauses per language, one pause moves an average a long way.
