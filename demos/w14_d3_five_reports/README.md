<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W14 Demo 3 — One system, five ways to report its latency

**The question.** "The latency is X ms." On one laptop, with one system and one set of rounds, how many honest values of X are there — and how far apart?

## What the demo does

The system is the cascade from W1 Demo 2: whisper.cpp → a text LLM → Kokoro, all on the laptop. One **round** is:

1. the loudspeaker plays a recorded question (the nine user lines of the scripted dialogue from W13 Demo 3, synthetic voice);
2. the program waits for a stretch of silence — the endpoint threshold, 1000 ms, the value W1 settled on;
3. it recognises the question, lets the LLM write until the end of its first sentence, synthesises that sentence, and
4. plays the first packet of audio through the loudspeaker.

The microphone records the whole round. The same rounds are then reported five ways.

| Key | The report | How it is obtained |
|---|---|---|
| `1` | on paper | the figure this system's own documentation gives for each cell (the W1 Demo 2 rehearsal sheet), added up |
| `2` | self-reported, the mean | the program's timestamps: start of recognition → first packet of synthesised audio in hand |
| `3` | self-reported, $Q_{0.5}$ and $Q_{0.95}$ | the same timestamps; a text histogram |
| `4` | the first call, cold | the same timestamps, for the first round after the models are loaded |
| `5` | at the listener | read off the **recording**: last voiced sample of the question → first voiced sample of the answer |

Two contrasts:

| Key | What changes |
|---|---|
| `q` | the LLM's weights: 4 bit against 8 bit — size on disk, memory, first token, tokens per second, and (press again) the answers side by side at temperature 0. The times on both sides come from rounds that were not played and recorded |
| `t` | a fake tool call — a fixed 1-second sleep — in one round out of ten: which of the reports moves, and by how much. "Without" is the same sixty rounds with the call's own time taken out |

Other keys: `d` splits the listener's wait into cells, marks the largest, and applies $D' = D - D_i(1 - 1/\gamma_i)$ to it; `l` runs a few more rounds live (the first press loads the models, so its first round is a cold one); `p` draws the histogram and the breakdown; `s` prints the slide table; `h` menu; `x` quit.

## How the listener's side is measured

Nothing is subtracted and no threshold is applied to the recording. The program knows the waveform of the question and of the answer it synthesised, so it finds each of them in the microphone's recording by cross-correlation (GCC-PHAT, 200–6000 Hz, searched within ±0.3 s of where the sample counters say it should be). The listener's wait is the distance, **in the recording**, between the question's last voiced sample and the answer's first voiced sample. Both events travel the same path — loudspeaker, air, microphone — so the measurement is what an ear at the microphone would get. When the correlation peak is too weak to trust (a noisy room), that round falls back to the program's sample counters and is marked `*`.

**One simplification, stated on screen.** The program does not run a voice-activity detector on the microphone. It knows when it played the question's last voiced sample; it adds the measured play-and-record delay of this laptop (`./present.sh check` measures it with three noise bursts) to get the moment that sample reached the microphone, and starts counting the silence from there. It is an endpointer that never fires early or late. A real one would add its own errors on top (W12).

## What the numbers do not include

One laptop, one user. There is no network cell and no queue, and the tail of a real service comes mostly from those two. The demo cannot show that tail. What it can show is that on a single quiet machine the *reports* already disagree.

The "on paper" figure is this course's own sheet for the same cascade, measured two months earlier on one sentence. It is a stand-in for a vendor's documented figures, not a vendor's claim.

The tool-call rounds and the 8-bit rounds are not played and recorded; their numbers are the program's timestamps only. Because playing and waiting change the timings (below), `q` and `t` compare them only with rounds that were not played and recorded either. With ten questions in turn and a call every tenth round, the tool call always falls on the same question.

## What the rehearsal run gave (M5 Max, 1 December 2026)

Ten questions — the nine in `w13_d3_three_timings/` and one the teacher recorded for W1 (not published) — in three batches: sixty rounds played and recorded, sixty with the tool call, thirty with the 8-bit weights. The record is `runs/rehearsal/rehearsal.json`; `./present.sh replay` reads it back without loading a model.

| Key | Measured |
|---|---|
| `1` | 288 ms |
| `2` | 620 ms |
| `3` | $Q_{0.5}$ 599 ms, $Q_{0.95}$ 731 ms — ×1.18 the mean |
| `4` | 909 ms — ×1.5 the median; the slow cell was the synthesiser (447 ms, against 112 ms afterwards) |
| `5` | 2,135 ms — 1,539 ms more than self-reported: the 1,000-ms wait for silence, 400 ms of silence at the head of the synthesised reply, 133 ms for the rest (medians, round by round) |
| `q` | first token 95 against 112 ms; 140 against 96 tokens per second; memory 13.2 against 25.0 GB; 2 of 10 answers identical at temperature 0 |
| `t` | mean +101 ms, median +4 ms, $Q_{0.95}$ +999 ms; on paper +0 |

Three things the plan did not expect:

- **The synthesiser's first packet starts with silence.** About 0.3 s of it is exact zeros; the first voiced 10 ms comes about 0.4 s in. The program has the packet in hand, so its own clock has already stopped, while the listener still hears nothing. After the 1-second wait it is the largest cell — larger than any of the three models.
- **Playing and waiting slow the next computation.** The same 4-bit model gave its first token in 225 ms in the rounds that were played and recorded (each starts after a second or more of waiting), and in 95 ms in rounds run back to back without audio; recognition went from 79 to 127 ms. Why, we did not measure.
- **The cold first call was 1.5 times the median, not ten times.** The 4-bit model's first token was not slower on its first call; the 8-bit model's was (1,118 ms against 112 ms).

The play-and-record delay that `./present.sh check` measures came out inconsistent on the first try (115, 90, 90 ms), so the run used the default of 131 ms; the recording shows about 90. The program therefore waited about 40 ms longer than its 1-second threshold. The listener's figure is read off the recording and is not affected.

## Running it

```bash
cd speech_ai/demos && ./setup.sh               # the shared environment
cd w01_d2_pipeline && ./setup.sh && cd ..      # whisper.cpp, mlx-lm, mlx-audio (W1 Demo 2)
cd w14_d3_five_reports
./present.sh selftest                           # needs no model and no audio device
./present.sh fake                               # stand-ins for everything: try the keys
./present.sh fetch                              # the 8-bit weights (a large download); checks the 4-bit ones and Kokoro
./present.sh check                              # measures the play-and-record delay; one cold and one warm round
./present.sh rehearse                           # three batches, ten minutes or so; the loudspeaker talks throughout
./present.sh                                    # the keys above; reads the rehearsal back
./present.sh replay                             # the same, and never loads a model
```

These folders must sit next to this one: `w01_d2_pipeline/` (the cascade and its settings; its rehearsal sheet is the "paper" figure), `w13_d3_three_timings/` (the recorded questions), `w08_d2_nfe_cfg_first_packet/` (only its `model.lock`, for Kokoro's revision). The models need Apple silicon (MLX). Rehearse with the loudspeaker on and no headphones — the microphone has to hear the loudspeaker.

`latency.py` holds all the arithmetic (numpy only): the five reports, the breakdown, the search for a known waveform in a recording. `demo.py` holds the round, the audio loop, and the keys.
