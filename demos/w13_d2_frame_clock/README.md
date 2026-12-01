<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W13 · Demo 2 — How long does one frame take? (slides p53–p55)

The slides state a condition: Moshi produces one frame every 80 ms, so everything it does for a frame — one step of the large Temporal Transformer, the steps of the small Depth Transformer, and the codec on both sides — has to fit inside 80 ms. That is a claim about a machine. This demo runs Moshi on the lecturer's laptop (Apple silicon, through `moshi-mlx`) with a stopwatch around every frame.

**What runs**

| step | what | with |
|---|---|---|
| 1 | 80 ms of audio (1920 samples at 24 kHz) arrives, from the microphone or from a file | `moshi_worker.py` |
| 2 | the codec turns it into 8 tokens — timed as `enc` | Mimi (`rustymimi`) |
| 3 | the large model takes one step; the text token is read off its output through a linear layer — timed as `tmp` | `moshi_mlx`, `Lm._sample` |
| 4 | the small model takes 8 steps, one per speech token of the system — timed as `dep` | `moshi_mlx`, `DepFormer.sample` |
| 5 | the codec turns the 8 tokens into 80 ms of sound — timed as `dec` | Mimi |

Steps 3 and 4 are separated by wrapping `DepFormer.sample`: MLX evaluates lazily, so the wrapper forces the large model's output to be computed before the small model starts, and reads the clock there. `./present.sh check` reports what this wrapper itself costs (the same frames timed with and without it).

Moshi runs in `moshi-mlx`'s own environment (it pins an older `mlx` than the rest of the course's demos); `demo.py` starts it as a subprocess and only exchanges files and one line of JSON per frame. The arithmetic is in `frame_clock.py` (numpy only).

**What is measured**

| | definition |
|---|---|
| time for one frame | `enc` + language model (`tmp` + `dep` + bookkeeping) + `dec`. Audio-device buffering is not included |
| real-time factor | that time ÷ 80 ms. Below 1 the model keeps up; above 1 it cannot |
| behind | the moment a frame's answer is ready minus the moment that frame's audio was complete. About one frame time when the model keeps up; growing without bound when it does not |
| memory | what MLX reports as in use (weights plus the attention cache), read every 25 frames |
| the long run | a rehearsal, not a conversation: one recording (the user channels of the three Demo 1 samples, joined into a 42-second loop) is fed in at the live pace — a frame is not handed over before its 80 ms have passed — for as long as the program keeps going, once with 4-bit and once with 8-bit weights |

**What the program does with a long history** (key `4`, and where it stops)

Read from the source of `moshi-mlx` 0.3.0, not measured:

- the large model's attention cache (`RotatingKVCache`, `modules/kv_cache.py`) holds at most 4,096 frames;
- each step attends to the **last** 3,001 slots of that buffer (`Attention.__call__`, `modules/transformer.py`; 3,000 is the training context).

So for four minutes the model sees all of the past, and after that a sliding window of the last four minutes.

Then the program stops — at frame 4,096, 5 min 27.7 s, with both weights. The cause is not the large model but the codec. `rustymimi` 0.4.1, the Mimi implementation that `moshi-mlx` uses, builds Mimi's own small Transformer with a table of 8,192 rotary positions (`max_seq_len`, a default of the `Tokenizer`; the source comment says "the transformer works at 25hz so this is ~5 mins"). That Transformer runs at 25 Hz, two positions per 80 ms frame, so frame 4,096 asks for positions 8,192 and 8,193 and `encode_step` fails. The large model's cache is full at the same frame. Kyutai's own live scripts (`local.py`, `local_web.py`) stop earlier anyway: 4,000 frames by default, 5 min 20 s.

Two limits on what this shows:

- It is a setting of this implementation and version, not a property of Moshi the model. The PyTorch implementation was not read.
- What the model *does* over those five and a half minutes is a separate question. The demo prints words per minute, the share of frames with sound, and the share of repeated three-word sequences for each stretch of the rehearsal. With a looped input these numbers describe; they do not explain.

**Keys** (pressed in the plot window)

| Key | What happens |
|---|---|
| `1` | talk to Moshi with the 4-bit weights (headphones on: it has no echo cancellation). The plot shows each frame's time against the 80 ms line. Press again to stop |
| `2` | the same with the 8-bit weights |
| `s` | inside one frame: the large model's one step against the small model's eight |
| `m` | the arithmetic: 12.5 large steps and 100 small steps a second, against the measured times |
| `3` | the rehearsed run, until it stops: time per frame, how far behind, memory |
| `4` | past four minutes: which part of the past the model can look back at, up to where the program stops, and what it did in each stretch |
| `a` `b` `c` | 20 seconds of the rehearsal from 0:50, from 3:50, and the last 20 seconds before it stops (left: the audio fed in; right: Moshi). These recordings stay on the lecture laptop |
| `t` | the table on slide p55 |
| `h` · `q` | menu · quit |

**Run it** (Apple silicon only: `moshi-mlx` needs MLX on a Mac)

```bash
cd demos
./setup.sh                          # once: the shared environment
uv tool install moshi-mlx==0.3.0    # once: Moshi's own environment
cd w13_d2_frame_clock
./present.sh selftest               # no weights needed
./present.sh fetch                  # once, needs the network: 4.8 GB (4-bit) and 8.2 GB (8-bit)
./present.sh check
./present.sh rehearse               # about 11 minutes: each runs until it stops; or --minutes 0.5 --only q4 for a quick look
./present.sh                        # or: ./present.sh replay  (reads runs/rehearsal/, loads no model)
```

On a machine without a GPU that MLX can use, the demo still runs and the answer is the lesson: on a 2-core Linux CPU one frame took about 11 seconds — a real-time factor near 130.

**Results**

On the lecture laptop (MacBook Pro, M5 Max; `moshi-mlx` 0.3.0, `mlx` 0.26.5, `rustymimi` 0.4.1), 1 December 2026. `./present.sh check`, 150 frames at full speed, medians:

| | one frame | worst | real-time factor | language model (large + small) | codec, both ends |
|---|---|---|---|---|---|
| 4-bit | 52.6 ms | 55.3 ms | 0.66 | 18.4 ms (14.3 + 3.8) | about 34 ms |
| 8-bit | 59.1 ms | 64.9 ms | 0.74 | 24.2 ms (19.3 + 4.5) | about 35 ms |

Both keep up. The codec takes longer than the language model: in this version Mimi runs on the CPU, the 7B model on the GPU.

The rehearsal stopped at frame 4,096 (5 min 27.7 s) with both weights, for the reason above. Over those five minutes the delay did not grow, and memory grew in a straight line, about 0.37 GB a minute — the attention cache. The frame-by-frame record of that first run was not kept; the table on slide p55 will be filled in from the next one.

**Sources**

Moshi: Défossez et al., *Moshi: a speech-text foundation model for real-time dialogue*, arXiv:2410.00037 (2024). Weights: `kyutai/moshiko-mlx-q4`, `kyutai/moshiko-mlx-q8` (CC-BY-4.0). Input audio for the rehearsal: the user channels of three `kyutai/interactivity-alignment-samples` recordings (CC BY-NC 4.0). Those channels come from the CANDOR corpus, whose terms do not allow the audio to be redistributed, so neither the input nor the excerpts `a` `b` `c` are in this repository (see `../w13_d1_seventeen_streams/audio/SOURCE.md`). To rehearse yourself, point `clips` under `[rehearse]` in `demo_config.toml` at any 24 kHz WAV.
