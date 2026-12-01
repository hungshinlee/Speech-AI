<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# Audio in this folder

| file | original |
|---|---|
| `candor_1.wav` | `candor_turn_taking/1/moshika-ps3.0.wav` |
| `candor_2.wav` | `candor_turn_taking/2/moshika-ps3.0.wav` |
| `candor_3.wav` | `candor_turn_taking/3/moshika-ps3.0.wav` |

Unmodified copies from the Hugging Face dataset `kyutai/interactivity-alignment-samples` (its card now states **CC BY-NC 4.0**):

> Ohashi, Zeghidour, Défossez & Kharitonov, *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models*, EMNLP 2026 (arXiv:2606.11167).

Stereo, 24 kHz, 16-bit. **Channel 0 is the user** (a turn from a recorded human conversation); **channel 1 is the model's output** (Moshi, the `moshika` voice).

**These three files are not in the course's public repository.** Channel 0 comes from the CANDOR corpus, whose terms do not allow the input audio to be redistributed; since its revision of 2026-10-29 the dataset itself ships the CANDOR-based sets with the model's channel only. The files stay on the lecture laptop. To run the demo, use any stereo 24 kHz WAV with the user on channel 0 and the system on channel 1 — for example one of the `synthetic_pause_handling` recordings that W12 Demo 3's `./present.sh fetch` downloads — and point `[clips]` in `demo_config.toml` at it.
