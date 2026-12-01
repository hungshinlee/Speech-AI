<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# audio/ — where these files come from

`utt/NN_<voice>.wav` are the eighteen turns of `../dialogue.toml`, synthesised one sentence at a time with Kokoro
(`mlx-community/Kokoro-82M-bf16`, through `mlx-audio`; the revision, the package versions and the date are in `tts.json`).
Odd-numbered files use the voice `zf_xiaobei`, even-numbered ones `zm_yunxi`. Mono, 24 kHz, 16-bit.

No recording of a person is in this folder. `./present.sh tts` regenerates the files.

The two-channel dialogues the demo plays and measures are not stored: every run lays these files out again
(`timing.assemble`) into `runs/_build/scripted_fixed.wav` and `runs/_build/scripted_drawn.wav`.
