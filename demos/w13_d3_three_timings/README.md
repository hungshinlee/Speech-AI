<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W13 · Demo 3 — Three kinds of timing, one ruler (slides p67–p69)

Where does a full-duplex model learn *when* to speak? From the timing in its training data. This demo puts three kinds of timing on one number line: a dialogue assembled from a script, recordings of a full-duplex model, and published figures for people. **No model runs during the demo**; it lays audio files out, finds where each channel has speech, and does arithmetic on the two lists of segments.

**The three sources**

| | what | where it comes from |
|---|---|---|
| a · scripted | an eighteen-turn written dialogue (`dialogue.toml`), read by two synthetic voices taking turns. The silence between turns is whatever the script says: one version puts 200 ms everywhere, the other draws each pause uniformly from 300–800 ms | the sentences are synthesised once with Kokoro (`audio/utt/`, see `audio/SOURCE.md`); `timing.assemble` lays them on two channels |
| b · a model's | two-channel recordings: a pre-recorded input on one channel, a full-duplex model's output on the other. 392 inputs, two model families, each as a base model and after post-training | the speech segments the W12 demo 3 stored for the 1,568 files of `kyutai/interactivity-alignment-samples` (`../w12_d3_four_moments/runs/rehearsal/segments.jsonl`); the audio itself is not needed |
| c · people's | **not measured here**: figures copied from two papers (`literature.toml`) | Heldner & Edlund 2010, Tables 5–6 (three corpora: Dutch, Scottish English, Swedish); Nguyen et al. 2023 (dGSLM), Table 2, the row for real Fisher conversations |

**The ruler** (`timing.py`, numpy only; the detector is `duplex.activity` of the W12 demo 3, read from that folder with its settings)

| quantity | definition |
|---|---|
| speech segment (IPU) | per channel: RMS level in 25 ms windows every 10 ms, above an energy threshold; stretches under 80 ms dropped, silences under 200 ms bridged |
| transition time $g$ | at every change of speaker: the start of the incoming speaker minus the end of the outgoing one. Positive is a gap, negative an overlap. A speaker who starts inside the other's speech and stops first has not taken the floor: no $g$ |
| pause / gap | a silence with the same speaker before and after / with different speakers |
| share of time with both speaking | seconds in which both channels have speech ÷ length of the recording |
| short reply | a segment under 1 s that sits in the other speaker's talk: the other is speaking when it starts, or spoke last before it, and the other is also the next to start. Durations only — there is no transcript, so this is not "backchannel" in a linguistic sense |
| for the model | only the changes of speaker that hand the floor *to the model* are counted, and only the model's short replies. The other channel was recorded beforehand and cannot react |

**Keys** (pressed in the plot window)

| Key | What happens |
|---|---|
| `1` | the scripted dialogue with 200 ms pauses: starts playing it (one voice in each ear; any key stops it) and draws both channels, with $g$ written at every change of speaker |
| `2` | three panels on one $g$ axis: the two scripted versions, the model, and markers for the published human figures |
| `3` | short replies per minute, share of time with both speaking, share of speaker changes with $g < 0$ |
| `r` | the scripted dialogue with drawn pauses |
| `m` | one recording of the model (played if the audio is on disk) |
| `n` | events per minute and seconds per minute, laid out like the dGSLM paper's Table 2, with that table's two rows underneath |
| `k` | the model's numbers split by the three sets of recordings |
| `b` · `f` | base ↔ post-trained model · the other model family (both stay switched until pressed again; `2`, `k` and `t` follow them) |
| `t` | the table on slide p69 |
| `g` | measures the scripted file again on the spot and prints thresholds and segments |
| `p` · `h` · `q` | play again · menu · quit |

**Results** (measured 2026-11-29, reproduced on the demonstration machine 2026-12-01; `runs/rehearsal/`)

| | scripted, 200 ms | scripted, drawn | a model's (PersonaPlex, base) | people's (papers) |
|---|---|---|---|---|
| $g$: median | +195 ms | +555 ms | +285 ms | +110 to +130 ms |
| $g$: standard deviation | 5 ms | 146 ms | 595 ms | 661 to 1,182 ms |
| changes of speaker with $g < 0$ | 0 of 17 | 0 of 17 | 6% of 621 | 40 to 42% |
| share of time with both speaking | 0% | 0% | 2.8% | 6% (3.6 s a minute) |
| short replies per minute | 0 | 0 | 1.8 | — |

- The scripted dialogue measures what was put into it: 195–205 ms where the script says 200 (the detector moves in 10 ms steps), nothing left of zero, no short reply. It does contain seven pauses *inside* turns — the synthesiser pauses at punctuation.
- The post-trained PersonaPlex: median +245 ms, 7% below zero, 2.5% of the time with both speaking, 3.0 short replies a minute.
- Laid out like the dGSLM table (key `n`), the scripted dialogue has the same zeros as that paper's text-based cascade: overlaps 0.0 a minute here, 0.0 there.

**Four things to keep in mind**

- The script is the simplest one possible, on purpose. A pipeline that learns timing from real two-channel speech (a multi-stream synthesiser) is a different thing; this demo does not evaluate any system.
- The model's recordings are not conversations. The inputs were built to probe three situations (a pause inside a turn, an interruption, one long turn), and the "user" does not react to the model. Pooling the three sets is an addition, not a corpus.
- The human column was measured by other people with other detectors, on other languages and tasks. The published overlap share is from English telephone speech; the $g$ statistics are from Dutch, Scottish English and Swedish. Read shapes, not differences of a few points. No histogram is drawn for people because none was digitised.
- The two model families did not receive the same input (see the W12 demo 3), so key `f` switches family rather than putting them side by side.

**Run it**

```bash
cd demos
./setup.sh                          # once: the shared environment
cd w13_d3_three_timings
./present.sh selftest               # needs nothing
./present.sh check
./present.sh                        # or: ./present.sh replay  (reads runs/rehearsal/)
./present.sh measure some.wav       # the same ruler on any two-channel WAV
```

Requirements: the shared `.venv` (numpy, matplotlib). The sentences in `audio/utt/` are already synthesised; `./present.sh tts` makes them again (it needs `mlx-audio` and the Kokoro weights, `./present.sh fetch`, and uses the worker of the W8 demo 2). To hear your own script, edit `dialogue.toml` and run `tts` again.

**Files**

| | |
|---|---|
| `timing.py` | the ruler and the assembler, numpy only |
| `demo.py` | the window, the subcommands |
| `demo_config.toml` · `dialogue.toml` · `literature.toml` | settings · the script · the published figures with their sources |
| `audio/utt/`, `audio/tts.json` | the eighteen synthesised sentences and how they were made |
| `runs/rehearsal/` | figures, the terminal transcript, `rehearsal.json` |

**Sources.** Model recordings: Ohashi, Zeghidour, Défossez & Kharitonov, *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models*, EMNLP 2026 (arXiv:2606.11167), `kyutai/interactivity-alignment-samples`, CC BY-NC 4.0 (only segment times derived from them are stored here). Human figures: Heldner & Edlund, *Pauses, gaps and overlaps in conversations*, Journal of Phonetics 38(4):555–568, 2010; Nguyen et al., *Generative Spoken Dialogue Language Modeling*, TACL 2023 (arXiv:2203.16502).
