<!--
網站英文片段的來源檔（手寫）。scripts/build_weeks.py 依 `<!-- file: X -->` 切段，
寫成 _includes/X，供 syllabus.qmd 與 resources.qmd 引用。

中文原文在教師端的 private repo（不在這裡、不上網站）；兩邊各自維護。
改了大綱的對應區塊（延遲預算、教科書、附錄 A、附錄 B）記得回來同步這裡。
（原本的 disclaimer.md／"How to Read This Site" 已整段移除，不再上站。）
首頁的英文課程地圖另存 docs/course-map-en.md（ASCII 對齊敏感，單獨一檔）。
-->

<!-- file: latency.md -->
## The Latency Budget: The Course's Shared Coordinate System

Week 1 introduces the diagram below; each later week fills in what its module contributes.

Human turn transitions are a distribution, not a single mean. Across ten languages on five continents, informal conversation follows one norm — *minimal gap, minimal overlap*. From the end of a yes/no question to the start of the answer, the most common value is 0, the median is 100 ms and the mean 208 ms, and each language's own average stays within about a quarter of a second of that mean. In all ten, an answer that confirms what was asked comes sooner than one that does not (Stivers et al., *PNAS* 106(26): 10587–10592, 2009), and listeners read the extra wait as meaning (W12). The engineering target for "natural" comes from that distribution, not from any one of those numbers.

Each cell holds the time that elapses **after** the user stops speaking — not the module's total processing time. A streaming ASR has already consumed most of the utterance by then; counting that work again inflates the whole budget by an order of magnitude.

The template is cascade-shaped. A native full-duplex model has no endpoint-detection cell and no ASR tail: it emits on every frame. The budget stops fitting in W13, and that is the definition of full duplex rather than a flaw in the table.

```
user stops speaking
      ──▶ [endpoint detection] ──▶ [ASR tail]
      ──▶ [LLM prefill + first token]
      ──▶ [TTS first packet] ──▶ [playout buffer]
      ──▶ user hears
```

<!-- file: textbooks.md -->
## Core Textbooks

| Code | Source | Used for |
|:--|:------------------------------|:------------------|
| **JM3** | Jurafsky & Martin, *Speech and Language Processing*, 3rd ed. **online draft, 2026-08-19 release** (<https://web.stanford.edu/~jurafsky/slp3/>) | The baseline for the speech and dialogue chapters; free online, with the authors' own slides |
| **HAH** | Huang, Acero & Hon, *Spoken Language Processing*, Prentice Hall, 2001 | Solid derivations for signal processing, hearing and HMMs (old, but nothing has replaced it) |
| **YD** | Yu & Deng, *Automatic Speech Recognition: A Deep Learning Approach*, Springer, 2015 | Hybrid DNN-HMM through sequence discriminative training |
| **TAN** | Xu Tan, *Neural Text-to-Speech Synthesis*, Springer, 2023 | Systematic treatment of TTS |
| **LOI** | Loizou, *Speech Enhancement: Theory and Practice*, 2nd ed., CRC Press, 2013 | Statistical methods and evaluation metrics for enhancement |
| **VVG** | Vincent, Virtanen & Gannot, *Audio Source Separation and Speech Enhancement*, Wiley, 2018 | Separation and multichannel processing |
| **BB** | Bishop & Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024 | The mathematics under diffusion, normalizing flows and VAEs |

> ⚠️ **JM3 chapter numbers move between draft releases.** This course fixes the numbering of the **2026-08-19** release: Ch 7 *Transformers and Pretraining*, Ch 15 *Phonetics and Speech Feature Extraction*, Ch 16 *Automatic Speech Recognition*, Ch 17 *Text-to-Speech*, Ch 26 *Conversation and its Structure*, App A *Hidden Markov Models*, App K *Frame-based Dialogue Systems*. If you cite a chapter in a report, give the release date with it.

<!-- file: reading-table.md -->
## One Paper per Week

| Week | Topic | If you read only one |
|:--|:----------|:-------------------------|
| W1 | Systems view | Lu et al., *A Survey of Full-Duplex Spoken Dialogue Systems*, arXiv:2606.19453 |
| W2 | Signals and front end | **JM3** Ch 15 |
| W3 | Alignment | Graves et al., *CTC*, ICML 2006 |
| W4 | Sequence models and streaming | Graves, *Sequence Transduction with RNNs*, arXiv:1211.3711 |
| W5 | SSL | Hsu et al., *HuBERT*, TASLP 2021 |
| W6 | Codec / tokenization | Défossez et al., *Moshi* (the Mimi codec section) |
| W7 | ASR | Prabhavalkar et al., *End-to-End Speech Recognition: A Survey*, IEEE/ACM TASLP 2024 |
| W8 | TTS I | Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023 |
| W9 | TTS II | Rafailov et al., *DPO*, NeurIPS 2023 + ITU-T P.808 |
| W10 | Acoustic front end | Iwamoto et al., *How Bad Are Artifacts?*, Interspeech 2022 + Haeb-Umbach et al., *Far-Field Automatic Speech Recognition*, Proc. IEEE 2021 |
| W11 | Audio-native LM | Défossez et al., *Moshi*, arXiv:2410.00037 |
| W12 | Turn-taking | Skantze, *Turn-Taking in Conversational Systems: A Review*, CSL 2021 |
| W13 | Full-duplex architectures | Nguyen et al., *dGSLM*, TACL 2023 |
| W14 | Evaluation and alignment | Ohashi et al., *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models*, EMNLP 2026 |

<!-- file: toolchain.md -->
## Toolchain

**You need no compute for this course.** It is lectures throughout, and every demo is run live in class on an Apple-silicon laptop with 64 GB of unified memory and **no CUDA**. That last constraint is what decides most of this table — and it decides it more sharply for speech than it would for a text-only course, because a good deal of the classical ASR training stack is written against CUDA kernels.

| Purpose | First choice | Notes |
|:------------|:----------------|:--------------|
| ASR, most mature path | **`whisper.cpp`** | Apple silicon is a first-class target: inference runs on the GPU through Metal, and Core ML can put the encoder on the Neural Engine. The first run after install is slow while Core ML compiles |
| The MLX speech stack | **`mlx-audio`** | The actively developed one — text-to-speech, speech-to-text, separation, enhancement and VAD in a single package |
| NVIDIA's ASR models, on a Mac | `parakeet-mlx` | Parakeet with a streaming API. Worth noting that the models run here even though the framework they came from does not |
| Signal processing and metrics | `librosa`, `torchaudio`, `jiwer`, `pesq`, `pystoi` | Hardware-independent. Note that `torchaudio` is in maintenance mode: `load()` and `save()` are now TorchCodec, and `sox_effects` is gone |
| Speech modules (VAD, separation, speaker) | SpeechBrain, pyannote.audio, Silero VAD | Silero is fast enough on CPU that the question does not arise. pyannote 4 needs `ffmpeg` installed |
| Codec | Mimi | EnCodec (2022) and Descript Audio Codec (2023) are both frozen; Mimi is the one still moving, and it is what the full-duplex models in W13 use |
| TTS | `F5-TTS`, or the TTS models in `mlx-audio` | The slow part is the first run, which downloads the weights |
| Audio-native LMs | The speech-to-speech models in `mlx-audio`; Llama-Mimi through `transformers` | What W11's three demos run on this laptop: LFM2.5-Audio, Ming-3.0-audio-tiny, and the speech-only Llama-Mimi |
| End-of-turn detection | Smart Turn v3.2 (ONNX), voice activity projection (`maai`) | The two sound-based readers in W12 Demo 2, set against a plain silence threshold |
| **Full duplex** | **`moshi-mlx`** | This is what lets W13 run a full-duplex model live on a laptop instead of only playing recordings. The PyTorch build of the same model needs a 24 GB GPU and has no quantization, so on this machine MLX is not the fallback — it is the only path |

### What cannot be shown on this hardware

| Not available | Why |
|:-----------------|:--------|
| `bitsandbytes`, `vLLM`, FlashAttention, custom Triton kernels | CUDA only |
| NeMo | Built on NVIDIA's stack; its requirements begin with an NVIDIA GPU |
| GPU inference in `faster-whisper` | It is built on CTranslate2, whose GPU backends are CUDA and ROCm only. It runs here, but on the CPU — the "Apple Accelerate" it advertises is a CPU math library, not GPU acceleration. That distinction is worth holding on to: **"Apple silicon acceleration" means at least four different things** — Metal, the Neural Engine through Core ML, PyTorch's MPS backend, and Accelerate — and a tool that supports one of them supports none of the others by default |
| CosyVoice | No macOS or Apple-silicon support in its documentation |

> **The limitation is part of the material.** When something cannot run on this laptop, there is usually one missing kernel to name. In speech, what a system can do is bound to what it runs on — that is the latency axis, stated concretely.
