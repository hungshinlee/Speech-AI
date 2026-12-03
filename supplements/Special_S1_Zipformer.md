# 專題 S1：Zipformer 家族——每個零件憑什麼留下來
<!-- en: Special Topic S1: The Zipformer Family — What Earned Each Piece Its Place -->
<!-- order: 7 -->
<!-- summary: A lecture outside the 14 weeks that reads one ASR encoder down to its code: Zipformer (2022), the ICLR 2024 paper version (Zipformer2 in the code) and the Zapformer preview. Includes a six-step build-it-yourself ladder with acceptance tests for re-implementing the pieces with a coding agent. -->
<!-- 此檔由 bin/publish_supplements.py 從 private repo 的 <course>/supplements/ 過濾產生，請勿在公開 repo 直接編輯。 -->

This is a special topic outside the fourteen weeks: it is not on the course map and it is not assessed. Read it after Week 4 (Conformer, RNN-T, streaming). It uses a few terms from Weeks 3, 6 and 7, but none of their derivations.

Slides: [Special Topic S1](../slides/s01.qmd) (English slides, lectured in Mandarin, like the weekly decks).

## What this topic is about

The main course mentions Zipformer in one line in Week 4. This special topic opens it up: starting from an encoder that already works well (the Conformer), where is there still room to change things, what problem was observed before each change was made, what evidence the paper gives for keeping it — and which of those pieces the authors themselves removed three years later.

First, keep three names apart:

| Name | What it is | Is there a paper? |
|:---|:------------------------|:-------------|
| **Zipformer** (2022) | The first implementation in `k2-fsa/icefall` (`pruned_transducer_stateless7/`) | No |
| **Zipformer2** | The class name in the code (`zipformer/`); the ICLR 2024 paper titled *Zipformer* describes this version | Yes (arXiv:2310.11230) |
| **Zapformer** | A preview implementation (icefall's `zapformer/`; Pull Request #2082, merged on 25 November 2026 and still titled "preview") | None as of the end of November 2026 |

So this is not "three models, one after another". The lecture centres on the paper version, where the ablations can be checked, and uses the code before and after it as the two comparisons: what was dropped on the way to the paper, and what was dropped after it.

## After this topic you should be able to

1. Draw the six-stack U-Net of Zipformer2 with the frame rate of each stack, and explain why running the middle stacks at 6.25 Hz does not lose the time resolution the output needs.
2. Explain which three modules in a Zipformer2 block reuse one set of attention weights, and which part of the computation that saves.
3. Go from an observed failure to its fix: LayerNorm defeated by one large constant channel → BiasNorm; vanishing slope of Swish for negative inputs → Swoosh; Adam's update not scaling with the parameter's own scale → ScaledAdam.
4. Read an ablation table: tell which differences are larger than run-to-run noise and which are not, and name the questions the table does not answer.
5. For an architecture without a paper (Zapformer), separate three layers of evidence — the author's claims, the code, third-party adoption — and point out where they disagree.
6. Write acceptance tests for re-implementing a component with a coding agent: same input and output as the reference implementation, and identical outputs after loading the official weights.

## Build it yourself: six steps, each with an acceptance test

There is no classroom demo for this topic. Instead there is a ladder: re-implement the components with a coding agent, or by hand. **Each step gives you a specification and an acceptance test, not a prompt.** The biggest risk in vibe coding is code that runs but is wrong, and this topic happens to have a reference implementation to check your answers against.

None of it requires training a speech recognizer. A 16 GB GPU is more than enough, and most steps run on a CPU.

**Before you start**: the reference side has to run. icefall's `zipformer/scaling.py` runs `import k2` at the top, so that side needs k2 installed on a Linux machine with CUDA. Your own implementation should not depend on k2.

| Step | What to build | Acceptance test | Mistakes to expect |
|:--|:--------------|:--------------------|:----------------|
| 1 | BiasNorm, SwooshR, SwooshL (about twenty lines each) | On random inputs, the outputs match the reference implementation element by element (choose a tolerance and write it down); SwooshR(0) = 0 | Writing BiasNorm as "LayerNorm minus the bias"; making the scalar scale per-channel |
| 2 | Downsample, Upsample, Bypass, and wrapping one stack | Shape tests, including lengths that are not a multiple of the factor; with the Bypass coefficient at 0 the output equals the stack's input, at 1 it equals the module's output | Truncating when the length does not divide evenly; writing Upsample as interpolation |
| 3 | One complete block: attention weights computed once and reused by three modules | Load the reference implementation's weights for that layer; the outputs match under `eval()`. **Separately**, check that the weights really are computed only once | Each module computing its own weights — the output is right, but the reuse is missing |
| 4 | The whole encoder | Your own class loads the encoder weights of an official checkpoint and gives the same output on the same audio | Leaving out a mechanism that exists only during training still passes — list in your write-up what this test cannot catch |
| 5 (optional) | The two core steps of ScaledAdam: multiply the update by the parameter's scale, and treat the scale itself as something to learn | On a toy regression problem, make one layer's initial weights 100 times larger, and plot the convergence curves of Adam and ScaledAdam | Treating the scale as a constant computed once; leaving out bias correction |
| 6 | Ask the agent to list the differences between Zapformer and Zipformer2 | Every item points back to a line number in the code; mark the items the agent got wrong or cannot support | Taking claims from talks or articles as facts about the code; reporting something that is "still defined" as "still used" |

The official weights for steps 3 and 4 are on Hugging Face: `Zengwei/icefall-asr-librispeech-zipformer-2023-05-15` (medium size, about 65.55 million parameters; `exp/pretrained.pt`). Its configuration is the default of icefall's `zipformer/train.py`. The small and large models are `…-zipformer-small-2023-05-16` and `…-zipformer-large-2023-05-16` under the same account.

Step 4 is the core. **Loading someone else's weights and getting the same output** is the one acceptance test for a re-implementation that cannot be gamed. It has limits too: a matching forward pass does not mean training will give the same result, because some mechanisms exist only during training. Knowing what a test cannot catch matters as much as passing it.

Step 6 practises something different: do not trust summaries. Asking an agent to read the code and summarize it is a reasonable use, but every sentence of its summary has to point back to a line.

## Reading something that has no paper yet

The sources for the Zapformer part come in three layers, and each is trustworthy in a different way:

- **What the author says**: talks and press coverage. They give the design intent and the overall results, usually without the conditions (which dataset, which metric).
- **The code**: the implementation at one commit. It cannot be wrong about what it does, but it keeps changing, so pin the version and give the date. The slides are pinned to the version of 2026-11-28, three days after it was merged into the main branch; it was fixed twice more in those three days.
- **Adoption by third parties**: another team trained with it and released models. That is evidence that it works outside the authors' own setup, but the team changed the amount of data and the training recipe at the same time, so the result cannot be credited to the architecture.

The layers disagree in places (for example, the optimizer's name and the frame rate of each stack); the lecture goes through them one by one. A disagreement does not always mean someone got it wrong. Often it is the same thing at different times and under different settings.

## References

- Yao, Guo, Yang, Kang, Kuang, Yang, Jin, Lin & Povey, **Zipformer: A Faster and Better Encoder for Automatic Speech Recognition**, ICLR 2024 (arXiv:2310.11230) — the subject of this lecture; the corresponding class in the code is `Zipformer2`
- Gulati et al., **Conformer: Convolution-augmented Transformer for Speech Recognition**, Interspeech 2020 (arXiv:2005.08100) — the starting point
- Kuang, Guo, Kang, Lin, Luo, Yao & Povey, **Pruned RNN-T for fast, memory-efficient ASR training**, Interspeech 2022 (arXiv:2206.13236) — the loss this encoder is trained with by default (Week 4)
- Code in `k2-fsa/icefall` (source code, not papers): `egs/librispeech/ASR/zipformer/` (the paper version) and `egs/librispeech/ASR/pruned_transducer_stateless7/` (the 2022 first version, which has no paper)
- `egs/librispeech/ASR/zapformer/` in `k2-fsa/icefall` (Daniel Povey; Pull Request #2082, "Zapformer preview", merged on 25 November 2026) — source code of a preview implementation, not a paper, and still being fixed; this lecture is pinned to its state on 28 November 2026
- Sber, the GigaAM-v4 model card (Hugging Face `ai-sage/GigaAM-v4`) and the accompanying technical article of 27 November 2026 — a vendor's own description, not peer-reviewed; a third party training a Zapformer-based encoder at large scale
