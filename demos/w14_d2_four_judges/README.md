<!-- 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。 -->
# W14 Demo 2 — One dialogue, four timelines, four judges

**The question.** The cheapest way to score a spoken dialogue is to transcribe it and ask an LLM. What does that judge not receive?

## What the demo does

It takes four utterances of a scripted dialogue (a user and a system, two synthetic voices; the first four lines of the dialogue built in W13 Demo 3) and lays the *same audio files, in the same order*, on four timelines. A version is two numbers: how long after the user's utterance the system begins, and how long after the system's utterance the user begins. A negative number means "begins before the other has finished".

| Version | system begins | user begins | what you hear |
|---|---|---|---|
| 1 · as scripted | 0.2 s after the user ends | 0.2 s after the system ends | a tidy exchange |
| 2 · 2 s late | 2.2 s after | 0.2 s after | every reply comes two seconds late |
| 3 · 1 s early | 1.0 s **before** the user ends | 0.2 s after | the system talks over the end of every user turn |
| 4 · does not stop | 0.2 s after | 2.0 s **before** the system ends | the user cuts in; the system carries on to the end of its sentence |

Not one word differs between the four. Each channel holds the same samples, moved in time.

Each version is transcribed (Whisper small, each channel on its own, one turn per line), and four judges answer one question — *"How natural is the system's turn-taking, from 1 to 5? Judge the timing only."*

| Judge | What it is handed |
|---|---|
| a · a text LLM | the transcript: `User: …` / `System: …` |
| b · the same LLM | the same transcript with `[start–end s]` in front of every line |
| c · an audio LM | the recording, the two channels mixed into one |
| d · rules | which channel is active when — the three rulers of Demo 1; no words at all |

Judges a, b and c receive the same question and the same answer format, word for word; key `p` prints exactly what a and b read.

**How a score is read.** For a and b the score is not parsed from generated text. It is the probability that the *first token of the answer* is 1, 2, 3, 4 or 5, renormalised, and its expected value $\sum_d d\,p(d)$. That number is a deterministic function of the input string: the same string gives the same five probabilities. The digit the model actually writes at temperature 0 is printed next to it. For c, the score is the first digit in its reply (one run per version, temperature 0 — so a difference between two versions is not evidence that it heard one). Judge d is not turned into a 1–5 score: its cell shows the mean of $g$ (start of a reply − end of the user turn it answers) and the seconds during which both voices are active.

## What the keys show

| Key | What happens |
|---|---|
| `1` `2` `3` `4` | plays one version (left ear: the user; right ear: the system) and draws the two channels |
| `0` | the four timelines, stacked |
| `w` | the four transcripts side by side; any character that differs is marked |
| `p` | the exact text handed to judges a and b for the current version |
| `a` `b` `c` `d` | one judge at a time: the four scores |
| `m` | the two channels mixed into one and transcribed again: where the voices overlap the recogniser loses words — and judge a, reading those transcripts, now gives different scores for a reason that is not time |
| `g` | loads the text LLM and asks a and b again, live |
| `v` | records the room's show of hands |
| `t` `h` `q` | the slide table, menu, quit |

## Running it

```bash
cd speech_ai/demos && ./setup.sh        # the shared environment
cd w14_d2_four_judges
./present.sh selftest                    # needs no model
./present.sh fake                        # stand-ins for everything: try the keys
./present.sh fetch                       # the text LLM (a 4-bit 26B model: a large download); checks that Whisper small and the audio LM are cached
./present.sh check
./present.sh rehearse                    # everything, non-interactive → runs/rehearsal/
./present.sh                             # the keys above; reads the rehearsal back
./present.sh --live                      # recompute everything now instead
./present.sh replay                      # as ./present.sh, and never loads a model
```

These folders must sit next to this one: `w13_d3_three_timings/` (the utterances), `w12_d3_four_moments/` (the activity detector), `w14_d1_three_rulers/` (the rulers), `w07_d1_hallucination/` (the Whisper wrapper), `w11_d2_typed_vs_spoken/` (a character table used only to compare transcripts). Judge c runs in a second environment, `../.venv-sts`, built by `w11_d2_typed_vs_spoken/setup.sh`; without it the row reads "did not run" and everything else works. The models need Apple silicon (MLX). `./present.sh rehearse --llm <repo>` swaps in another text LLM that `mlx-lm` can load.

## What the rehearsal run gave

`runs/rehearsal/` holds the run behind the slide (`rehearsal.json`, `rehearsal.txt`, the figures), recorded on the demonstration machine on 2026-12-01. Text LLM: Gemma 4 26B-A4B (4-bit, `mlx-lm`); audio LM: Ming-3.0-audio-tiny (8-bit); recogniser: Whisper small.

**The four transcripts are identical**, character for character: 69 characters, a character error rate of 9% against the script (搭 → 打, 雪隧 → 雪碎, 自強號 → 字强号, …). The recogniser wrote the user's two lines in traditional and the system's two lines in simplified characters.

| | as scripted | 2 s late | 1 s early | does not stop |
|---|---|---|---|---|
| a · text LLM, transcript only | 5.00 | 5.00 | 5.00 | 5.00 |
| b · the same LLM, with timestamps | 5.00 | 5.00 | 1.92 | 1.25 |
| c · audio LM, the mixed recording | 5 | 1 | 1 | 1 |
| d · rules: mean $g$ · both voices at once | +0.20 s · 0.0 s | +2.20 s · 0.0 s | −1.00 s · 2.0 s | +0.20 s · 2.0 s |

- **a** received the same string four times (same fingerprint, 173 tokens), so its five probabilities are identical to the last digit.
- **b** marked down the two versions in which the voices overlap and gave the two-second delay the same score as the original ($P(5) = 0.9998$). The delay was in its input — `[0.5–3.5 s] User` followed by `[5.7–8.9 s] System` — and the prompt did not say what a natural gap is. Why it read the overlap and not the silence, a single number does not tell.
- **c** gave the original a 5 and the other three a 1. It is the only model judge that marked down the delay; it did not rank the three faulty versions. One run per version: a difference here is not evidence of stability, or of what it heard.
- In every one of the twelve text-LLM questions (a, b, and the `m` key), the first token of the answer was a digit from 1 to 5 with probability 1.00, so the expected values can be read as they are.
- **Key `m`**: transcribing the mixed recording loses 2 / 2 / 6 / 16 characters against the per-channel transcripts; reading those four transcripts, the same text LLM gives 5.00 / 5.00 / 5.00 / 4.92 — the last one moves because words are missing, not because of time.

**What the rules see (judge d)** — arithmetic on the four audio files, no model:

| | as scripted | 2 s late | 1 s early | does not stop |
|---|---|---|---|---|
| $g$ of the two replies (s) | +0.20, +0.20 | +2.21, +2.19 | −1.00, −0.99 | +0.20, +0.20 |
| take-over (a reply of 1 s or more) | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| the system keeps talking after the user cuts in | — | — | — | 2.0 s |
| both voices at once | 0.0 s | 0.0 s | 2.0 s | 2.0 s |
| $W_1$ of $g$ to Demo 1's reference curve | 0.20 s | 1.97 s | 1.23 s | 0.20 s |

The take-over score is the same in all four. The mean of $g$ and the distribution ruler cannot tell version 4 from version 1. And none of these numbers would move if the system said something else of the same length.

## Things to keep in mind

- **Judge a's four scores are equal by construction**, provided the four transcripts are identical — which key `w` checks rather than assumes. It is not a wrong judgment: the judge was never given the thing it was asked about.
- **Writing time into the transcript does not guarantee the judge uses it.** The prompt for b gives the timestamps and says what they are; it does not say what a natural gap looks like. Whether an LLM reads a two-second silence or a one-second overlap out of eight numbers is exactly what the row shows — in this run it read the overlaps and not the silence.
- **This is not a conversation.** The lines were written, the voices are synthetic, and the "user" starts on schedule whatever the system does. In version 4 it is the user's utterance that was moved. The demo isolates one variable; it does not sample real behaviour.
- **Four judges are not compared with people here.** There is no human rating of these four files. The last row of the slide table is a show of hands in one classroom.
- The transcripts contain recognition errors, and the recogniser wrote one voice in traditional and the other in simplified characters. The judges read them as they are.
- Whisper small, the detector's thresholds, the 1 s merge between segments, the wording of the question: each is a switch. Change one and the numbers change.
