# Speech-AI — Speech Processing and Human-Machine Interaction

**語音處理與人機互動** · 中文版說明：[README.zh-TW.md](README.zh-TW.md)

A graduate course (Master's / PhD): 14 weeks × 3 hours, lectures throughout, in Mandarin; slides and the course site are in English. Assessment is a midterm report (40%) and a final paper (60%), both written in the INTERSPEECH long-paper format and done in teams of 1–4.

**Course site:** <https://hungshinlee.github.io/Speech-AI/>

**Lecturer:** [Hung-Shin Lee (李鴻欣)](https://web.ntnu.edu.tw/~hslee/)

**Semester:** Fall 2026 (115 學年度第 1 學期) · last updated December 23, 2026

This repository holds the *public* side of the course — the website source, the slides, the classroom demo code, the supplementary guides and the report template. The teaching materials it is generated from (the full course outline, speaker notes, exam questions and rubrics) live in a private repository and are not here; see [What is deliberately not here](#what-is-deliberately-not-here).

## The course in one sentence

The course is built backwards from a single question: **how do you build a spoken dialogue system that can listen while it speaks, be interrupted, and know when it is its turn to talk?** Starting from that end goal — a half- and full-duplex spoken dialogue AI system — it works out what has to be known about signal processing, representation learning, generative models and interaction modeling, and teaches exactly that, aligned with the state of the field in 2025–2026. The depth is graduate: derivation skeletons, the literature behind each idea, and open problems.

Three threads run through all fourteen weeks and are asked of every layer: **Representation** (what does this layer operate on — waveform, spectrogram, continuous SSL feature, discrete token — and what decides the frame rate), **Latency** (how much of the latency budget does this module spend, and is it algorithmic latency from lookahead or compute latency), and **Supervision** (where does this capability come from — labeled data, self-supervision, synthetic data, or human preference).

## Course map

| Part I — Foundations | Part II — Modules | Part III — Dialogue Systems |
|---|---|---|
| W1 A Systems View of Spoken Dialogue and the Latency Budget | W7 Speech Recognition: Where the Prior Lives — Three Paradigms, Decoding, Biasing, and the LLM Turn | W11 Audio-Native Language Models: Where Does the Text Go? Building Half-Duplex Spoken Dialogue |
| W2 Speech Signals, Auditory Front-Ends, and the Physics of Representation | W8 Speech Synthesis I: From a Line of Text to a Stretch of Sound — Where Length, Variation, Waveform and Latency Are Decided | W12 Full-Duplex I: Has the User Finished? Turn-Taking from Detection to Prediction |
| W3 The Alignment Problem: From HMM to CTC | W9 Speech Synthesis II: Who Is the Judge — Controllability, Post-Training, Evaluation, and Misuse | W13 Full-Duplex II: Listening and Speaking at Every Frame — Architectures, the Per-Frame Bill, and Data |
| W4 Sequence Models and Streaming Architectures: Transformer, Conformer, RNN-T | W10 The Physical Layer of Full Duplex: The Microphone Hears More Than the User — VAD, AEC, Enhancement, Separation, Speakers | W14 Closing the Loop: How Do You Know It Is Good? — Evaluation, Post-Training, Deployment, and Open Problems |
| W5 Self-Supervised Representation Learning: Where Speech Foundation Models Come From | | |
| W6 Neural Audio Codecs and Discretization: Turning Speech into a Language | | |

**W6 is the hinge of the course.** Everything in Part III rests on three things decided there — frame rate, token budget, and the separation of semantic from acoustic information — so that is the week not to miss. W3, W6 and W8 are the three mathematical peaks.

## What is published

The Fall 2026 lectures are over and **all fourteen weeks** are open: for every week, the week page (positioning, learning objectives, demos, references), the slides (`slides/wNN.qmd`, reveal.js), and the demo code (`demos/wNN_dK_*/`) — Parts I, II and III.

A few demos are not finished, and their week pages and READMEs say so: W12 demo 2 has not been rehearsed yet, W12 demo 1's hand-marked boundaries are still to be corrected, and W13 demo 2's frame-by-frame record will come from a second run. Some recordings are not published — the lecturer's own voice, and audio from the CANDOR corpus, whose terms do not allow redistribution; the READMEs say how to run those demos on recordings of your own.

Beyond the week pages:

- **Syllabus** carries the course setup, the three-part structure, and the **latency budget** — the shared coordinate system every week is measured against.
- **Slides** indexes the decks; each deck has a briefing slide before every live demo and the measured result as a fragment after it. Where a rehearsal contradicted the lecture's prediction (W6 demo 1: Mimi's first codebook alone keeps neither the words nor the voice), the slide says so rather than keeping the prediction.
- **Resources** lists the core textbooks, one paper per week, the toolchain the demos run on, and what cannot be shown on the demo hardware.
- **Supplements** has six items: a two-page **math prerequisites** refresher for the mathematics weeks 1–4 use, and five that back the two assessed deliverables — **26 problem cards** for an INTERSPEECH 2027 paper (Taiwan's languages, spoken dialogue, codecs and SSL, evaluation, robustness; resources checked against their official pages on 2026-10-16; the method is left to you), the **midterm report** guide (from a problem card to a proof of concept), the **final paper** guide (from MVP to a conference-ready paper), **writing and narrative logic** for speech papers, and the **LaTeX report template** used by both reports (INTERSPEECH 2026 long-paper kit with guidance boxes; download the ZIP and write in it on Overleaf or on your own computer). The five guides are in Chinese; the template is in English.
- **Special Topics** lists lectures outside the fourteen weeks; they are not on the course map and not assessed. Each has an English deck and an English companion page. **S1, the Zipformer family**, reads one ASR encoder down to its code — Zipformer (2022), the ICLR 2024 paper version (Zipformer2 in the code) and the Zapformer preview — and its companion page has a six-step ladder for re-implementing the pieces with a coding agent. **S2, the probabilistic era**, asks where the ideas of the systems before neural networks went — nine stops from Baum–Welch to dereverberation and beamforming, each tied to a problem the main course has already met — and its companion page lists four things to try on a laptop.

## For students

- **You do not need to run anything.** The course is lectures only. Every demo is run live by the lecturer, and every number on the slides comes from a rehearsal record checked into `demos/*/runs/rehearsal/`. The code is published so you can read it, re-run it, and change it.
- **Each week page has a Demos section** — one row per demo with *Why*, *What you see* and *Result*, linking to the demo's folder and its student README. The slide footer names the demo (`Demo K`) so the three line up.
- **The slides have no speaker notes.** Pressing `S` in a deck opens an empty notes panel. That is intentional, not a bug: the Chinese lecture script is part of the teaching materials and is not published.
- **Demos were tested on one machine** — a MacBook Pro M5 Max (64 GB unified memory, no CUDA), Python 3.12. `demos/README.md` says which demos are portable (standard library, or CPU-only numpy/scipy/PyTorch) and which need Apple silicon (`mlx`), and pins every package and model revision in `demos/versions.lock` and the per-demo `model.lock`. The lecturer's own recordings behind several demos are not published; those demos' READMEs say how to record your own input.
- **References are filtered before they reach the site.** Entries the course outline marks as unverified are dropped from the site rather than shown with a caveat, and the references added when each week from W2 on was revised were checked title and first author against the arXiv abstract page, the ACL Anthology, the ISCA archive, PMLR, or Crossref. Where a source is a blog post, model card, or specification rather than a peer-reviewed paper, the sentence says so.
- The site has a **presentation mode** (press `z`, or use the navbar button) that collapses the side panels for projection.

## Repository layout

Most of this repository is *generated*. Files marked ⚙︎ are overwritten on the next publish and must not be edited by hand; the first line of each such file says where its original lives.

| Path | What it is |
|---|---|
| `index.qmd`, `syllabus.qmd`, `resources.qmd` | Hand-written site pages (English) |
| `docs/site-en.md` | Source of the English prose blocks pulled into Syllabus and Resources (latency budget, textbooks, one-paper-per-week, toolchain) |
| `docs/course-map-en.md` | The course map in English, kept for reference; the one on the home page is generated |
| `weeks/w01.qmd` … `w14.qmd` | ⚙︎ Week pages, filtered from the private course outline by `scripts/build_weeks.py` |
| `_includes/*.md` | ⚙︎ Generated fragments: course map, weekly schedule, reading table, latency budget, textbooks, toolchain |
| `_includes/guides/*.md`, `guides/*.qmd` | ⚙︎ Weekly guides in Chinese, published from the private originals with their private blocks removed; `build_weeks.py` wraps each one in a page of its own, `guides/wNN.qmd`, linked from the week page below the slides link |
| `slides.qmd`, `supplements.qmd`, `special-topics.qmd` | ⚙︎ Slide index, Supplements index and Special Topics index (the companion pages of special topics are `supplements/Special_SN_*.md`) |
| `slides/wNN.qmd`, `slides/sNN.qmd`, `slides/theme.scss`, `slides/assets/` | ⚙︎ Slides with speaker notes **stripped**, published from the private originals; `assets/wNN/` holds the figures and the `wNN-data.json` / `wNN-metrics.json` every number on the slides is read from |
| `slides/scripts/` | ⚙︎ Analysis scripts referenced on the W1 slides (energy VAD and overlap / response / stop latency on a two-channel recording, two-track timeline figure) |
| `demos/` | ⚙︎ Classroom demo code, rehearsal records, and student-facing READMEs, published by whitelist; `demos/README.md` is the entry point, `common.py` / `dsp.py` / `selftest.py` are shared, `setup.sh` builds the shared `.venv` from `versions.lock` |
| `supplements/*.md` | ⚙︎ Supplementary guides (Chinese), published from the private originals with their private blocks removed |
| `supplements/Speech_AI_Report_Template.md`, `supplements/speech-ai-report-template.zip` | ⚙︎ The report template's one-page guide and the LaTeX project as a ZIP, both built from the private `report-template/` |
| `supplements/*.qmd` | ⚙︎ Quarto wrappers around the guides, generated by `build_weeks.py` |
| `scripts/build_weeks.py`, `scripts/visibility.py` | The filter: which sections of the outline are public (deny by default, whitelist), how citation markers are handled, which weeks are published, how the Demos tables are laid out |
| `styles.scss`, `_present-mode.html`, `_quarto.yml` | Site theme, presentation mode, Quarto configuration |
| `.github/workflows/publish.yml` | CI: a leak guard plus `quarto render`, deployed to GitHub Pages |
| `CLAUDE.md` | Notes for working in this repo: what is generated and what may be edited by hand |

## What is deliberately not here

The course outline (`course-outline.md`) is the single source of truth for the course and lives only in the private repository. Week pages on this site are produced from it by a **deny-by-default filter**: only three sections per week are public — *Positioning*, *Learning objectives*, and *References* — plus a student-facing *Demos* section that links to the published code. Lesson timing, the misconception list, demo scripts for the lecturer, and the private design notes stay private. The same goes for the Chinese speaker notes in the slides, the lecturer's demo READMEs (rehearsal notes and fallbacks), the lecturer's own recordings, the private blocks of the supplementary guides, and all assessment material (questions and rubrics).

If `docs/course-outline.md` ever appears in this repository, that is a regression, not a feature.

## How the site is built

The normal entry point is `bin/publish.py` in the private repository. One run does, in order:

1. re-extracts the speaker notes from the slide originals (so the lecturer's printable notes never drift from the decks);
2. publishes the slides **with the notes stripped**, together with `theme.scss` and `assets/`;
3. copies through five whitelist channels, each listed in the private `sites.json`: the demo folders (`public_demos`, with the lecturer's recordings excluded and absolute paths in rehearsal records redacted), the supplementary guides (`public_supplements`, private blocks removed), the weekly guides in Chinese (`public_guides`, private blocks removed, every picture and slide link checked), the report template (`public_report_template`, packed into the ZIP plus its one-page guide), and handout PDFs when a course has them;
4. runs the filtered build of the week pages and the `_includes/` fragments from `course-outline.md`;
5. checks that nothing teacher-only leaked across `weeks/`, `_includes/`, `guides/`, `slides/`, `demos/` and `supplements/` — a single surviving `::: {.notes}` block aborts the publish.

It does **not** commit or push; that is done by hand so the diff is always seen.

```bash
cd ~/Course-Hub && python3 bin/publish.py speech_ai
```

To rebuild only the week pages from a checkout of the outline (this path does not update slides, demos or supplements):

```bash
export COURSE_OUTLINE=~/Course-Hub/speech_ai/course-outline.md
python3 scripts/build_weeks.py   # after every outline change
quarto preview                   # local preview (brew install --cask quarto)
quarto render                    # produces _site/
```

Pushing to `main` triggers GitHub Actions, which **does not** rebuild the week pages (CI has no access to the outline). It only runs a leak check and `quarto render`. The cost of that design is that the site drifts if the local build step is forgotten.

Opening a new week requires two coordinated edits: add the week to `PUBLISHED_WEEKS` in `scripts/build_weeks.py` (controls the links on the home page, course map and resources) and add its page to the `render` list and sidebar in `_quarto.yml` (controls whether the page exists). The slide index links a deck — and its week page — only when the week is in `PUBLISHED_WEEKS` and `slides/wNN.qmd` exists, so a deck can be published here ahead of its week without a link appearing. `slides/*.qmd` is in the render list, though: do not commit a deck before its week opens.

Supplementary guides are written in the private repository and listed in `sites.json`; each one carries three comment lines under its H1 (`en`, `order`, `summary`) that drive the Supplements index. The English title of each week is written in the outline on the line after the week heading (`<!-- en: ... -->`), and the build fails if one is missing.

## Language

The site skeleton and the body of every published week page are in English. The English for each week is written in the outline alongside the Chinese and extracted at build time; a week without an English block falls back to Chinese rather than breaking, and the build prints the list of weeks still to be translated. Three things stay Chinese on purpose: each week page's `subtitle` (the Chinese week title, kept for cross-reference), the weekly guides in `guides/` (one week at a time, starting with W12), and the five guides in `supplements/`, which match the language of instruction (the special-topic companion pages in the same folder are in English). The report template is in English, like the papers it is for.
