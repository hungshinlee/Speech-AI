# 期中報告與期末論文的 LaTeX 範本（INTERSPEECH long paper）
<!-- en: Report Template: Midterm Report and Final Paper -->
<!-- order: 5 -->
<!-- summary: The LaTeX project for both reports, in the INTERSPEECH long-paper format of the official 2026 paper kit, with guidance boxes on writing and research. Download the ZIP and write in it on Overleaf or on your own computer. -->
<!-- 此檔由 bin/publish_report_template.py 從 private repo 的 speech_ai/report-template/README.md 產生，請勿在公開 repo 直接編輯；zip 也是同一支腳本的產物。 -->

**Download: [speech-ai-report-template.zip](speech-ai-report-template.zip)** (44 files, 547 KB; version `81b381d`). Start from this ZIP, on Overleaf (upload it as a new project) or on your own computer; the file layout and the instructions below are the template's own `README.md`.

This is the LaTeX project template for the midterm report and the final paper.
Both use the format of an **Interspeech long paper**, built on the official Interspeech 2026
paper kit. The blue boxes in the `.tex` files contain guidance on writing and research;
red brackets mark the places you still have to write.

## Layout

```
(project root)
├── README.md               this file
├── Interspeech.cls         official Interspeech class (do not edit)
├── IEEEtran.bst            official bibliography style (do not edit)
├── report-guide.sty        macros for the guidance boxes, markers and fonts (do not edit)
├── midterm/                midterm report: research proposal + proof of concept
│   ├── main.tex            <- compile this file: the report
│   ├── supplementary.tex   <- and this one, if you use it: the supplementary material
│   ├── metadata.tex        title, authors, student IDs, emails, keywords
│   ├── references.bib      bibliography of the midterm report
│   ├── Interspeech.cls     identical to the copy in the root (see FAQ)
│   ├── IEEEtran.bst        identical to the copy in the root (see FAQ)
│   ├── figures/
│   └── sections/           one .tex file per section
└── final/                  final paper: a complete Interspeech long paper
    ├── main.tex            <- compile this file: the paper
    ├── supplementary.tex   <- the supplementary material (changes since the midterm, links, details)
    ├── metadata.tex
    ├── references.bib
    ├── Interspeech.cls
    ├── IEEEtran.bst
    ├── figures/
    └── sections/
```

## Getting started

The topic is yours to choose, as long as it is a problem about speech: recognizing,
understanding, generating or evaluating it, or interacting with machines through it.

1. Download the template (the zip file) and write in it, either on Overleaf (create a new
   project by uploading the zip file) or on your own computer. How to hand in the final
   paper is in "Handing in the final paper" below.
2. Compile `midterm/main.tex` for the midterm report and `final/main.tex` for the final paper,
   with pdfLaTeX (the default) and BibTeX. `supplementary.tex` in the same folder is a separate
   document; compile it on its own if you use it. On Overleaf, choose which file is compiled in
   the Overleaf menu (Main document). If your paper must show Chinese, Taiwanese
   Hokkien or Hakka text, read "Chinese or Taiwanese text in the PDF" below first.
3. Compile once and read every blue box in the PDF before you start writing.
   For the midterm, start with the six "Before you write" boxes after the abstract: they cover
   how to find, investigate and choose a problem. Keep a record of your candidates, searches
   and AI-assisted steps from the first day; the supplementary material has an optional section
   (Problem Discovery Log) where you can include it.
   For the final paper, start with the box "What the final paper is" after the abstract.
   Sections 3 to 6 carry one set of boxes for each kind of contribution (method, resource,
   analysis): follow the boxes for yours and delete the others. The last box, before the
   Acknowledgments, is the checklist to go through before the deadline.
4. Fill in `metadata.tex`. For each group member: the English name exactly as it appears on
   the passport, given name first (e.g. `\author[affiliation={1}]{Hung-Shin}{Lee}`), the
   student ID, and an email address.

## Handing in the final paper

- **Deadline:** January 10, 2027, at 23:59.
- **Two ways to hand in; choose one.**
  - **By email:** compress what you wrote in the template into a ZIP file, or export it
    directly as a PDF (the one compiled from `final/main.tex`; if you use the supplementary
    material, send the PDF of `final/supplementary.tex` too), and email it to
    the instructor (hslee@ntnu.edu.tw).
  - **On Overleaf:** sign up at <https://www.overleaf.com/> and create a new project by
    uploading the template's zip file. A free account can share a project with one person
    only, so one member of each group creates the project and shares it with the instructor
    (hungshinlee@gmail.com). Name the project `[Speech-AI] <title>`, where `<title>` is the
    English title of your paper, as you named the Prism project for the midterm.
- **`midterm/` holds your midterm report.** Copy the report you wrote in Prism into
  `midterm/`, and do not edit it afterwards. Prism is closing, so back up your work by
  following the official instructions: <https://help.openai.com/en/articles/20001615>. That page (read on
  2026-12-21) says that Prism shuts down on January 1, 2027, and that all its data is deleted
  then and cannot be recovered: export before that date. If you had already started writing
  in the `final/` folder of your Prism project, bring that text over too.
- **`final/` holds your final paper.** After the deadline, the instructor grades
  `final/main.tex`, so make sure it compiles.
- If anything is unclear, message or email the instructor, who is glad to talk it through
  with you; there is no need to worry.

## Four markers

| Marker | Looks like | Meaning |
|---|---|---|
| `\begin{guide}...\end{guide}` | blue box | Guidance on writing and research. Delete it when you are done, or keep it in the source and hide it with `\showguidesfalse`. |
| `\fillin{...}` | red brackets | Text you still have to write. |
| `\pending` | red *pending* | A number you have not measured yet. |
| `\src{Sec.~4.2}` | small grey *[Sec. 4.2]* | Where, in the paper you just cited, the claim you attribute to it appears. |

- Change `\showguidestrue` to `\showguidesfalse` in `main.tex` and all blue boxes disappear,
  so you can see the real length of your report.
- The red markers do **not** disappear. **Before the deadline, set `\showguidesfalse` in `main.tex`,
  compile, and look through the PDF: no red marker may remain.** One exception: in the midterm report,
  the cells of the planned-results table (Evaluation Plan) stay `\pending` until the final
  paper. In the proof-of-concept table, delete a row you did not run, and write `--` where
  there is no published or predicted value to expect. The final paper has no exception:
  delete a row or a column you could not measure, and adjust the claim that depended on it. (Searching the source also finds the
  markers that the guidance boxes mention; the PDF is what counts.)
- **Every measured number in every table must come from your own code.** If you have not run
  it yet, write `\pending`; never fill a cell with the value you hope to get. The only other
  numbers allowed are ones labeled as such: rows marked as reported by other papers; the
  "Expected" column of the midterm's proof-of-concept table (the published or predicted value
  you compare against); and planned quantities labeled as plans, such as the target size of a
  corpus you will record or an estimate of GPU hours (`50 (target)`, `about 20 GPU-hours
  (estimate)`).
- **Every claim you attribute to a paper carries `\src{...}`**, placed right after the citation:
  `Smith et al.~\cite{smith2024}\src{Sec.~4.2, Tab.~3} show that ...`. When one sentence
  attributes two claims to the same paper, give each claim its own note. Open the PDF, find the
  passage, write where it is. Citations that only point to a work ("we use the toolkit
  of [X]") do not need one. The grey notes stay in the PDF for this course
  (`\showsourcestrue` in `main.tex`).

## Length (Interspeech long paper)

- At most **10 pages**. Pages 9 and 10 are reserved for three sections only: Acknowledgments,
  Generative AI Use Disclosure, and References (they may start earlier if there is space).
- Everything else must fit in the **first 8 pages**: text, figures, tables, the Limitations
  and Ethical considerations sections, and any appendix.
- What does not fit goes into the supplementary material (`supplementary.tex`), which
  reviewers may read but are not required to. The paper must be understandable without it.
- These limits apply to the final paper, and there they are enforced: whatever lies beyond
  them (body text, figures or tables after page 8, and anything after page 10) is not graded.
  Check the length with `\showguidesfalse`. The midterm report has no length limit, in either
  direction; it keeps the same layout.
- For comparison, an Interspeech regular paper has at most 6 pages: 4 of content and 2 reserved.
  The final paper of this course is a long paper.

## What goes with the final paper

There is nothing to hand in besides the paper itself (see "Handing in the final paper").
A code repository is not required,
but it is recommended: put your code in a GitHub repository and give its link in the paper,
in a footnote of the Experimental Setup section or in the supplementary material
(Reproducibility Details). If you give links, make sure the instructor can open them.

- **Code repository (recommended):** an environment file, the configuration files, and the
  script that produces the numbers of the main table; for a resource, the collection,
  annotation and scoring scripts; for an analysis, the measurement and statistics scripts.
- **Prompts (required if you used any):** every text prompt exactly as the models saw it,
  for your system, for every baseline and for an LLM judge, in the supplementary material
  (Prompts and Judge Details); if they are too long, give one in full there and the path of
  the rest in the repository. Prompts that generated or labeled data count too. For an audio
  prompt (a reference utterance for zero-shot TTS, audio given to an audio language model),
  say which utterance it is. The prompts you gave an AI assistant while coding or writing do
  not count: those go in the Generative AI Use Disclosure.
- **Demo (even better):** if your output is audio (synthesis, voice conversion, enhancement,
  separation, audio-generating dialogue systems), audio samples for your system and the
  strongest baseline on the same inputs, including failures. GitHub Pages of the same
  repository is the simplest place for it; link it from the repository's README and from
  the paper.
- **Checkpoints and data (optional):** if they are small enough and the licenses and the
  speakers' consent allow it.
- **Changes since the midterm:** the first section of `final/supplementary.tex` lists what
  changed since the midterm report (question, hypothesis, contribution type, data, measures)
  and why. Changing is fine; the paper states the question as it is now. For a different
  topic altogether, tell the instructor first. A negative or mixed result, reported clearly,
  is a finding.

## References

- Interspeech uses numbered references in the IEEEtran style. Write `\cite{key}`, and name the
  authors in the sentence when they are its subject: `Kirkland et al.~\cite{kirkland2023mos}`.
- Each report has its own `references.bib` in its folder. When you start the final paper,
  copy the entries you still cite from `midterm/references.bib`.
- **Export every entry from an official source**: ISCA Archive, IEEE Xplore, ACL Anthology,
  PMLR, OpenReview, DBLP, or the paper's DOI page; for a paper that exists only on arXiv,
  `arxiv.org/abs/<id>`. Do not type entries from memory, and do not let an AI assistant
  produce them: AI assistants invent plausible-looking papers that do not exist.
- **Every entry has a `doi` or a `url` field** that points to its official record, so that
  anyone can check it with one click (a course rule; the official exports include one).
- ISCA's policy: cite peer-reviewed publications. Cite non-peer-reviewed sources (arXiv,
  software, personal communications) only when no peer-reviewed version exists, and keep them
  to a minimum. arXiv's "Comments" line is often not updated after acceptance, so search the
  ISCA Archive and IEEE Xplore by title too.
- Technical reports, model cards, blog posts and leaderboards are cited under the same policy,
  but say what they are in the sentence itself ("the X technical report, which is not
  peer-reviewed, states ..."), and give the date you read a number from a model card or a
  leaderboard.
- **Verify every citation** at three levels: it exists in an official record; the title,
  authors, venue and year match that record; and the claim you attribute is in the paper
  (that is what `\src` records). Cross-checking levels 2 and 3 with a second AI assistant is
  allowed, if it is a different assistant from the one that found the paper and it works
  from the PDF and the official record. Wherever it disagrees with you, read the paper yourself.
- The entries already in `references.bib` are examples used by the guidance boxes; they were
  checked against their official pages on 2026-10-16. Delete them once your paper no longer
  cites them.

## Page layout

The template uses the Interspeech **camera-ready** layout, which shows the author names, and
adds **line numbers**, so that feedback can refer to lines.
Keep this layout for the course.

For a real Interspeech submission, move the paper into **that year's paper kit**. Interspeech
2027 has a new one (class `Interspeech27`; LaTeX only, on
[Overleaf](https://www.overleaf.com/latex/templates/interspeech-paper-kit/svqkgcpdbxfg)),
and rejects without review a paper that does not use it. Copy your sections, figures, `.bib`
file and `report-guide.sty` (your text uses its commands) into the new kit; use the anonymous
review layout, `\documentclass{Interspeech27}`, which has line numbers of its own; set
`\showsourcesfalse` so that the grey `\src` notes disappear; and leave the Acknowledgments
out, since Interspeech allows them only in the camera-ready version. The `.bib` file is
submitted together with the PDF. We compiled `final/` in the 2027 kit this way with pdfLaTeX
(TeX Live 2023, 2026-12-23). The 2027 class does **not** compile with XeLaTeX, so `\zh` is not
available there: for Han characters use the `CJKutf8` package (not tested with this class) or
put them in a figure. See the
[submission instructions](https://interspeech2027.org/for_authors/prepare-a-submission/).

## Chinese or Taiwanese text in the PDF

Interspeech papers are written in English, but examples often need Han characters (error
cases, transcripts, a table of outputs). pdfLaTeX cannot typeset Chinese characters. If your
paper must show Chinese, Taiwanese Hokkien or Hakka text in Han characters:

1. Switch the compiler of the project to **XeLaTeX**. Nothing else in `main.tex` has to change:
   under XeLaTeX the template uses TeX Gyre Termes, Heros and Cursor (similar to the Times,
   Helvetica and Courier of `Interspeech.cls`) for Latin text, and looks for an installed
   Traditional Chinese font. Compile `supplementary.tex` the same way if it shows Chinese too.
2. Wrap every piece of Chinese in `\zh{...}`, e.g. `\zh{台語}`, also inside tables and
   captions. Lines break between Chinese characters inside `\zh`. Never in the abstract:
   Interspeech requires it to be ASCII only.
3. Compile and **search the log for `Missing character`**. A character the font does not have
   is left out of the PDF without an error. Two cases are common:
   - Tâi-lô and POJ tone marks such as the vertical line in *a̍* (U+030D) or the dot in *o͘*
     (U+0358) are missing from TeX Gyre Termes. Name a Latin font that has them in `main.tex`,
     e.g. `\def\reportmainfont{Liberation Serif}` or `\def\reportmainfont{FreeSerif}` if your
     installation has them, and look at the result.
   - Some Han characters used to write Taiwanese Hokkien lie outside the common Chinese fonts
     (*𪜶*, U+2A736, is missing from the version of Noto Serif CJK TC we tested, for instance). Name a font that has
     them with `\def\reportzhfont{...}`, or give the word in romanization.
4. If you use `\zh` and compile with pdfLaTeX, the compilation stops with a message telling
   you to switch to XeLaTeX.

The XeLaTeX setup was tested with TeX Live 2023; it has **not** been tested on Overleaf,
whose installed fonts may differ. If the log says that no Traditional Chinese font was found,
ask the instructor.

## FAQ

**Why are there three copies of `Interspeech.cls` and `IEEEtran.bst`?**
LaTeX and BibTeX look for these files only in a few fixed places. Depending on the editor,
they may run in the project root or inside `midterm/` or `final/`; with a copy in each place,
they are found either way. The copies are identical to the official kit. Do not edit or delete any of them.

**What is the `Path setup` block at the top of `main.tex`?**
It lets LaTeX find `report-guide.sty`, `metadata.tex` and the sections whether it runs in the
project root or inside the folder. Do not edit it.

**BibTeX says `I found no \citation commands`.**
The document cites nothing yet: in the untouched template, all citations are inside the blue
boxes, so hiding the boxes leaves no `\cite` at all. The message goes away once you cite
something. If your `supplementary.tex` cites nothing, delete its two bibliography lines.

**Can I write Chinese in comments?**
Yes. Comments starting with `%` never reach the PDF, so Chinese is fine there under any
compiler.

**Can I use the AI built into my editor (Overleaf's, for example)?**
Yes, under the same rules as any other AI assistant (see the Generative AI Use Disclosure
section): use it for editing and for checking, never to produce references, BibTeX entries or
numbers, and say in the disclosure what you used it for.

**Can I use `\paragraph`?**
No: the Interspeech class does not support it, and allows at most three levels of headings
(`\section`, `\subsection`, `\subsubsection`). Start the paragraph with bold text instead:
`\noindent\textbf{Closest work.}`.

---

`Interspeech.cls`, `IEEEtran.bst` and the page and formatting rules quoted in the guidance come
from the official Interspeech 2026 paper kit (`Interspeech.cls` version 2025-09-02).
The page rules for Interspeech 2027 long papers are the same (checked on 2026-12-23), so the
course template has not changed; only a real submission needs the 2027 class file.
