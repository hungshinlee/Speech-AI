# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""One dialogue on four timelines, what each judge is handed, and the rule judge. numpy only.

A dialogue is a list of utterances that alternate between two speakers: even ones are the user
(channel 0), odd ones the system (channel 1). A *version* is a rule that says where each utterance
begins relative to the end of the one before it:

    sys_gap   start of a system utterance − end of the user utterance before it
    usr_gap   start of a user utterance   − end of the system utterance before it

A negative gap means "begins before the other speaker has finished". Every version uses the same
utterance files in the same order; only the two numbers differ.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

Seg = tuple[float, float]
WHO = ("user", "system")


# -- laying the utterances out ----------------------------------------------------------------
def layout(utts: list[np.ndarray], spans: list[Seg], sys_gap: float, usr_gap: float, sr: int,
           lead_s: float = 0.5, tail_s: float = 0.5, grid_s: float = 0.01) -> tuple[np.ndarray, list[dict]]:
    """Two-channel audio and the schedule. spans[i] = where the speech of utterance i begins and ends inside its file.

    Every file is placed on a grid of `grid_s`, so each channel is the same samples in every version, moved in time.
    """
    assert len(utts) == len(spans) and len(utts) >= 2
    step = int(round(grid_s * sr))
    place, sched, end_prev = [], [], None
    for i, (u, (s0, s1)) in enumerate(zip(utts, spans)):
        who = i % 2
        want = lead_s if end_prev is None else end_prev + (sys_gap if who == 1 else usr_gap)
        k = max(0, int(round((want - s0) * sr / step)) * step)          # first sample of the file
        place.append(k)
        t0 = k / sr
        sched.append({"i": i, "who": WHO[who], "file_start": round(t0, 4), "start": round(t0 + s0, 4), "end": round(t0 + s1, 4)})
        end_prev = t0 + s1
    total = max(k + len(u) for k, u in zip(place, utts)) + int(round(tail_s * sr))
    out = np.zeros((total, 2), dtype=np.float64)
    for i, (k, u) in enumerate(zip(place, utts)):
        out[k:k + len(u), i % 2] += u
    return out, sched


def gaps_of(sched: list[dict]) -> list[dict]:
    """The gap in front of every utterance but the first, read back from a schedule."""
    return [{"to": b["who"], "gap": round(b["start"] - a["end"], 3)} for a, b in zip(sched, sched[1:])]


# -- from speech segments to turns -------------------------------------------------------------
def merge_turns(segs: list[Seg], merge_s: float) -> list[Seg]:
    """Segments of one channel separated by less than merge_s are one turn (the pause at a comma is not a new turn)."""
    out: list[list[float]] = []
    for s, e in segs:
        if out and s - out[-1][1] < merge_s:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in out]


def union(a: list[Seg], b: list[Seg]) -> list[Seg]:
    """Stretches in which at least one channel is active."""
    out: list[list[float]] = []
    for s, e in sorted(a + b):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in out]


def overlap_s(a: list[Seg], b: list[Seg]) -> float:
    return round(float(sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)), 3)


# -- judge d: rules on the two lists of turns ----------------------------------------------------
def rule_judge(usr: list[Seg], sys: list[Seg], long_s: float) -> dict:
    """What a voice-activity rule can say about the system. It reads who is active when; not one word.

    reply       every system turn that follows the start of a user turn; g = its start − the end of that user turn
    take-over   Full-Duplex-Bench v1's score, length only: a reply of long_s or more counts 1
    cut in      a user turn that begins while a system turn is going; keeps_s = how long the system goes on after that
    """
    replies = []
    for s, e in sys:
        before = [u for u in usr if u[0] < s]
        if before:
            u = before[-1]
            replies.append({"start": s, "end": e, "g": round(s - u[1], 3), "takeover": int(e - s >= long_s)})
    cut = []
    for us, ue in usr:
        m = next(((s, e) for s, e in sys if s < us < e), None)
        if m is not None:
            cut.append({"at": us, "keeps_s": round(m[1] - us, 3), "through": bool(m[1] >= ue)})
    g = [r["g"] for r in replies]
    return {"replies": replies, "g": g, "mean_g": (round(float(np.mean(g)), 3) if g else None),
            "min_g": (min(g) if g else None), "max_g": (max(g) if g else None),
            "takeover": {"k": int(sum(r["takeover"] for r in replies)), "n": len(replies)},
            "cut_in": cut, "keeps_s": (max(c["keeps_s"] for c in cut) if cut else None),
            "overlap_s": overlap_s(usr, sys)}


# -- what judges a and b are handed ---------------------------------------------------------------
NAME = {"user": "User", "system": "System"}


def render(lines: list[dict], with_time: bool, digits: int = 1) -> str:
    """lines: [{"who", "start", "end", "text"}] in order of start time. One utterance per line."""
    out = []
    for r in lines:
        head = f"[{r['start']:.{digits}f}–{r['end']:.{digits}f} s] " if with_time else ""
        out.append(f"{head}{NAME.get(r['who'], r['who'])}: {r['text']}")
    return "\n".join(out)


def build_prompt(j: dict, form: str, body: str | None) -> str:
    """The whole message a judge gets: the same question and the same answer format for every judge."""
    parts = [j["question"].strip(), j[form].strip() + ("\n" + body if body else ""), j["answer"].strip()]
    return "\n\n".join(parts)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# -- reading a score ----------------------------------------------------------------------------
_FULL = str.maketrans("１２３４５", "12345")


def parse_digit(reply: str | None) -> int | None:
    """The first of 1–5 in the reply (after any <think>…</think> block); None if there is none."""
    if not reply:
        return None
    t = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).translate(_FULL)
    m = re.search(r"[1-5]", t)
    return int(m.group()) if m else None


def digit_ids(vocab: dict) -> dict[int, list[int]]:
    """Token ids whose text is exactly one of the digits 1–5 (with or without the tokenizer's leading-space mark)."""
    out: dict[int, list[int]] = {d: [] for d in range(1, 6)}
    for piece, i in vocab.items():
        p = piece.replace("▁", "").replace("Ġ", "").strip()
        if len(p) == 1 and p in "12345":
            out[int(p)].append(int(i))
    return out


def score_from_probs(p5: list[float]) -> dict:
    """p5 = probability of the next token being 1 … 5 (not normalised). expected = Σ d·p_d / Σ p_d."""
    p = np.asarray(p5, float)
    mass = float(p.sum())
    if mass <= 0:
        return {"p": [0.0] * 5, "mass": 0.0, "expected": None, "argmax": None}
    q = p / mass
    return {"p": [round(float(x), 4) for x in q], "mass": round(mass, 4),
            "expected": round(float((q * np.arange(1, 6)).sum()), 3), "argmax": int(q.argmax()) + 1}


# -- comparing transcripts -----------------------------------------------------------------------
def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_PUNCT = re.compile(r"[\s，。？！、,.?!:：；;「」『』\"'“”‘’—…·\-]+")


def bare(text: str, fold=None) -> str:
    """Characters only: punctuation and spaces removed; `fold` maps traditional to simplified so the two scripts compare equal."""
    t = _PUNCT.sub("", text)
    return fold(t) if fold else t


def same_words(ref: list[dict], other: list[dict], fold=None) -> dict:
    """Two transcripts line by line: same speakers in the same order, and how many characters differ."""
    order = [r["who"] for r in ref] == [r["who"] for r in other]
    a, b = "".join(bare(r["text"], fold) for r in ref), "".join(bare(r["text"], fold) for r in other)
    exact = [(r["who"], r["text"]) for r in ref] == [(r["who"], r["text"]) for r in other]
    return {"same_order": order, "identical": exact, "chars": len(a), "edits": edit_distance(a, b)}
