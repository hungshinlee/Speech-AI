# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""One ruler for any two-channel conversation. numpy only.

Input: two lists of speech segments in seconds, one per channel (speakers "a" and "b"). They come from the
energy detector of the W12 demo (`duplex.activity`); nothing here looks at audio.

The four kinds of stretch follow the usual operational definitions (Heldner & Edlund 2010; the dGSLM paper
counts the same four):

  IPU      a stretch of one speaker's speech with no silence longer than the detector bridges
  pause    silence with the same speaker before and after
  gap      silence with different speakers before and after
  overlap  both channels active

and the signed transition time g of a speaker change:

  the next speaker starts in silence, and the other speaker spoke last   ->  g = start - the other's end   (> 0)
  the next speaker starts while the other is speaking and outlasts them  ->  g = start - the other's end   (< 0)
  the next speaker starts while the other is speaking and stops first    ->  no speaker change (overlap inside a turn)

A "short reply" is an IPU shorter than `long_s` that sits in the other speaker's talk: the other speaker is
active when it starts, or spoke last before it, and the other speaker is also the next to start (or nobody is).
Only durations are used; there is no transcript.
"""
from __future__ import annotations

import numpy as np

Seg = tuple[float, float]
WHO = ("a", "b")


def _other(w: str) -> str:
    return "b" if w == "a" else "a"


def _active(segs: list[Seg], t: float) -> Seg | None:
    return next(((s, e) for s, e in segs if s <= t < e), None)


def _last_end(segs: list[Seg], t: float) -> float | None:
    ends = [e for s, e in segs if e <= t]
    return max(ends) if ends else None


def transitions(a: list[Seg], b: list[Seg]) -> list[dict]:
    """Every speaker change, in time order: {"t": start of the incoming IPU, "to": "a"|"b", "g": seconds}."""
    segs = {"a": a, "b": b}
    out = []
    for w in WHO:
        o = _other(w)
        for s, e in segs[w]:
            p = _active(segs[o], s)
            if p is not None:
                if p[0] < s and e > p[1]:                    # started inside the other's speech and outlasted it
                    out.append({"t": s, "to": w, "g": round(s - p[1], 3)})
                continue
            eo, es = _last_end(segs[o], s), _last_end(segs[w], s)
            if eo is not None and (es is None or eo > es):   # the other speaker spoke last
                out.append({"t": s, "to": w, "g": round(s - eo, 3)})
    return sorted(out, key=lambda r: r["t"])


def silences(a: list[Seg], b: list[Seg]) -> dict:
    """Silent stretches between the first and the last speech, split into pauses and gaps."""
    pts = sorted([(s, e, "a") for s, e in a] + [(s, e, "b") for s, e in b])
    pauses, gaps = [], []
    if not pts:
        return {"pause": pauses, "gap": gaps}
    reach, last = pts[0][1], pts[0][2]                       # how far speech extends so far, and whose end that is
    for s, e, w in pts[1:]:
        if s > reach:
            (pauses if w == last else gaps).append((reach, s))
        if e > reach:
            reach, last = e, w
    return {"pause": pauses, "gap": gaps}


def overlaps(a: list[Seg], b: list[Seg]) -> list[Seg]:
    out = [(max(s1, s2), min(e1, e2)) for s1, e1 in a for s2, e2 in b if min(e1, e2) > max(s1, s2)]
    return sorted(out)


def short_replies(a: list[Seg], b: list[Seg], long_s: float) -> dict:
    """{"a": [...], "b": [...]}: the short replies each speaker makes."""
    segs = {"a": a, "b": b}
    out: dict = {"a": [], "b": []}
    for w in WHO:
        o = _other(w)
        for s, e in segs[w]:
            if e - s >= long_s:
                continue
            during = _active(segs[o], s) is not None
            eo, es = _last_end(segs[o], s), _last_end(segs[w], s)
            after_other = eo is not None and (es is None or eo > es)
            nxt = sorted([(s2, o) for s2, _ in segs[o] if s2 > s] + [(s2, w) for s2, _ in segs[w] if s2 > s])
            other_next = (not nxt) or nxt[0][1] == o
            if (during or after_other) and other_next:
                out[w].append((s, e))
    return out


def tally(a: list[Seg], b: list[Seg], dur: float, long_s: float) -> dict:
    """Everything the ruler reports for one recording."""
    sil, ov, sr = silences(a, b), overlaps(a, b), short_replies(a, b, long_s)
    span = lambda v: round(float(sum(e - s for s, e in v)), 3)
    return {"dur": round(dur, 3), "n_ipu": {"a": len(a), "b": len(b)}, "ipu_s": {"a": span(a), "b": span(b)},
            "n_pause": len(sil["pause"]), "pause_s": span(sil["pause"]), "n_gap": len(sil["gap"]), "gap_s": span(sil["gap"]),
            "n_overlap": len(ov), "overlap_s": span(ov), "g": transitions(a, b),
            "short": {w: len(sr[w]) for w in WHO}, "short_in_overlap": {w: int(sum(1 for s, _ in sr[w] if _active(b if w == "a" else a, s))) for w in WHO}}


def g_stats(g: list[float]) -> dict:
    if not g:
        return {"n": 0, "median": None, "p25": None, "p75": None, "sd": None, "mean": None, "min": None, "max": None, "below_zero": None}
    v = np.asarray(g, float)
    q = lambda p: round(float(np.percentile(v, p)), 3)
    return {"n": int(v.size), "median": q(50), "p25": q(25), "p75": q(75), "sd": round(float(v.std(ddof=0)), 3), "mean": round(float(v.mean()), 3),
            "min": round(float(v.min()), 3), "max": round(float(v.max()), 3), "below_zero": round(float((v < 0).mean()), 4)}


def pool(tallies: list[dict], to: str | None = None) -> dict:
    """Add recordings up. `to`: keep only the speaker changes that hand the floor to this speaker (and that
    speaker's short replies); None keeps both directions."""
    mins = sum(t["dur"] for t in tallies) / 60.0
    g = [r["g"] for t in tallies for r in t["g"] if to is None or r["to"] == to]
    short = sum(t["short"][w] for t in tallies for w in WHO if to is None or w == to)
    per = lambda k: None if mins == 0 else round(sum(t[k] for t in tallies) / mins, 2)
    ipu = sum(t["n_ipu"][w] for t in tallies for w in WHO)
    ipu_s = sum(t["ipu_s"][w] for t in tallies for w in WHO)
    ov = sum(t["overlap_s"] for t in tallies)
    return {"files": len(tallies), "minutes": round(mins, 3), "g": g, "g_stats": g_stats(g),
            "per_min": {"ipu": None if mins == 0 else round(ipu / mins, 2), "pause": per("n_pause"), "gap": per("n_gap"), "overlap": per("n_overlap"),
                        "ipu_s": None if mins == 0 else round(ipu_s / mins, 2), "pause_s": per("pause_s"), "gap_s": per("gap_s"), "overlap_s": per("overlap_s")},
            "overlap_share": None if mins == 0 else round(ov / (mins * 60.0), 4),
            "short": int(short), "short_per_min": None if mins == 0 else round(short / mins, 2)}


def histogram(g: list[float], lo: float, hi: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Counts in bins of `width` seconds between lo and hi; values outside go into the first and last bin."""
    edges = np.arange(lo, hi + width / 2, width)
    v = np.clip(np.asarray(g, float), lo, hi - 1e-9) if g else np.zeros(0)
    return np.histogram(v, bins=edges)[0], edges


# -- building a scripted two-voice dialogue ---------------------------------------------------------------
def draw_gaps(n: int, mode: str, cfg: dict) -> list[float]:
    """The pauses the script puts between turns, in seconds: all equal, or drawn from a chosen range."""
    if mode == "fixed":
        return [float(cfg["fixed_s"])] * n
    rng = np.random.default_rng(int(cfg["seed"]))
    return [round(float(x), 3) for x in rng.uniform(cfg["drawn_lo_s"], cfg["drawn_hi_s"], size=n)]


def assemble(utts: list[np.ndarray], spans: list[Seg], gaps: list[float], sr: int, lead_s: float = 0.5, tail_s: float = 0.5) -> tuple[np.ndarray, list[float]]:
    """Lay the utterances on two channels, taking turns (even ones on channel 0, odd ones on channel 1).

    spans[i] is where the speech of utterance i begins and ends inside its own file, so that the silence between
    the end of one turn's speech and the start of the next is exactly gaps[i]. Returns (stereo float array, the
    start time of each utterance's file).
    """
    assert len(utts) == len(spans) == len(gaps) + 1
    starts, t_end = [], lead_s
    for i, (u, (s0, s1)) in enumerate(zip(utts, spans)):
        at = (lead_s - s0) if i == 0 else (t_end + gaps[i - 1] - s0)
        starts.append(max(0.0, at))
        t_end = starts[-1] + s1
    total = int(round((max(st + len(u) / sr for st, u in zip(starts, utts)) + tail_s) * sr))
    out = np.zeros((total, 2), dtype=np.float64)
    for i, (u, st) in enumerate(zip(utts, starts)):
        k = int(round(st * sr))
        out[k:k + len(u), i % 2] += u
    return out, [round(s, 4) for s in starts]
