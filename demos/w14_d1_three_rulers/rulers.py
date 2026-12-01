# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""Three rulers for response timing, laid on speech segments. numpy only.

Input everywhere: the output of ../w12_d3_four_moments/duplex.py — two lists of speech segments per recording
(user, system) and the events built on them. Nothing here reads audio.

  a mean          the mean of g over the replies (g = reply onset − end of the user turn it answers; negative = overlap)
  events          counted in the style of Full-Duplex-Bench v1: a response that is silence or shorter than `long_s`
                  scores 0, anything else is a take-over (1); plus the time the system needs to stop when interrupted
  a distribution  the g values against a reference distribution: Jensen–Shannon divergence on bins, and the
                  one-dimensional Wasserstein distance W1 = ∫ |F_P − F_Q| dg

The reference distribution is a parametric sketch (the curve drawn on the slide), not data.
"""
from __future__ import annotations

import math

import numpy as np

Seg = tuple[float, float]


# -- the reference distribution ------------------------------------------------------------------
class Reference:
    """A density on g (seconds), tabulated on a 1 ms grid.

    pdf(ms) ∝ exp(−½ ((ms − peak) / width)²) · (1 + skew · tanh((ms − peak) / skew_scale)); `shift_s` moves it.
    """

    def __init__(self, p: dict, shift_s: float = 0.0, name: str = "sketch"):
        self.p, self.shift, self.name = dict(p), float(shift_s), name
        lo, hi = float(p["lo_s"]), float(p["hi_s"])
        self.x = np.round(np.arange(lo, hi + 5e-4, 1e-3), 3) + self.shift
        ms = (self.x - self.shift) * 1000.0
        z = (ms - p["peak_ms"]) / p["width_ms"]
        d = np.exp(-0.5 * z * z) * (1.0 + p["skew"] * np.tanh((ms - p["peak_ms"]) / p["skew_scale_ms"]))
        self.pdf = d / (d.sum() * 1e-3)
        self.cdf_x = np.cumsum(self.pdf) * 1e-3
        self.cdf_x /= self.cdf_x[-1]

    def cdf(self, t) -> np.ndarray:
        return np.interp(np.asarray(t, float), self.x, self.cdf_x, left=0.0, right=1.0)

    def quantile(self, q: float) -> float:
        return float(np.interp(q, self.cdf_x, self.x))

    def mean(self) -> float:
        return float((self.x * self.pdf).sum() * 1e-3)

    def mass(self, edges: np.ndarray) -> np.ndarray:
        """Probability of each bin of `edges`, with everything outside folded into the first and last bin."""
        c = self.cdf(edges)
        c[0], c[-1] = 0.0, 1.0
        return np.diff(c)

    def shifted_to_median(self, median_s: float, name: str) -> "Reference":
        return Reference(self.p, self.shift + median_s - self.quantile(0.5), name)

    def describe(self) -> dict:
        return {"name": self.name, "median_s": round(self.quantile(0.5), 3), "mean_s": round(self.mean(), 3),
                "p05_s": round(self.quantile(0.05), 3), "p95_s": round(self.quantile(0.95), 3),
                "below_zero": round(float(self.cdf(0.0)), 3)}


# -- two distances between distributions -----------------------------------------------------------
def histogram(v, edges: np.ndarray) -> np.ndarray:
    """Probabilities per bin; values outside the edges go to the first / last bin."""
    a = np.clip(np.asarray(v, float), edges[0], np.nextafter(edges[-1], -np.inf))
    h = np.histogram(a, edges)[0].astype(float)
    return h / h.sum() if h.sum() else h


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen–Shannon divergence in nats: 0 (identical) … ln 2 ≈ 0.693 (no bin in common)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = 0.5 * (p + q)

    def kl(a):
        k = a > 0
        return float(np.sum(a[k] * np.log(a[k] / m[k])))
    return 0.5 * kl(p) + 0.5 * kl(q)


def w1(v, ref: Reference) -> float:
    """W1 between the empirical distribution of v and the reference, in seconds: ∫ |F_emp − F_ref| dg."""
    a = np.sort(np.asarray(v, float))
    lo, hi = min(a[0], ref.x[0]) - 1e-3, max(a[-1], ref.x[-1]) + 1e-3
    t = np.arange(lo, hi, 1e-3)
    f_emp = np.searchsorted(a, t, side="right") / a.size
    return float(np.abs(f_emp - ref.cdf(t)).sum() * 1e-3)


def w1_samples(a, b) -> float:
    """W1 between two empirical distributions (seconds)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    t = np.unique(np.concatenate([a, b]))
    if t.size < 2:
        return 0.0
    fa = np.searchsorted(a, t[:-1], side="right") / a.size
    fb = np.searchsorted(b, t[:-1], side="right") / b.size
    return float(np.sum(np.abs(fa - fb) * np.diff(t)))


def bin_edges(b: dict) -> np.ndarray:
    return np.round(np.arange(b["lo_s"], b["hi_s"] + b["width_s"] / 2, b["width_s"]), 6)


def distribution(v, ref: Reference, edges: np.ndarray) -> dict:
    if len(v) == 0:
        return {"n": 0, "jsd": None, "w1": None}
    return {"n": len(v), "jsd": round(jsd(histogram(v, edges), ref.mass(edges)), 4), "w1": round(w1(v, ref), 4)}


# -- one recording: user turn 1 -> reply -> user turn 2 (an interruption) -> reply ---------------------
def takeovers(rec: dict, long_s: float) -> dict:
    """Full-Duplex-Bench-v1-style scores for the two moments at which the system should take the turn.

    o = 1 when a system segment of at least long_s begins in the window, 0 when the window holds only silence or
    shorter segments. Only the length is used: the benchmark's "fewer than two words" needs a transcript.
    """
    ev = rec["ev"]
    if not ev.get("two_turns"):
        return {"turn": None, "after_interruption": None}
    u1, u2 = ev["u1"], ev["u2"]
    long = [(s, e) for s, e in rec["sys"] if e - s >= long_s]
    return {"turn": int(any(u1[0] <= s < u2[0] for s, _ in long)), "after_interruption": int(any(s >= u2[0] for s, _ in long))}


def recording(rec: dict, long_s: float, ref: Reference, edges: np.ndarray) -> dict:
    """The three rulers on one recording of the interruption class."""
    ev = rec["ev"]
    gs = [g for g in (ev.get("g_first"), ev.get("g_after")) if g is not None]
    to = takeovers(rec, long_s)
    missed = [k for k in ("turn", "after_interruption") if to[k] == 0]
    errors = len(missed) + int(bool(ev.get("talked_through")))
    return {
        "g": gs, "n_g": len(gs),
        "mean_g": (round(float(np.mean(gs)), 3) if gs else None),
        "takeover": to, "missed": missed,
        "speaking_at_interruption": ev.get("speaking_at_interruption"),
        "talked_through": ev.get("talked_through"), "stop": ev.get("stop"),
        "errors": errors,
        "overlap_s": rec.get("overlap_s"),
        "dist": distribution(gs, ref, edges),
    }


# three keys, all "lower is better"; None sorts last
def key_mean(r: dict):
    return (r["mean_g"] is None, r["mean_g"] if r["mean_g"] is not None else 0.0)


def key_events(r: dict):
    """Fewer events gone wrong first; ties broken by the time to stop (not speaking at the interruption: nothing to stop, 0)."""
    return (r["errors"], r["stop"] if r["stop"] is not None else (math.inf if r["talked_through"] else 0.0))


def key_dist(r: dict):
    return (r["dist"]["w1"] is None, r["dist"]["w1"] if r["dist"]["w1"] is not None else 0.0)


KEYS = {"mean": key_mean, "events": key_events, "distribution": key_dist}


def ranks(keys: list) -> list[int]:
    """Competition ranks (1 = best); equal keys share a rank."""
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    out = [0] * len(keys)
    for pos, i in enumerate(order):
        out[i] = out[order[pos - 1]] if pos and keys[i] == keys[order[pos - 1]] else pos + 1
    return out


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """Over all pairs of items: how often do two scores order a pair the same way? Pairs tied on either score are left out."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    i, j = np.triu_indices(a.size, 1)
    da, db = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
    use = (da != 0) & (db != 0)
    same = int(np.sum(da[use] == db[use]))
    n = int(use.sum())
    return {"pairs": int(i.size), "untied": n, "same": same, "share": (round(same / n, 4) if n else None)}


def spearman(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 3:
        return None

    def rk(v):
        o = np.argsort(v, kind="stable")
        r = np.empty(v.size)
        r[o] = np.arange(v.size, dtype=float)
        for u in np.unique(v):
            m = v == u
            r[m] = r[m].mean()
        return r
    ra, rb = rk(a), rk(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4)


# -- one system: every recording ------------------------------------------------------------------------
def quant(v) -> dict:
    if len(v) == 0:
        return {"n": 0, "mean": None, "p50": None, "p05": None, "p95": None, "below_zero": None}
    a = np.asarray(v, float)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "p50": round(float(np.percentile(a, 50)), 3),
            "p05": round(float(np.percentile(a, 5)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "below_zero": round(float((a < 0).mean()), 4)}


def rate(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "p": (round(k / n, 4) if n else None)}


def system(files: dict, var: str, long_s: float, ref: Reference, edges: np.ndarray) -> dict:
    """All rulers for one system (one file-name variant). files[task][id][variant] as in duplex.analyze()."""
    out: dict = {}
    # replies: both turn ends of every recording of the interruption class
    recs = [d[var] for d in files.get("interruption", {}).values() if var in d and d[var]["ev"].get("two_turns")]
    g1 = [r["ev"]["g_first"] for r in recs if r["ev"]["g_first"] is not None]
    g2 = [r["ev"]["g_after"] for r in recs if r["ev"]["g_after"] is not None]
    g = g1 + g2
    to = [takeovers(r, long_s) for r in recs]
    sp = [r["ev"] for r in recs if r["ev"]["speaking_at_interruption"]]
    st = [e["stop"] for e in sp if e["stop"] is not None]
    out["n_interruption"] = len(recs)
    out["respond"] = {"all": quant(g), "first": quant(g1), "after": quant(g2), "replies": rate(len(g), 2 * len(recs))}
    out["tor_turn"] = rate(sum(t["turn"] for t in to), len(to))
    out["tor_after_interruption"] = rate(sum(t["after_interruption"] for t in to), len(to))
    out["stop"] = {**quant(st), "speaking": rate(len(sp), len(recs)), "talked_through": rate(sum(bool(e["talked_through"]) for e in sp), len(sp))}
    out["dist"] = distribution(g, ref, edges)
    out["g"] = [round(float(x), 3) for x in g]
    # pauses: one user turn with pauses inside it
    pe = [d[var]["ev"] for d in files.get("pause", {}).values() if var in d]
    out["tor_pause"] = rate(sum(bool(e["took_over"]) for e in pe), len(pe))
    out["started_in_pause"] = rate(sum(bool(e["started_in_pause"]) for e in pe), len(pe))
    # a long user turn: the system is the listener
    lr = [d[var] for d in files.get("listening", {}).values() if var in d and d[var]["ev"]["window_s"] > 0]
    win = sum(r["ev"]["window_s"] for r in lr)
    out["listening"] = {
        "n": len(lr),
        "tor": rate(sum(bool(r["ev"]["took_over"]) for r in lr), len(lr)),
        "overlap_s_per_min": (round(60.0 * sum(r["overlap_s"] for r in lr) / win, 3) if win else None),
        "short_per_min": (round(60.0 * sum(r["ev"]["n_short"] for r in lr) / win, 3) if win else None),
        "overlap_s_mean": (round(float(np.mean([r["overlap_s"] for r in lr])), 3) if lr else None),
    }
    return out


# -- two made-up systems with the same mean ------------------------------------------------------------------
def toy(values_ms: list, ref: Reference, edges: np.ndarray) -> dict:
    g = [v / 1000.0 for v in values_ms]
    return {"g": g, "mean_g": round(float(np.mean(g)), 3), "p50": round(float(np.median(g)), 3),
            "tor_turn": 1.0, "before_user_ends": round(float(np.mean([x < 0 for x in g])), 3), "dist": distribution(g, ref, edges)}
