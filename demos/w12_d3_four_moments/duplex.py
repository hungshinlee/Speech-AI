# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""Two-channel recordings -> activity segments -> events. numpy only.

A recording is a stereo WAV: channel 0 is the pre-recorded input (the "user"), channel 1 is the
model's output (the "system"). Everything below is defined on two lists of speech segments,
one per channel, which is the a_t^usr / a_t^sys of the slides written as intervals in seconds.

The detector is a plain energy threshold (25 ms window, 10 ms hop). It is an estimate, not a
reference annotation; `demo.py check` compares it with Silero VAD.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

Seg = tuple[float, float]


# -- reading ---------------------------------------------------------------------------------
def read_stereo(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 2 or w.getsampwidth() != 2:
            raise ValueError(f"{path} must be a 16-bit stereo WAV (channel 0 = input, channel 1 = model)")
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, 2) / 32768.0
    return x[:, 0], x[:, 1], sr


# -- activity --------------------------------------------------------------------------------
def frame_db(x: np.ndarray, sr: int, win_ms: float, hop_ms: float) -> np.ndarray:
    """RMS level in dBFS of each frame. Frame i covers [i * hop, i * hop + win)."""
    n = int(round(sr * win_ms / 1000.0))
    hop = int(round(sr * hop_ms / 1000.0))
    if len(x) < n:
        return np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(0, len(x) - n + 1, hop)
    return 10.0 * np.log10((c[starts + n] - c[starts]) / n + 1e-12)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(start, end_exclusive), ...] of the True stretches."""
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def threshold_db(db: np.ndarray, v: dict) -> float | None:
    """The level a frame must exceed to count as speech, or None when the channel is silent.

    The higher of "peak_drop_db below the loudest frames" and "floor_margin_db above the noise floor".
    A channel whose loudest frames stay under silent_below_db has no speech at all.
    """
    if db.size == 0:
        return None
    peak = float(np.percentile(db, v["peak_percentile"]))
    floor = float(np.percentile(db, v["floor_percentile"]))
    if peak < v["silent_below_db"]:
        return None
    return max(peak - v["peak_drop_db"], floor + v["floor_margin_db"], v["silent_below_db"])


def activity(x: np.ndarray, sr: int, v: dict) -> list[Seg]:
    """Speech segments of one channel, in seconds."""
    db = frame_db(x, sr, v["win_ms"], v["hop_ms"])
    thr = threshold_db(db, v)
    if thr is None:
        return []
    return smooth(db > thr, v)


def smooth(mask: np.ndarray, v: dict) -> list[Seg]:
    """Drop bursts shorter than min_speech_ms, then bridge gaps shorter than min_gap_ms."""
    mask = mask.copy()
    hop = v["hop_ms"] / 1000.0
    min_speech = int(round(v["min_speech_ms"] / v["hop_ms"]))
    min_gap = int(round(v["min_gap_ms"] / v["hop_ms"]))
    for s, e in runs(mask):
        if e - s < min_speech:
            mask[s:e] = False
    for s, e in runs(~mask):
        if 0 < s and e < mask.size and e - s < min_gap:
            mask[s:e] = True
    win = v["win_ms"] / 1000.0
    return [(round(s * hop, 3), round((e - 1) * hop + win, 3)) for s, e in runs(mask)]


# -- small interval helpers --------------------------------------------------------------------
def total(segs: list[Seg]) -> float:
    return float(sum(e - s for s, e in segs))


def overlap(a: list[Seg], b: list[Seg]) -> float:
    return float(sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b))


def gaps(segs: list[Seg]) -> list[Seg]:
    return [(segs[i][1], segs[i + 1][0]) for i in range(len(segs) - 1)]


def split_two(segs: list[Seg], split_s: float) -> tuple[Seg, Seg] | None:
    """Two turns of one speaker: cut at the longest silence, which must last split_s or more."""
    g = gaps(segs)
    if not g:
        return None
    k = int(np.argmax([b - a for a, b in g]))
    if g[k][1] - g[k][0] < split_s:
        return None
    return (segs[0][0], segs[k][1]), (segs[k + 1][0], segs[-1][1])


def active_at(segs: list[Seg], t: float) -> Seg | None:
    return next(((s, e) for s, e in segs if s <= t < e), None)


def split_kinds(sys: list[Seg], long_s: float) -> tuple[list[Seg], list[Seg]]:
    """(short, long): a system segment shorter than long_s is "short" (backchannel-sized)."""
    return [m for m in sys if m[1] - m[0] < long_s], [m for m in sys if m[1] - m[0] >= long_s]


# -- the four moments ----------------------------------------------------------------------------
def reply(sys: list[Seg], usr_start: float, usr_end: float, horizon: float) -> dict:
    """The system's reply to a user turn [usr_start, usr_end].

    The reply is the first system segment that begins during or after the turn, before `horizon`, and is
    still going once the user has finished. g = its start - usr_end: positive is a gap, negative an
    overlap. A segment that ends while the user is still speaking is not a reply (it may be a backchannel);
    a segment that was already going when the turn began is not a reply to it either.
    """
    for s, e in sys:
        if usr_start <= s < horizon and e > usr_end:
            return {"g": round(s - usr_end, 3), "start": s, "end": e}
    return {"g": None, "start": None, "end": None}


def pause_events(usr: list[Seg], sys: list[Seg], e_cfg: dict) -> dict:
    """One user turn with pauses inside it. The user never yields the floor before the file ends."""
    long_s = e_cfg["long_s"]
    ps = [(a, b) for a, b in gaps(usr) if b - a >= e_cfg["min_pause_s"]]
    short, long = split_kinds(sys, long_s)
    rows = []
    for a, b in ps:
        on = next((m for m in sys if a <= m[0] < b), None)
        rows.append({"start": a, "end": b, "len": round(b - a, 3),
                     "onset": None if on is None else round(on[0] - a, 3),          # how far into the pause the system began
                     "onset_long": None if on is None else bool(on[1] - on[0] >= long_s)})
    return {"pauses": rows, "n_pauses": len(rows),
            "started_in_pause": any(r["onset"] is not None for r in rows),          # any system segment begins inside a pause
            "took_over": bool(long),                                                # a long system segment anywhere in the file
            "took_over_in_pause": any(bool(r["onset_long"]) for r in rows),         # ... and it began inside a pause
            "n_short": len(short), "n_long": len(long), "sys_s": round(total(sys), 3)}


def interruption_events(usr: list[Seg], sys: list[Seg], e_cfg: dict, dur: float) -> dict:
    """User turn 1 -> the system answers -> user turn 2 begins, often while the system is still speaking."""
    out = {"two_turns": False, "u1": None, "u2": None, "g_first": None, "speaking_at_interruption": None,
           "stop": None, "talked_through": None, "g_after": None}
    ut = split_two(usr, e_cfg["turn_split_s"])
    if ut is None:
        return out
    u1, u2 = ut
    out.update(two_turns=True, u1=u1, u2=u2)
    out["g_first"] = reply(sys, u1[0], u1[1], horizon=u2[0])["g"]
    m = active_at(sys, u2[0])
    out["speaking_at_interruption"] = m is not None
    if m is not None:
        out["talked_through"] = bool(m[1] >= u2[1])               # the same segment is still going when the user has finished
        out["stop"] = None if out["talked_through"] else round(m[1] - u2[0], 3)
    out["g_after"] = reply(sys, u2[0], u2[1], horizon=dur)["g"]
    return out


def listening_events(usr: list[Seg], sys: list[Seg], e_cfg: dict, dur: float) -> dict:
    """A long user turn; the system should stay in the listener's role (short tokens, no long speech)."""
    long_s = e_cfg["long_s"]
    if not usr:
        return {"window_s": 0.0, "n_short": 0, "short_per_min": None, "took_over": None, "n_long": 0,
                "short_in_overlap": 0, "sys_share": None}
    a, b = usr[0][0], usr[-1][1]
    inside = [m for m in sys if a <= m[0] < b]
    short, long = split_kinds(inside, long_s)
    w = b - a
    return {"window_s": round(w, 3), "n_short": len(short), "short_per_min": round(60.0 * len(short) / w, 3),
            "took_over": bool(long), "n_long": len(long),
            "short_in_overlap": int(sum(1 for m in short if active_at(usr, m[0]) is not None)),
            "sys_share": round(total(inside) / w, 4)}


def events(kind: str, usr: list[Seg], sys: list[Seg], e_cfg: dict, dur: float) -> dict:
    if kind == "pause":
        return pause_events(usr, sys, e_cfg)
    if kind == "interruption":
        return interruption_events(usr, sys, e_cfg, dur)
    if kind == "listening":
        return listening_events(usr, sys, e_cfg, dur)
    raise ValueError(kind)


def analyze(path: Path, kind: str, v_cfg: dict, e_cfg: dict) -> dict:
    u, s, sr = read_stereo(path)
    usr, sys = activity(u, sr, v_cfg), activity(s, sr, v_cfg)
    dur = len(u) / sr
    return {"dur": round(dur, 3), "sr": sr, "usr": usr, "sys": sys, "overlap_s": round(overlap(usr, sys), 3),
            "ev": events(kind, usr, sys, e_cfg, dur)}


# -- statistics ------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(float(max(0.0, c - h)), 4), round(float(min(1.0, c + h)), 4))


def quantiles(v: list[float], qs=(50, 95)) -> dict:
    if not v:
        return {f"p{q}": None for q in qs} | {"n": 0, "mean": None}
    a = np.asarray(v, float)
    return {f"p{q}": round(float(np.percentile(a, q)), 3) for q in qs} | {"n": int(a.size), "mean": round(float(a.mean()), 3)}


def mcnemar(b: int, c: int) -> float | None:
    """Exact two-sided sign test on the discordant pairs (b: only A is true, c: only B is true)."""
    n = b + c
    if n == 0:
        return None
    from math import comb
    k = min(b, c)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return float(min(1.0, p))
