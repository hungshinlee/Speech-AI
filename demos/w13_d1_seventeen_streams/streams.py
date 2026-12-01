# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W13 demo 1 的算術：把一段雙軌錄音排成 Moshi 訓練目標的 17 條子序列。只用 numpy，不碰任何模型。

規則的出處：Défossez et al. 2024（arXiv:2410.00037）。
  §3.4.3 式 4     acoustic 的各層比 semantic 晚 τ 格；還沒有東西可放的那幾格是一個固定的初始值
  §3.4.4 式 5     文字串流：先全部填 PAD；每個詞的 token 從它開始的那一格往後放；詞開始的前一格放 EPAD
                  （會蓋到前一個詞的 token 就不放）；詞從第一格開始時，EPAD 放第一格、token 往後移一格
  式 6            一格的順序：文字、系統的 semantic、系統的 acoustic、使用者的 semantic、使用者的 acoustic

這裡的索引從 0 起算（論文從 1）。詞開始的格 = floor(開始的秒數 × frame rate)。
"""
from __future__ import annotations

import numpy as np

PAD, EPAD, INIT = "PAD", "EPAD", "INIT"

# ── 語音活動：能量式（slides/scripts/analyze_duplex_audio.py 的 vad() 同一套規則與常數）──────────────
FRAME_MS, HOP_MS = 25.0, 10.0
MIN_SPEECH_MS, MAX_GAP_MS = 120.0, 200.0


def frame_db(x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    n, hop = int(round(sr * FRAME_MS / 1000.0)), int(round(sr * HOP_MS / 1000.0))
    if len(x) < n:
        return np.array([]), hop
    m = 1 + (len(x) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(m)[:, None]
    rms = np.sqrt(np.mean(np.asarray(x, dtype=np.float32)[idx] ** 2, axis=1))
    return 20.0 * np.log10(rms + 1e-10), hop


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """True 的區段 [(start, end_exclusive), …]。"""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    d = np.diff(mask.astype(np.int8))
    starts, ends = list(np.where(d == 1)[0] + 1), list(np.where(d == -1)[0] + 1)
    if mask[0]:
        starts = [0] + starts
    if mask[-1]:
        ends = ends + [mask.size]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def energy_vad(x: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """語音段 [(start_s, end_s), …]。門檻跟著這一條聲道自己的底噪與峰值走；動態範圍不到 12 dB 就當成整條沒有語音。"""
    db, hop = frame_db(x, sr)
    if db.size == 0:
        return []
    floor, peak = float(np.percentile(db, 20)), float(np.percentile(db, 98))
    if peak - floor < 12.0:
        return []
    mask = db > max(floor + 0.30 * (peak - floor), floor + 8.0)
    fps = 1000.0 / HOP_MS
    min_speech, max_gap = int(round(MIN_SPEECH_MS / 1000.0 * fps)), int(round(MAX_GAP_MS / 1000.0 * fps))
    for s, e in runs(~mask):
        if 0 < s and e < mask.size and (e - s) <= max_gap:
            mask[s:e] = True
    for s, e in runs(mask):
        if (e - s) < min_speech:
            mask[s:e] = False
    step = hop / sr
    return [(round(s * step, 4), round(e * step, 4)) for s, e in runs(mask)]


def n_frames(n_samples: int, sr: int, frame_rate: float) -> int:
    """Mimi 把不滿一格的尾巴補成一格。"""
    return int(np.ceil(round(n_samples / sr * frame_rate, 6)))


def frame_activity(segs: list, T: int, frame_rate: float, min_cover: float = 0.5) -> np.ndarray:
    """每一格（1 / frame_rate 秒）被語音段蓋到的比例 ≥ min_cover 就算「在出聲」。回長度 T 的 0／1。"""
    dur = 1.0 / frame_rate
    a = np.zeros(T, dtype=np.int64)
    for t in range(T):
        lo, hi = t * dur, (t + 1) * dur
        cover = sum(max(0.0, min(hi, e) - max(lo, s)) for s, e in segs)
        a[t] = int(cover >= min_cover * dur - 1e-9)
    return a


def frame_level_db(x: np.ndarray, sr: int, T: int, frame_rate: float) -> np.ndarray:
    """每一格的 RMS（dBFS）。全零的格是 −200。"""
    hop = int(round(sr / frame_rate))
    xp = np.zeros(T * hop, dtype=np.float64)
    n = min(len(x), T * hop)
    xp[:n] = np.asarray(x[:n], dtype=np.float64)
    rms = np.sqrt(np.mean(xp.reshape(T, hop) ** 2, axis=1))
    return 20.0 * np.log10(rms + 1e-10)


# ── 詞的時間 ───────────────────────────────────────────────────────────────
def place_words(words: list[dict], segs: list, snap: bool = True) -> list[dict]:
    """辨識器給的詞時間對上這條聲道的語音段。每個詞加三個欄位：
      used_start  排進文字串流時用的開始時間
      moved       開始時間落在語音段之外、而這個詞的範圍裡有一段語音開始 → 移到那一段的起點
      dropped     這個詞的整個範圍裡沒有任何語音 → 不排進文字串流
    snap=False 時原樣使用辨識器的時間（moved、dropped 都是 False）。"""
    out = []
    for w in words:
        s, e = float(w["start"]), float(w["end"])
        r = {**w, "used_start": s, "moved": False, "dropped": False}
        if snap:
            inside = any(a <= s < b for a, b in segs)
            touching = [(a, b) for a, b in segs if min(e, b) - max(s, a) > 0]
            if not touching:
                r["dropped"] = True
            elif not inside:
                r["used_start"], r["moved"] = float(touching[0][0]), True
        out.append(r)
    return out


# ── 文字串流（式 5）────────────────────────────────────────────────────────
def text_stream(words: list[dict], T: int, frame_rate: float) -> dict:
    """words：[{"word", "used_start", "pieces": [...], "dropped"}, …]，照時間排好。
    回 {"cells": 長度 T 的 list（PAD、EPAD 或 token 的字串）, "owner": 每一格屬於第幾個詞（−1 = 不屬於任何詞）,
        "overwritten": 被後面的詞蓋掉的 token 數, "epad_skipped": 因為會蓋到 token 而沒放的 EPAD 數, "cut": 排到 T 之外而丟掉的 token 數}"""
    cells, owner = [PAD] * T, [-1] * T
    over = skipped = cut = 0
    for i, w in enumerate(words):
        if w.get("dropped") or not w["pieces"]:
            continue
        t = int(np.floor(float(w["used_start"]) * frame_rate + 1e-9))
        if t >= T:
            cut += len(w["pieces"])
            continue
        if t == 0:
            if cells[0] == PAD:
                cells[0] = EPAD
            first = 1
        else:
            if cells[t - 1] in (PAD, EPAD):
                cells[t - 1] = EPAD
            else:
                skipped += 1
            first = t
        for j, p in enumerate(w["pieces"]):
            k = first + j
            if k >= T:
                cut += 1
                continue
            if cells[k] not in (PAD, EPAD):
                over += 1
            cells[k], owner[k] = p, i
    return {"cells": cells, "owner": owner, "overwritten": over, "epad_skipped": skipped, "cut": cut}


def text_shares(cells: list[str], mask: np.ndarray | None = None) -> dict:
    """PAD、EPAD、詞的 token 各佔幾格。mask 給定時只數 mask 為 1 的格。"""
    idx = range(len(cells)) if mask is None else [t for t in range(len(cells)) if mask[t]]
    n = len(idx)
    pad = sum(cells[t] == PAD for t in idx)
    epad = sum(cells[t] == EPAD for t in idx)
    return {"frames": n, "pad": pad, "epad": epad, "tokens": n - pad - epad,
            "padding_share": (pad + epad) / n if n else None, "pad_share": pad / n if n else None}


# ── acoustic delay（式 4）與 17 條 ─────────────────────────────────────────
def delay(codes: np.ndarray, n_dly: int, init: int = -1) -> np.ndarray:
    """(N_q, T) → 第 1 層（semantic）不動，其餘各層往後移 n_dly 格；空出來的格填 init。"""
    out = np.array(codes, dtype=np.int64, copy=True)
    if n_dly > 0:
        out[1:, n_dly:] = codes[1:, :-n_dly]
        out[1:, :n_dly] = init
    return out


STREAM_GROUPS = ("text", "sys_sem", "sys_ac", "usr_sem", "usr_ac")


def stream_rows(n_q: int) -> list[dict]:
    """17 條的順序（式 6）：每一條屬於哪一組、是第幾層。"""
    rows = [{"group": "text", "label": "text", "level": 0}]
    for who in ("sys", "usr"):
        rows.append({"group": f"{who}_sem", "label": f"{who} semantic", "level": 1})
        rows += [{"group": f"{who}_ac", "label": f"{who} acoustic {q}", "level": q} for q in range(2, n_q + 1)]
    return rows


# ── 數 ─────────────────────────────────────────────────────────────────────
def run_lengths(seq: list[int]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for v in seq:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([int(v), 1])
    return [(a, b) for a, b in out]


def token_census(codes: np.ndarray, mask: np.ndarray) -> dict:
    """mask 為 1 的那些格：每一層有幾種不同的 token、第 1 層最常見的幾個、整格（N_q 個一組）有幾種。"""
    idx = np.where(np.asarray(mask) > 0)[0]
    n = int(idx.size)
    if n == 0:
        return {"frames": 0, "distinct_per_level": [0] * codes.shape[0], "distinct_frames": 0, "top": [], "runs": []}
    sub = codes[:, idx]
    vals, cnt = np.unique(sub[0], return_counts=True)
    order = np.argsort(-cnt, kind="stable")
    return {"frames": n,
            "distinct_per_level": [int(np.unique(sub[q]).size) for q in range(codes.shape[0])],
            "distinct_frames": int(np.unique(sub.T, axis=0).shape[0]),
            "top": [{"token": int(vals[k]), "frames": int(cnt[k]), "share": float(cnt[k] / n)} for k in order[:6]],
            "runs": [list(r) for r in run_lengths([int(v) for v in sub[0]])]}


def bill(T: int, n_q: int, frame_rate: float) -> dict:
    """這一段錄音的帳。攤平：每一條每一格各佔一個位置；加起來：一格一個位置。

    小模型（depth）在使用時一格走 n_q 步：文字 token 由大模型的輸出過線性層得到，不是 depth 的一步
    （Moshi §3.4.1；moshi-mlx 0.3.0 的 depformer 是 8 個 slice。speech_ai/CLAUDE.md 4.186、4.204）。
    """
    n_str = 2 * n_q + 1
    return {"T": T, "N_str": n_str, "seconds": T / frame_rate,
            "tokens_in_target": n_str * T, "positions_flattened": n_str * T, "positions_summed": T,
            "backbone_steps_flattened": n_str * T, "backbone_steps_summed": T, "depth_steps_in_use": n_q * T,
            "per_second": {"flattened": frame_rate * n_str, "summed": frame_rate, "depth_in_use": frame_rate * n_q}}
