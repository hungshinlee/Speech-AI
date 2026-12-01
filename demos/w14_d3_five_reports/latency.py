# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W14 demo 3 的算術：同一批輪次，五種報法。只用 numpy。

一輪（round）是一個 dict，時間都是毫秒：
  cells  = {"asr", "llm_first", "llm_sentence", "tool", "tts"}   程式自己的時間戳拆成的幾段
  self   = 這幾段的和（辨識開始 → 合成交出第一段聲音）
  lis    = 聽的那一邊：錄音裡「問題的最後一個有聲取樣點」到「回答的第一個有聲取樣點」（沒有播錄時是 None）
  reply_onset_ms = 合成交出來的那一段聲音，從頭到第一個有聲的 10 ms 有多長（程式拿到了、還沒有人聽得到；有播錄時才有）
  cold   = 模型剛載入之後的第一輪

  stats            平均、分位數（numpy 的線性內插）、p95 ÷ 平均
  five_reports     紙上的／自報的平均／自報的 p50、p95／冷啟動的第一次／聽者端
  breakdown        聽者端的等待拆成幾格（每格取中位數），最大的一格、把它變成無限快最多省多少
  speech_bounds    一段乾淨的聲音從哪裡開始有聲、到哪裡結束（能量門檻）
  locate           一段已知的聲音在錄音裡的位置（GCC-PHAT，限在預期位置附近找）
  compare_answers  兩份權重對同一題的回答：逐字相同的有幾題
"""
from __future__ import annotations

import numpy as np

CELLS = ("asr", "llm_first", "llm_sentence", "tool", "tts")
CELL_EN = {"endpoint": "wait for silence (configured)", "asr": "ASR", "llm_first": "LLM: first token",
           "llm_sentence": "LLM: to the end of the first sentence", "tool": "tool call", "tts": "TTS: first packet",
           "onset": "silence at the head of the first packet",
           "rest": "out through the loudspeaker, in through the microphone"}
CELL_SHORT = {"endpoint": "wait for silence", "asr": "ASR", "llm_first": "LLM", "llm_sentence": "…", "tool": "tool", "tts": "TTS",
              "onset": "silence", "rest": "out + in"}
END = "。！？!?\n"


def first_sentence(text: str, min_chars: int = 1) -> str | None:
    """第一個句末標點為止的那一句；還沒有句末標點就回 None。"""
    for i, ch in enumerate(text):
        if ch in END and len(text[:i].strip()) >= min_chars:
            return text[: i + 1].strip()
    return None


def stats(values) -> dict | None:
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if a.size == 0:
        return None
    m = float(a.mean())
    p50, p95 = (float(np.percentile(a, p)) for p in (50, 95))
    return {"n": int(a.size), "mean": m, "p50": p50, "p95": p95, "min": float(a.min()), "max": float(a.max()),
            "p95_over_mean": p95 / m if m > 0 else None, "p95_over_p50": p95 / p50 if p50 > 0 else None}


def warm(rounds: list[dict]) -> list[dict]:
    return [r for r in rounds if not r.get("cold")]


def five_reports(rounds: list[dict], paper: dict, threshold_ms: float) -> dict:
    """paper = {"cells": {name: ms}, "extra": {name: ms}, "source": str}。threshold_ms：程式設定要等的靜音長度。"""
    w = warm(rounds)
    s = stats([r["self"] for r in w])
    cold = [r for r in rounds if r.get("cold")]
    lis_rounds = [r for r in w if r.get("lis") is not None]
    lis = stats([r["lis"] for r in lis_rounds])
    out = {"n_rounds": len(rounds), "n_warm": len(w), "threshold_ms": threshold_ms,
           "paper": {"sum": float(sum(paper["cells"].values())), "cells": paper["cells"], "extra": paper.get("extra", {}),
                     "sum_with_extra": float(sum(paper["cells"].values()) + sum(paper.get("extra", {}).values())), "source": paper.get("source")},
           "self": s, "cold": None, "listener": None}
    if cold and s:
        c = cold[0]
        out["cold"] = {"self": c["self"], "cells": c["cells"], "over_p50": c["self"] / s["p50"] if s["p50"] else None, "n": len(cold)}
    if lis:
        extra = stats([r["lis"] - r["self"] for r in lis_rounds])                 # 同一輪裡成對相減
        rest = stats([r["lis"] - r["self"] - threshold_ms for r in lis_rounds])
        has_on = all(r.get("reply_onset_ms") is not None for r in lis_rounds)
        onset = stats([r["reply_onset_ms"] for r in lis_rounds]) if has_on else None            # 「其餘」再拆：回答開頭的無聲
        after = stats([r["lis"] - r["self"] - threshold_ms - r["reply_onset_ms"] for r in lis_rounds]) if has_on else None
        out["listener"] = {**lis, "extra_over_self": extra, "rest": rest, "onset": onset, "rest_after_onset": after,
                           "n_acoustic": sum(1 for r in lis_rounds if r.get("lis_how") == "recording"),
                           "self_same_rounds": stats([r["self"] for r in lis_rounds])}
    return out


def breakdown(rounds: list[dict], threshold_ms: float) -> dict:
    """聽者端的等待拆成幾格，每格取中位數。沒有播錄的輪次時，只拆程式自己看得到的那幾格。"""
    w = warm(rounds)
    lis_rounds = [r for r in w if r.get("lis") is not None]
    use = lis_rounds or w
    cells = {}
    if lis_rounds:
        cells["endpoint"] = float(threshold_ms)
    for c in CELLS:
        v = float(np.median([r["cells"].get(c, 0.0) for r in use]))
        if c != "tool" or v >= 1.0:
            cells[c] = v
    if lis_rounds:
        if all(r.get("reply_onset_ms") is not None for r in lis_rounds):                    # 其餘＝回答開頭的無聲＋喇叭、麥克風、排程
            cells["onset"] = float(np.median([r["reply_onset_ms"] for r in lis_rounds]))
            cells["rest"] = float(np.median([r["lis"] - r["self"] - threshold_ms - r["reply_onset_ms"] for r in lis_rounds]))
        else:
            cells["rest"] = float(np.median([r["lis"] - r["self"] - threshold_ms for r in lis_rounds]))
    total = float(sum(cells.values()))
    order = sorted(cells, key=lambda k: -cells[k])
    big = order[0]
    return {"cells": cells, "sum_of_medians": total, "largest": big, "largest_ms": cells[big],
            "second": order[1] if len(order) > 1 else None, "second_ms": cells[order[1]] if len(order) > 1 else None,
            "largest_share": cells[big] / total if total else None, "listener": bool(lis_rounds), "n": len(use)}


def amdahl(total: float, cell: float, gamma: float) -> float:
    """把一格加速 gamma 倍之後的總延遲：D' = D − D_i (1 − 1/γ)。"""
    return total - cell * (1.0 - 1.0 / gamma)


# ── 聲音 ─────────────────────────────────────────────────────────────────────
def speech_bounds(x: np.ndarray, fs: int, below_peak_db: float = 40.0, win_ms: float = 10.0) -> tuple[float, float]:
    """(第一個有聲的時刻, 最後一個有聲的時刻)，秒。門檻：每 10 ms 的 RMS 比最大的那一格低不超過 below_peak_db。"""
    n = max(1, int(round(fs * win_ms / 1000)))
    m = len(x) // n
    if m == 0:
        return 0.0, len(x) / fs
    db = 20 * np.log10(np.sqrt(np.mean(np.asarray(x[: m * n], dtype=float).reshape(m, n) ** 2, axis=1)) + 1e-10)
    on = np.flatnonzero(db > db.max() - below_peak_db)
    return float(on[0] * n / fs), float((on[-1] + 1) * n / fs)


def locate(rec: np.ndarray, ref: np.ndarray, fs: int, expect_s: float, window_s: float = 0.3,
           band: tuple[float, float] = (200.0, 6000.0)) -> tuple[float, float]:
    """ref 在 rec 裡從第幾秒開始（GCC-PHAT，只用 band 裡的頻率；只在 expect_s ± window_s 裡找）。
    回 (秒, 尖峰 ÷ 同一個範圍裡的中位數絕對值)——第二個數小的時候不要信第一個數。"""
    n = int(2 ** np.ceil(np.log2(len(rec) + len(ref))))
    R = np.fft.rfft(rec, n) * np.conj(np.fft.rfft(ref, n))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    R = np.where((f >= band[0]) & (f <= band[1]), R / (np.abs(R) + 1e-12), 0.0)
    c = np.fft.irfft(R, n)
    lo = max(0, int(round((expect_s - window_s) * fs)))
    hi = min(max(len(rec) - 1, lo + 1), int(round((expect_s + window_s) * fs)))
    seg = c[lo:hi + 1]
    k = int(np.argmax(seg))
    return (lo + k) / fs, float(seg[k] / (np.median(np.abs(seg)) + 1e-12))


# ── 兩份權重 ─────────────────────────────────────────────────────────────────
def compare_answers(a: list[dict], b: list[dict]) -> dict:
    """a、b：兩份權重各自的輪次。每一題取各自最常出現的回答（溫度 0 時應該只有一種）。"""
    def by_input(rounds):
        d: dict[str, list[str]] = {}
        for r in rounds:
            d.setdefault(r["input"], []).append(r["reply"])
        return d
    da, db = by_input(a), by_input(b)
    rows = []
    for k in [k for k in da if k in db]:
        ra, rb = max(set(da[k]), key=da[k].count), max(set(db[k]), key=db[k].count)
        rows.append({"input": k, "a": ra, "b": rb, "same": ra == rb, "same_first_sentence": (first_sentence(ra) or ra) == (first_sentence(rb) or rb),
                     "distinct_a": len(set(da[k])), "distinct_b": len(set(db[k]))})
    return {"rows": rows, "n": len(rows), "n_same": sum(r["same"] for r in rows), "n_same_first_sentence": sum(r["same_first_sentence"] for r in rows),
            "deterministic_a": all(r["distinct_a"] == 1 for r in rows), "deterministic_b": all(r["distinct_b"] == 1 for r in rows)}


def llm_summary(rounds: list[dict]) -> dict:
    w = warm(rounds)
    g = lambda k: stats([r["llm"].get(k) for r in w if r.get("llm")])
    return {"first_token_ms": stats([r["cells"]["llm_first"] for r in w]), "tokens_per_s": g("gen_tps"), "prompt_tokens": g("prompt_tokens"),
            "self_ms": stats([r["self"] for r in w])}
