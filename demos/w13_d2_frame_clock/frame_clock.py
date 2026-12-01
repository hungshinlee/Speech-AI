# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W13 demo 2 的算術。只用 numpy；不載任何模型。demo.py 與 moshi_worker.py 都 import 這一份。

  budget()          一格的期限與每秒幾步（投影片 p52 的式子）
  codec_stop()      Mimi（rustymimi）的位置表走完的那一格：程式在這一格停（2026-12-01 彩排撞到的；見下）
  attended()        第 s 步的注意力看得到哪幾步（照 moshi-mlx 0.3.0 的兩段程式推出來的；見下）
  window_summary()  上面那件事逐步的摘要：看得到幾步、最新的一步離現在幾格
  regimes()         一段對話照「看得到什麼」分成幾段
  summarise()       逐格的時間 → 中位數、最差、即時係數、每分鐘
  behaviour()       逐格的文字 token 與輸出音量 → 每一段說了幾個詞、出聲幾成、重複幾成

attended() 的根據（moshi_mlx 0.3.0）：
  modules/kv_cache.py  RotatingKVCache：緩衝區長到 max_size 格之後不再長，新的一步從第 0 格起覆蓋最舊的。
  modules/transformer.py  Attention.__call__：只取緩衝區「最後面」的 context + 1 格（k[:, :, k_len - k_target_len:]）。
緩衝區沒滿時，最後面的格就是最近的步；滿了之後，新的一步寫在最前面，最後面的那些格是舊的。
moshi_worker.py 的 cachetest 用同一個 Transformer 類別（小尺寸、一層）逐步擾動輸入，對這裡的 attended() 逐步相等。
這個程式實際上走不到緩衝區寫滿之後（見下一段），所以 attended() 在第 4096 步以後的那一半只剩算術；selftest 照樣對它。

codec_stop() 的根據（rustymimi 0.4.1 = kyutai-labs/moshi 的 tag rustymimi-0.4.1）：
  rust/mimi-pyo3/src/lib.rs  mimi_cfg()：Mimi 的 transformer 是 max_seq_len.unwrap_or(8192)，註解「the transformer works at 25hz so this is ~5 mins」；
                             Tokenizer(path, *, num_codebooks=8, dtype="f32", max_seq_len=None)，device 是 CPU。
  rust/moshi-core/src/transformer.rs  RotaryEmbedding::new 先算好 max_seq_len 列的 sin／cos；apply_rotary_emb 用 narrow(0, offset, seqlen) 取——
                             位置走到 max_seq_len 就報 "narrow invalid args start + len > dim_len: [8192, 32]"。
Mimi 的 transformer 在 25 Hz，一格（12.5 Hz）走兩個位置：第 i 格用第 2i、2i + 1 個。所以第 8192 / 2 = 4096 格（從 0 數）的
encode_step 是第一個報錯的；做得完的是第 0–4095 格，4096 格 = 5:27.68。大模型的 KV cache（RotatingKVCache）也是 4096 格——同一格。
"""
from __future__ import annotations

import numpy as np


# ── 一格的期限 ───────────────────────────────────────────────────────────────
def budget(frame_rate: float, n_dep: int) -> dict:
    return {"frame_ms": 1000.0 / frame_rate, "temporal_steps_per_s": frame_rate, "depth_steps_per_s": frame_rate * n_dep, "n_dep": n_dep}


def codec_stop(max_seq_len: int, codec_hz: float, frame_rate: float) -> int:
    """做得完的格數：codec 的 transformer 每一格走 codec_hz / frame_rate 個位置，位置表有 max_seq_len 列。"""
    return max_seq_len // int(round(codec_hz / frame_rate))


# ── 注意力看得到哪幾步 ───────────────────────────────────────────────────────
def attended(s: int, context: int, max_size: int) -> np.ndarray:
    """第 s 步（從 0 數）的 query 對得到 key 的那些步，由小到大。可能不含 s 自己。"""
    length = min(s + 1, max_size)                       # update_and_fetch 回傳的緩衝區長度
    lo = length - min(context + 1, length)              # Attention 取 [lo, length)
    slots = np.arange(lo, length)
    return np.sort(s - ((s - slots) % max_size))        # 第 p 格放的是「不晚於 s、且 ≡ p (mod max_size)」的最新一步


def window_summary(n: int, context: int, max_size: int) -> dict:
    """逐步：看得到幾步（count）、看得到的最新一步（不算自己）離現在幾格（newest_age；1 = 上一格）、
    最舊的一步離現在幾格（oldest_age）、自己那一格在不在裡面（self_in）。閉式；selftest 對 attended()。"""
    s = np.arange(n)
    count = np.minimum(s + 1, context + 1)
    self_in = np.ones(n, bool)
    newest = np.where(s > 0, 1, 0)
    oldest = np.minimum(s, context)
    full = s >= max_size
    if full.any():
        lo = max_size - context - 1
        p = s % max_size
        stale = full & (p < lo)                          # 新的一步寫在被切掉的那一段
        self_in[stale] = False
        newest = np.where(stale, p + 1, newest)          # 最新看得到的是上一圈的最後一格
        oldest = np.where(stale, p + 1 + context, oldest)
        mixed = full & (p >= lo)
        newest = np.where(mixed & (p == lo), lo + 1, newest)   # 這一圈第一個落在窗內的：前一格在被切掉的那一段
        oldest = np.where(mixed, max_size - 1, oldest)
        oldest = np.where(mixed & (p == max_size - 1), context, oldest)
    return {"count": count, "newest_age": newest, "oldest_age": oldest, "self_in": self_in}


def regimes(n: int, context: int, max_size: int) -> list[dict]:
    """[a, b) 的清單。kind：all（全部的過去都看得到）、sliding（最近的 context 格）、
    stale（看得到的停在某一格，之後的都看不到）、mixed（新的加上一段舊的；中間有一段永遠看不到）。"""
    out, lo = [], max_size - context - 1
    cuts = [(0, min(n, context + 1), "all"), (context + 1, min(n, max_size), "sliding")]
    c = 1
    while c * max_size < n:
        cuts.append((c * max_size, min(n, c * max_size + lo), "stale"))
        cuts.append((c * max_size + lo, min(n, (c + 1) * max_size), "mixed"))
        c += 1
    for a, b, k in cuts:
        if b > a:
            out.append({"a": int(a), "b": int(b), "kind": k})
    return out


# ── 時間的摘要 ───────────────────────────────────────────────────────────────
def _q(x: np.ndarray, q: float) -> float | None:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else None


def stats(x) -> dict:
    x = np.asarray(x, float)
    return {"median": _q(x, 50), "p95": _q(x, 95), "p99": _q(x, 99), "max": _q(x, 100), "n": int(np.isfinite(x).sum())}


def summarise(fr: dict, frame_ms: float, frame_rate: float, n_dep: int, skip: int = 25) -> dict:
    """fr：逐格的陣列（ms）——enc、tmp、dep、rest、dec、lag；可缺 tmp／dep（沒有分開計時）。
    total = enc + lm + dec，lm = tmp + dep + rest。skip：開頭幾格不算進整體（第一次前向較慢），每分鐘的照算。"""
    n = len(fr["lm"])
    total = np.asarray(fr["enc"], float) + np.asarray(fr["lm"], float) + np.asarray(fr["dec"], float)
    body = slice(min(skip, max(n - 1, 0)), n)
    per_min = int(round(60 * frame_rate))
    out = {"frames": n, "seconds": n / frame_rate, "skip": skip,
           "total": stats(total[body]), "lm": stats(np.asarray(fr["lm"], float)[body]),
           "enc": stats(np.asarray(fr["enc"], float)[body]), "dec": stats(np.asarray(fr["dec"], float)[body])}
    for k in ("tmp", "dep", "rest"):
        if k in fr and np.isfinite(np.asarray(fr[k], float)).any():
            out[k] = stats(np.asarray(fr[k], float)[body])
    if "dep" in out and out["dep"]["median"] is not None:
        out["dep_per_step_median"] = out["dep"]["median"] / n_dep
        out["tmp_share_of_lm"] = out["tmp"]["median"] / (out["tmp"]["median"] + out["dep"]["median"])
    med = out["total"]["median"]
    out["rtf_median"] = None if med is None else med / frame_ms
    out["rtf_worst"] = None if med is None else out["total"]["max"] / frame_ms
    out["over_deadline"] = int((total[body] > frame_ms).sum())
    out["busy_share"] = None if med is None else float(np.nanmean(total[body]) / frame_ms)
    lag = np.asarray(fr.get("lag", np.full(n, np.nan)), float)
    out["lag"] = stats(lag[body])
    mins = []
    for m in range(int(np.ceil(n / per_min))):
        a, b = m * per_min, min(n, (m + 1) * per_min)
        if b - a < per_min // 4:
            break
        row = {"minute": m + 1, "frames": b - a, "total_median": _q(total[a:b], 50), "total_p95": _q(total[a:b], 95), "total_max": _q(total[a:b], 100),
               "lm_median": _q(np.asarray(fr["lm"], float)[a:b], 50), "lag_median": _q(lag[a:b], 50), "lag_max": _q(lag[a:b], 100),
               "over_deadline": int((total[a:b] > frame_ms).sum())}
        for k in ("tmp", "dep"):
            if k in fr:
                row[k + "_median"] = _q(np.asarray(fr[k], float)[a:b], 50)
        if "mem_gb" in fr:
            mm = np.asarray(fr["mem_gb"], float)[a:b]
            row["mem_gb"] = float(np.nanmax(mm)) if np.isfinite(mm).any() else None
        mins.append(row)
    out["per_minute"] = mins
    return out


def bins(x, width: int) -> tuple[np.ndarray, np.ndarray]:
    """每 width 格取一次中位數（畫圖用）。回傳（每一段中點的格數、中位數）。"""
    x = np.asarray(x, float)
    m = len(x) // width
    if m == 0:
        return np.array([]), np.array([])
    y = np.nanmedian(x[: m * width].reshape(m, width), axis=1)
    return (np.arange(m) + 0.5) * width, y


# ── 行為（描述，不是評分）─────────────────────────────────────────────────────
def words_from_pieces(pieces: list[str]) -> list[tuple[int, str]]:
    """逐格的 piece（沒有的是空字串）→（詞開始的那一格、詞）。▁ 開頭的 piece 開一個新詞。"""
    out: list[tuple[int, str]] = []
    for i, p in enumerate(pieces):
        if not p:
            continue
        if p.startswith("▁") or not out:
            out.append((i, p.lstrip("▁")))
        else:
            out[-1] = (out[-1][0], out[-1][1] + p)
    return [(i, w) for i, w in out if w]


def behaviour(pieces: list[str], out_db, spans: list[dict], frame_rate: float, speak_db: float = -45.0) -> list[dict]:
    """每一段（spans 的 a、b）：每分鐘幾個詞、出聲的格佔幾成、三個詞一組有幾成是這一場對話先前出現過的。"""
    words = words_from_pieces(pieces)
    out_db = np.asarray(out_db, float)
    norm = [w.lower().strip(".,!?;:\"'") for _, w in words]
    seen: set[tuple] = set()
    is_rep = []
    for k in range(len(norm)):
        if k < 2:
            is_rep.append(False)
            continue
        g = tuple(norm[k - 2:k + 1])
        is_rep.append(g in seen)
        seen.add(g)
    starts = np.array([i for i, _ in words], int)
    rep = np.array(is_rep, bool)
    rows = []
    for sp in spans:
        a, b = sp["a"], min(sp["b"], len(pieces))
        if b <= a:
            continue
        sel = (starts >= a) & (starts < b)
        nw = int(sel.sum())
        db = out_db[a:b]
        rows.append({**sp, "b": int(b), "seconds": (b - a) / frame_rate, "words": nw,
                     "words_per_min": nw / ((b - a) / frame_rate / 60.0),
                     "speaking_share": float((db > speak_db).mean()) if db.size else None,
                     "repeated_trigram_share": float(rep[sel].mean()) if nw else None})
    return rows


def minute_spans(n: int, frame_rate: float) -> list[dict]:
    per = int(round(60 * frame_rate))
    return [{"a": m * per, "b": min(n, (m + 1) * per), "kind": f"minute {m + 1}"} for m in range(int(np.ceil(n / per))) if min(n, (m + 1) * per) - m * per >= per // 4]


def mmss(frames: float, frame_rate: float) -> str:
    s = frames / frame_rate
    return f"{int(s // 60)}:{s % 60:04.1f}"
