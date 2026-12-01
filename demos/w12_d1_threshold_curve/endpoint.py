# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W12 demo 1 的算術：靜音門檻式的 endpointing，只用 numpy。

記號照投影片（p20、p25、p27）：
  a_t          一格一個 0／1：這一格有沒有語音（frame t 涵蓋 [tΔ, (t+1)Δ)，判斷在 (t+1)Δ 才有）
  Δ            frame shift = hop ÷ fs 秒
  T_sil        門檻，以格數計；時間是 T_sil·Δ
  規則          a 連續 T_sil 格是 0 就開口（p20）
  IPU          同一個人連續有聲音的一段；pause = 兩個 IPU 之間的沉默
  P_cut(T)     句中的停頓被這條規則開口的比例
  S_pause(d)   停頓長度的存活函數：長度 ≥ d 的停頓佔多少

同一份切分上，P_cut 用「規則逐格跑一遍」數，S_pause 用「把停頓的長度排一排」數，兩條路各算各的。
"""
from __future__ import annotations

import numpy as np


def runs(a) -> list[tuple[int, int]]:
    """a 裡每一段連續的 True → (起, 訖)，訖不含。"""
    a = np.asarray(a, dtype=bool)
    if a.size == 0:
        return []
    d = np.diff(np.concatenate([[0], a.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def frames_for(T_ms: float, hop: int, fs: int) -> int:
    """T_sil：靜音要連續幾格，時間才不短於 T_ms（整數運算，無條件進位）。"""
    num, den = int(round(T_ms * fs)), hop * 1000
    return max(1, -(-num // den))


def rule(a, n: int, start: int = 0) -> list[int]:
    """p20 的規則，逐格、因果地跑：語音出現過之後，連續 n 格沒有語音就開口一次。
    回傳每一次開口的格（開口的時刻 = 回傳值 × Δ）。同一段沉默只開口一次。"""
    fires, heard, c = [], False, 0
    for i in range(start, len(a)):
        if a[i]:
            heard, c = True, 0
        elif heard:
            c += 1
            if c == n:
                fires.append(i + 1)
    return fires


def activity_from_segments(segs, n: int, hop: int, fs: int) -> np.ndarray:
    """手標的 (起, 訖) 秒 → 逐格的 0／1（邊界取最近的一格）。"""
    a = np.zeros(n, dtype=bool)
    for s, e in segs:
        i, j = int(round(s * fs / hop)), int(round(e * fs / hop))
        a[max(i, 0):min(max(j, i + 1), n)] = True
    return a


def turn(a, hop: int, fs: int, hand_start: float, hand_end: float, min_pause_ms: float, lead_s: float = 0.25) -> dict | None:
    """把逐格的 a 切成這一輪的 IPU 與句中停頓。

    哪幾段屬於這一輪由手標的起訖決定（開始得比手標的句尾早、結束得比手標的起點晚）；
    每一段的邊界則是 a 自己的。短於 min_pause_ms 的空隙不算停頓（併進前後的 IPU）。"""
    sec = hop / fs
    mine = [r for r in runs(a) if r[0] * sec < hand_end and r[1] * sec > hand_start - lead_s]
    if not mine:
        return None
    kmin = frames_for(min_pause_ms, hop, fs)
    ipu = [list(mine[0])]
    for s, e in mine[1:]:
        if s - ipu[-1][1] < kmin:
            ipu[-1][1] = e
        else:
            ipu.append([s, e])
    pauses = [(ipu[i][1], ipu[i + 1][0]) for i in range(len(ipu) - 1)]
    return {"ipu": [tuple(r) for r in ipu], "pauses": pauses, "start": ipu[0][0], "end": ipu[-1][1]}


def apply_rule(a, tr: dict, n: int) -> dict:
    """在一句話上跑一次規則。回傳：哪幾個停頓被開口、開口的格、句尾之後那一次開口的格。
    錄音在規則開口之前就結束時，假設沉默繼續（extrapolated = True）。"""
    a = np.asarray(a, dtype=bool)
    fires = rule(a, n, tr["start"])
    cut = [k for k, (p0, p1) in enumerate(tr["pauses"]) if any(p0 < f <= p1 for f in fires)]
    after = [f for f in fires if f > tr["end"]]
    extrapolated = not after
    if extrapolated:
        last = runs(a)[-1][1]
        after = [max(last, tr["end"]) + n]
    return {"cut": cut, "fires": [f for f in fires if f <= tr["end"]], "end_fire": after[0], "extrapolated": extrapolated}


def survival(durations_ms, T_ms) -> np.ndarray:
    """S_pause：長度 ≥ T 的停頓佔多少。把長度排一排來數，不經過 rule()。"""
    d = np.sort(np.asarray(durations_ms, dtype=float))
    T = np.atleast_1d(np.asarray(T_ms, dtype=float))
    if d.size == 0:
        return np.full(T.shape, np.nan)
    return (d.size - np.searchsorted(d, T, side="left")) / d.size


def cut_at_least_once(S: float, n_pause: int) -> float:
    """p27：一輪有 n_pause 次停頓、各次獨立時，至少被開口一次的機率。"""
    return 1.0 - (1.0 - S) ** n_pause
