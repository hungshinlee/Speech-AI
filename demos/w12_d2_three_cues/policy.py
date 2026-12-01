# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W12 demo 2 的算術，只用 numpy 與標準函式庫。

三件事：
  1. 字的時間：手打的逐字稿（一段語音一段字）配上手標的語音邊界 → 每一個單位（華語、台語一個字；英語一個詞）大約在什麼時候說完。
     每一段的最後一個單位結束在手標的邊界上（這是量的）；段內其餘的單位等距分配（這是內插，不是對齊）。
  2. 辨識器的 partial 對逐字稿：字元（或詞）層級的對齊，數「逐字稿裡沒有的」單位。
  3. 把一個「讀者」放回 Demo 1 的平面：沉默滿 T_short 時問它一次，機率 ≥ θ 就開口，否則等到 T_long。

記號照 Demo 1 的 endpoint.py：a_t、Δ、T_sil、IPU、pause。
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

PUNCT = set("，。？！、；：「」『』（）…—～·,.?!;:\"()[]{}<>~-–")


def is_cjk(c: str) -> bool:
    return "㐀" <= c <= "鿿" or "豈" <= c <= "﫿" or "\U00020000" <= c <= "\U0002ffff"


def to_units(text: str) -> list[str]:
    """文字 → 單位：漢字一個字一個單位；拉丁字母與數字連在一起算一個詞（小寫）；標點與空白丟掉。撇號留在詞裡。"""
    out, word = [], ""
    for c in unicodedata.normalize("NFKC", text):
        if is_cjk(c):
            if word:
                out.append(word)
                word = ""
            out.append(c)
        elif c.isalnum() or (c in "'’" and word):
            word += "'" if c == "’" else c.lower()
        else:
            if word:
                out.append(word)
                word = ""
    if word:
        out.append(word)
    return [u.strip("'") for u in out if u.strip("'")]


def join_units(units: list[str]) -> str:
    """單位 → 給語言模型讀的字串：漢字之間不加空白，詞與詞之間、詞與漢字之間加一個。"""
    s = ""
    for u in units:
        if s and not (is_cjk(u[0]) and is_cjk(s[-1])):
            s += " "
        s += u
    return s


def unit_times(ipu_text: list[str], segs: list[list[float]]) -> list[dict]:
    """每一段語音的字 + 那一段手標的 (起, 訖) → [{u, t, ipu, exact}]；t 是這個單位說完的時刻。"""
    if len(ipu_text) != len(segs):
        raise ValueError(f"{len(ipu_text)} 段字對 {len(segs)} 段語音")
    out = []
    for k, (txt, (s, e)) in enumerate(zip(ipu_text, segs)):
        us = to_units(txt)
        for j, u in enumerate(us):
            out.append({"u": u, "t": round(float(s + (j + 1) * (e - s) / len(us)), 3), "ipu": k, "exact": j == len(us) - 1})
    return out


def prefix_at(units: list[dict], t: float, eps: float = 1e-6) -> list[str]:
    return [u["u"] for u in units if u["t"] <= t + eps]


def align(hyp: list[str], ref: list[str]) -> dict:
    """hyp 對 ref 的某一個前綴（ref 後面還沒辨識到的部分不算錯）的最小編輯距離。
    回傳 ins（hyp 多出來、ref 裡沒有的單位）、sub（對不上的）、ref_used（對到 ref 的第幾個單位為止）。
    demo.py 給的 ref 是「到這個 partial 的聲音為止已經說出口的字」（加一點寬限），所以 ins 是那時還沒有人說的字。"""
    n, m = len(hyp), len(ref)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (hyp[i - 1] != ref[j - 1]))
    j = int(m - np.argmin(D[n, ::-1])) if n else 0      # 一樣近時取長的前綴：對不上的字算「換」，不算「多」
    used, i, ins, sub, dele = j, n, [], [], 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (hyp[i - 1] != ref[j - 1]):
            if hyp[i - 1] != ref[j - 1]:
                sub.append((ref[j - 1], hyp[i - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ins.append(hyp[i - 1])
            i -= 1
        else:
            dele += 1
            j -= 1
    return {"ins": ins[::-1], "sub": sub[::-1], "del": dele, "ref_used": used, "dist": int(D[n, used])}


def frames_for(T_ms: float, hop: int, fs: int) -> int:
    num, den = int(round(T_ms * fs)), hop * 1000
    return max(1, -(-num // den))


def decide(pause_frames: list[int], q: list, end_offset_ms: float, theta: float, n_short: int, n_long: int, hop_ms: float) -> dict:
    """一句話、一個讀者、一個門檻 θ。

    pause_frames  這一句每一個句中停頓的長度（格；Demo 1 用 VAD 切出來的那一批）
    q             每一個停頓各一個機率，最後再加句尾的一個（len = 停頓數 + 1）。沉默滿 n_short 格時問的；
                  停頓比 n_short 短（還沒問，使用者就接下去了）的那一格是 None。讀者那時還沒有東西可以給（辨識器還沒吐字）也是 None
    end_offset_ms VAD 報的最後一段結束 − 手標的句尾
    規則：沉默滿 n_short 格時，機率 ≥ θ 就開口；否則等到 n_long 格。停頓的長度等於門檻時算被開口（同 Demo 1）。
    """
    cut, yes_at_pause, asked = [], 0, 0
    for k, L in enumerate(pause_frames):
        if L < n_short:
            continue
        asked += 1
        said_yes = q[k] is not None and q[k] >= theta
        yes_at_pause += said_yes
        if said_yes or L >= n_long:
            cut.append(k)
    p_end = q[len(pause_frames)]
    yes_at_end = p_end is not None and p_end >= theta
    wait = (n_short if yes_at_end else n_long) * hop_ms + end_offset_ms
    return {"cut": cut, "asked": asked, "yes_at_pause": int(yes_at_pause), "yes_at_end": bool(yes_at_end), "wait_ms": float(wait)}


def operating_point(rows: list[dict], theta: float, n_short: int, n_long: int, hop_ms: float) -> dict:
    """rows：每一句 {pause_frames, q, end_offset_ms}。回傳 Demo 1 平面上的一個點與它的組成。"""
    r = [decide(x["pause_frames"], x["q"], x["end_offset_ms"], theta, n_short, n_long, hop_ms) for x in rows]
    pauses = sum(len(x["pause_frames"]) for x in rows)
    cut = sum(len(d["cut"]) for d in r)
    return {"theta": float(theta), "pauses": pauses, "cut_pauses": cut, "P_cut": cut / pauses if pauses else None,
            "asked": sum(d["asked"] for d in r), "yes_at_pause": sum(d["yes_at_pause"] for d in r),
            "sentences": len(rows), "yes_at_end": sum(d["yes_at_end"] for d in r),
            "cut_sentences": sum(1 for d in r if d["cut"]),
            "wait_ms_mean": float(np.mean([d["wait_ms"] for d in r])) if r else None}


def theta_grid(rows: list[dict]) -> list[float]:
    """要掃的 θ：0（一律開口）、每一個出現過的機率、以及比 1 大一點（一律等到 T_long）。"""
    vals = sorted({float(v) for x in rows for v in x["q"] if v is not None})
    return [0.0] + [v for v in vals if v > 0.0] + [1.0 + 1e-9]


def at_or_before(t: list[float], v: list, when: float, eps: float = 1e-6):
    """逐格的讀數在 when 這個時刻「已經有的最新一格」；還沒有就 None。"""
    k = int(np.searchsorted(np.asarray(t, dtype=float), when + eps, side="right")) - 1
    return None if k < 0 else v[k]
