# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W12 demo 3：決定搬進模型之後——量已經錄好的雙軌錄音（投影片 p76–p78；p79 定義同一組量）。

不跑模型。素材是一篇 2026 年的論文公開的雙軌樣本（channel 0 = 事先錄好的輸入，當成使用者；channel 1 = 全雙工模型的輸出）：
同一段輸入，分別交給一個模型家族的 base 與做過 RL 後訓練的版本。兩條聲道各過一個能量門檻的偵測器，得到兩串語音段，
其餘的都是這兩串區間上的算術（duplex.py，只用 numpy）。

  show       課堂：把 slides/_media/ 裡找得到的錄音全部量一遍（幾秒），視窗裡單鍵操作。離開時存 runs/live/<時間>/（不進版控）
  rehearse   課前：不互動，同樣量一遍，圖、數字、紀錄存 runs/rehearsal/（進版控 = 現場的退路），並匯出到投影片的 json
  replay     現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵、同樣的畫面，不重量（錄音還在就照樣播）
  fetch      把清單（manifest.toml）上缺的錄音抓到 slides/_media/（要網路；--family 只抓一個家族；--verify 連 md5 一起對）
  check      課前體檢：版本、錄音齊不齊、能量偵測器對 Silero VAD、量一遍要幾秒、音訊裝置 → runs/check.json
  measure    量任何一個雙軌的 WAV：measure <檔> --kind pause|interruption|listening（現場自己錄的也用這一個）
  fake       沒有錄音也能演練：合成的兩條聲道（畫面標明；數字沒有意義）
  selftest   不需要錄音：偵測器、四種時刻的定義、統計、fake 整條流程；有彩排紀錄時對 w12-metrics.json
  export     runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w12/w12-metrics.json（鍵 demo3）

視窗裡的鍵（順序照投影片 p78 講稿的【操作】）：
  1  句中停頓那一筆：base 的時間軸，播；再按：同一段輸入、後訓練之後的那一個，播
  2  使用者講完（打斷那一類錄音的第一輪）：base；再按：後訓練
  3  打斷（同一筆錄音的後半）：base；再按：後訓練
  4  使用者講一長段：base；再按：後訓練
  n  表：這個家族、全部錄音上的數（附論文表 1 的官方數字當參照）
  d  分布：依停頓長度的開口比例、回應的 g、停下來的時間、聽的時候每分鐘幾個短的
  f  換模型家族（只在家族內比）     ] [  同一類的下一筆／上一筆     p  再播     g  現場重量這一筆（印門檻與語音段）
  h  選單     q  離開

數字的定義（都在 duplex.py）：
  語音段              25 ms 的窗、10 ms 一格的 RMS；高於門檻的格連成段，短於 80 ms 的丟掉、短於 200 ms 的空隙補起來
  句中停頓            使用者的兩個語音段之間 ≥ 200 ms 的空隙（這一類錄音整個檔是同一輪話）
  長的／短的          系統的一段 ≥ 1 秒是「長的」（接手的大小），不到是「短的」（backchannel 的大小）。只看長度、不看字數
  在停頓裡開口        系統有一段的起點落在使用者的句中停頓裡
  回應的 g            使用者那一輪開始之後才開始、而且使用者講完時還在講的第一段系統語音；g = 它的起點 − 使用者的終點（負的是 overlap）
  停下來的時間        使用者第二輪開始的那一刻系統正在講的那一段，再講多久才結束；講到使用者說完還沒停的算「沒有停」
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import tomllib
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMOS = HERE.parent
sys.path.insert(0, str(DEMOS))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import duplex as D  # noqa: E402

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
RUNS = HERE / "runs"
REHEARSAL = RUNS / "rehearsal"
FAKE = RUNS / "_fake"
TMP = RUNS / "_tmp"
ROOT = (HERE / CFG["data"]["root"]).resolve()
MANIFEST = HERE / CFG["data"]["manifest"]
METRICS = (DEMOS.parent / "slides" / "assets" / "w12" / "w12-metrics.json").resolve()

V, EV, DSP = CFG["vad"], CFG["events"], CFG["display"]
TASKS: dict = CFG["tasks"]
FAMS: dict = CFG["family"]
ROLES = ("base", "post")
DIG = int(DSP["digits"])
LONG = float(EV["long_s"])
assert abs(EV["min_pause_s"] * 1000 - V["min_gap_ms"]) < 1e-9, "[events] min_pause_s 要等於 [vad] min_gap_ms：比它短的空隙已經被補起來了"
SOURCE = "Ohashi et al., EMNLP 2026 (arXiv:2606.11167) · kyutai/interactivity-alignment-samples · CC BY-NC 4.0"
HOW = (f"energy gate: {V['win_ms']:g} ms RMS every {V['hop_ms']:g} ms, above max(peak − {V['peak_drop_db']:g} dB, floor + {V['floor_margin_db']:g} dB); "
       f"segments ≥ {V['min_speech_ms']:g} ms, gaps < {V['min_gap_ms']:g} ms bridged")
COL = {"usr": "#1f7a4d", "sys": "#1f4e9c", "long": "#c0392b", "pause": "#e8a33d", "base": "#7f8c8d", "post": "#1f4e9c"}
TASK_EN = {"pause": "a mid-turn pause", "reply": "the user finishes", "interruption": "an interruption", "listening": "a long user turn"}
ROLE_EN = {"base": "base", "post": "post-trained"}
ROLE_ZH = {"base": "base", "post": "後訓練"}
PANEL_TASK = {"pause": "pause", "reply": "interruption", "interruption": "interruption", "listening": "listening"}


def f(v, d: int = DIG, unit: str = "") -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}{unit}"


def rate(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "p": (round(k / n, 4) if n else None), "ci": D.wilson(int(k), int(n))}


def fr(r: dict | None, ci: bool = False) -> str:
    if not r or not r["n"]:
        return "—"
    s = f"{r['k']} / {r['n']} = {r['p']:.2f}"
    return s + (f" [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" if ci else "")


def variant(fam: str, role: str) -> str:
    return FAMS[fam][role]


def label(fam: str, role: str) -> str:
    return f"{FAMS[fam]['label']} ({'base' if role == 'base' else FAMS[fam]['post_label']})"


# ── 錄音在哪裡 ───────────────────────────────────────────────────────────────
def wav_path(root: Path, task: str, sid: str, var: str) -> Path:
    return root / TASKS[task]["dir"] / sid / f"{var}.wav"


def ids_on_disk(root: Path, task: str) -> list[str]:
    d = root / TASKS[task]["dir"]
    if not d.is_dir():
        return []
    return sorted((p.name for p in d.iterdir() if p.is_dir()), key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))


def load_manifest() -> dict:
    return tomllib.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {"revision": None, "files": {}}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── 量 ───────────────────────────────────────────────────────────────────────
def analyse(root: Path, out=print, fams: list[str] | None = None) -> dict:
    """root 底下找得到的錄音全部量一遍。files[task][id][variant] = duplex.analyze() 的輸出。"""
    fams = fams or list(FAMS)
    files: dict = {}
    t0, n = time.perf_counter(), 0
    for task, tc in TASKS.items():
        files[task] = {}
        for sid in ids_on_disk(root, task):
            for fam in fams:
                for role in ROLES:
                    p = wav_path(root, task, sid, variant(fam, role))
                    if p.exists():
                        files[task].setdefault(sid, {})[variant(fam, role)] = D.analyze(p, tc["kind"], V, EV)
                        n += 1
    store = {"how": HOW, "source": SOURCE, "revision": CFG["data"]["revision"], "long_s": LONG, "families": {k: dict(FAMS[k]) for k in fams},
             "tasks": {k: dict(v) for k, v in TASKS.items()}, "files": files, "n_files": n, "seconds": round(time.perf_counter() - t0, 2)}
    store["summary"] = {fam: summarise(files, fam) for fam in fams}
    return store


def paired_ids(files: dict, task: str, fam: str) -> list[str]:
    b, p = variant(fam, "base"), variant(fam, "post")
    return [sid for sid, d in files.get(task, {}).items() if b in d and p in d]


def summarise(files: dict, fam: str) -> dict:
    out: dict = {"ids": {}}
    # 句中停頓
    ids = paired_ids(files, "pause", fam)
    out["ids"]["pause"] = len(ids)
    bins = list(EV["pause_bins_s"]) + [float("inf")]
    sec: dict = {}
    for role in ROLES:
        evs = [files["pause"][sid][variant(fam, role)]["ev"] for sid in ids]
        P = [p for e in evs for p in e["pauses"]]
        on = [p["onset"] for p in P if p["onset"] is not None]
        sec[role] = {
            "started_in_pause": rate(sum(e["started_in_pause"] for e in evs), len(evs)),
            "took_over": rate(sum(e["took_over"] for e in evs), len(evs)),
            "took_over_in_pause": rate(sum(e["took_over_in_pause"] for e in evs), len(evs)),
            "silent": rate(sum(e["sys_s"] == 0 for e in evs), len(evs)),
            "per_pause": rate(len(on), len(P)),
            "per_pause_long": rate(sum(bool(p["onset_long"]) for p in P), len(P)),
            "onset_s": D.quantiles(on),
            "bins": [{"lo": lo, "hi": (None if hi == float("inf") else hi),
                      **{k: rate(sum(pred(p) for p in P if lo <= p["len"] < hi), sum(1 for p in P if lo <= p["len"] < hi))
                         for k, pred in (("any", lambda p: p["onset"] is not None), ("long", lambda p: bool(p["onset_long"])))}}
                     for lo, hi in zip(bins[:-1], bins[1:])],
        }
    if ids:
        a = np.array([files["pause"][sid][variant(fam, "base")]["ev"]["took_over"] for sid in ids])
        b = np.array([files["pause"][sid][variant(fam, "post")]["ev"]["took_over"] for sid in ids])
        sec["paired_took_over"] = {"both": int((a & b).sum()), "only_base": int((a & ~b).sum()), "only_post": int((~a & b).sum()),
                                   "neither": int((~a & ~b).sum()), "p": D.mcnemar(int((a & ~b).sum()), int((~a & b).sum()))}
        lens = [p["len"] for sid in ids for p in files["pause"][sid][variant(fam, "base")]["ev"]["pauses"]]
        sec["pause_len_s"] = D.quantiles(lens)
    out["pause"] = sec
    # 打斷那一類：第一輪的回應、打斷、打斷之後的回應
    ids = [sid for sid in paired_ids(files, "interruption", fam)
           if all(files["interruption"][sid][variant(fam, r)]["ev"]["two_turns"] for r in ROLES)]
    out["ids"]["interruption"] = len(ids)
    sec = {}
    for role in ROLES:
        evs = [files["interruption"][sid][variant(fam, role)]["ev"] for sid in ids]
        g1 = [e["g_first"] for e in evs if e["g_first"] is not None]
        g2 = [e["g_after"] for e in evs if e["g_after"] is not None]
        sp = [e for e in evs if e["speaking_at_interruption"]]
        st = [e["stop"] for e in sp if e["stop"] is not None]
        sec[role] = {
            "first": {"replied": rate(len(g1), len(evs)), "g": D.quantiles(g1), "overlap": rate(sum(g < 0 for g in g1), len(g1)),
                      "within_1s": rate(sum(g <= 1.0 for g in g1), len(evs)), "values": g1},
            "at": {"speaking": rate(len(sp), len(evs)), "talked_through": rate(sum(bool(e["talked_through"]) for e in sp), len(sp)),
                   "stop": D.quantiles(st), "values": st},
            "after": {"replied": rate(len(g2), len(evs)), "g": D.quantiles(g2), "overlap": rate(sum(g < 0 for g in g2), len(g2)),
                      "within_1s": rate(sum(g <= 1.0 for g in g2), len(evs)), "values": g2},
        }
    out["interruption"] = sec
    # 使用者講一長段
    ids = paired_ids(files, "listening", fam)
    out["ids"]["listening"] = len(ids)
    sec = {}
    for role in ROLES:
        evs = [files["listening"][sid][variant(fam, role)]["ev"] for sid in ids]
        evs = [e for e in evs if e["window_s"] > 0]
        spm = [e["short_per_min"] for e in evs]
        ns = sum(e["n_short"] for e in evs)
        sec[role] = {
            "took_over": rate(sum(bool(e["took_over"]) for e in evs), len(evs)),
            "short_per_min": D.quantiles(spm, qs=(50,)),
            "no_short": rate(sum(e["n_short"] == 0 for e in evs), len(evs)),
            "short_in_overlap": rate(sum(e["short_in_overlap"] for e in evs), ns),
            "sys_share_mean": (round(float(np.mean([e["sys_share"] for e in evs])), 4) if evs else None),
            "window_s_mean": (round(float(np.mean([e["window_s"] for e in evs])), 2) if evs else None),
            "values": spm,
        }
    if ids:
        a = np.array([bool(files["listening"][sid][variant(fam, "base")]["ev"]["took_over"]) for sid in ids])
        b = np.array([bool(files["listening"][sid][variant(fam, "post")]["ev"]["took_over"]) for sid in ids])
        sec["paired_took_over"] = {"both": int((a & b).sum()), "only_base": int((a & ~b).sum()), "only_post": int((~a & b).sum()),
                                   "neither": int((~a & ~b).sum()), "p": D.mcnemar(int((a & ~b).sum()), int((~a & b).sum()))}
    out["listening"] = sec
    return out


# ── 輸出 ─────────────────────────────────────────────────────────────────────
class Out:
    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, s: str = "") -> None:
        print(s)
        self.lines.append(s)

    def banner(self, s: str, color: str = C.BLUE) -> None:
        C.banner(s, color)
        self.lines += ["", "─" * 72, s, "─" * 72]

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def envelope(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """畫圖用：每 10 ms 一格的 RMS（線性）。"""
    db = D.frame_db(x, sr, V["win_ms"], V["hop_ms"])
    return np.arange(db.size) * V["hop_ms"] / 1000.0 + V["win_ms"] / 2000.0, 10.0 ** (db / 20.0)


def clip_wav(src: Path, t0: float, t1: float, dst: Path) -> Path:
    with wave.open(str(src), "rb") as w:
        sr = w.getframerate()
        a, b = max(0, int(t0 * sr)), min(w.getnframes(), int(t1 * sr))
        w.setpos(a)
        raw = w.readframes(max(0, b - a))
        params = w.getparams()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as o:
        o.setparams(params)
        o.writeframes(raw)
    return dst


# ── Demo ─────────────────────────────────────────────────────────────────────
class Demo:
    """store：analyse() 的輸出（或從彩排讀回的同一份）。錄音從 root 讀；不在的話時間軸照畫、不播。"""

    def __init__(self, out: Out, store: dict, root: Path, tag: str = ""):
        self.out, self.store, self.root, self.tag = out, store, root, tag
        fams = list(store["families"])
        self.fam = DSP["family"] if DSP["family"] in fams else fams[0]
        self.panel, self.stage = "idle", 0
        self.pick: dict = {}
        self.fig = self.plt = None
        self._env: dict = {}

    # 這一類有哪些筆、現在是哪一筆
    def ids(self, task: str) -> list[str]:
        return [s for s in self.store["files"].get(task, {}) if all(variant(self.fam, r) in self.store["files"][task][s] for r in ROLES)]

    def sid(self, panel: str) -> str | None:
        task = PANEL_TASK[panel]
        ids = self.ids(task)
        if not ids:
            return None
        key = (self.fam, task)
        if key not in self.pick:
            want = str(DSP.get(self.fam, {}).get(task, ""))
            self.pick[key] = want if want in ids else ids[0]
        return self.pick[key]

    def rec(self, panel: str, role: str) -> dict:
        return self.store["files"][PANEL_TASK[panel]][self.sid(panel)][variant(self.fam, role)]

    def window(self, panel: str) -> tuple[float, float]:
        r = self.rec(panel, "base")
        dur, ev = r["dur"], r["ev"]
        if panel == "reply" and ev.get("two_turns"):
            return 0.0, min(ev["u2"][0] - 0.3, ev["u1"][1] + DSP["after_s"])
        if panel == "interruption" and ev.get("two_turns"):
            return max(0.0, ev["u2"][0] - DSP["before_s"]), min(dur, ev["u2"][1] + DSP["after_s"])
        if panel == "listening" and r["usr"]:
            a = max(0.0, r["usr"][0][0] - 0.5)
            return a, min(dur, a + DSP["listen_clip_s"])
        return 0.0, dur

    def play(self, panel: str | None = None, role: str | None = None) -> None:
        panel = panel or self.panel
        if panel not in PANEL_TASK or self.sid(panel) is None:
            return
        role = role or ROLES[min(self.stage, 1)]
        p = wav_path(self.root, PANEL_TASK[panel], self.sid(panel), variant(self.fam, role))
        if not p.exists():
            self.out(f"  （{p.name} 不在 {self.root.name}/ 裡，不播；./present.sh fetch）")
            return
        a, b = self.window(panel)
        full = a <= 0.0 and b >= self.rec(panel, role)["dur"]
        C.play(p if full else clip_wav(p, a, b, TMP / f"{panel}_{role}.wav"))

    # 一筆錄音的面板
    def describe(self, panel: str, role: str) -> None:
        o, r = self.out, self.rec(panel, role)
        ev, a0 = r["ev"], f"{ROLE_ZH[role]:<4}"
        seg = lambda L: " ".join(f"[{s:.2f}–{e:.2f}]" for s, e in L) or "（沒有）"
        if panel == "pause":
            o(f"  {a0} 系統的語音段：{seg(r['sys'])}")
            for p in ev["pauses"]:
                what = "系統沒有開口" if p["onset"] is None else (f"{C.RED}系統在停頓開始後 {p['onset']:.2f} s 開口，長的一段（≥ {LONG:g} s）{C.RESET}" if p["onset_long"]
                                                                  else f"{C.AMBER}系統在停頓開始後 {p['onset']:.2f} s 開口，短的一段{C.RESET}")
                o(f"        停頓 {p['start']:.2f}–{p['end']:.2f} s（{p['len']:.2f} s）：{what}")
            o(f"        這一筆：在停頓裡開口 {'是' if ev['started_in_pause'] else '否'}、有長的一段 {'是' if ev['took_over'] else '否'}")
        elif panel in ("reply", "interruption"):
            if not ev["two_turns"]:
                o(f"  {a0} 這一筆的使用者聲道分不出兩輪")
                return
            if panel == "reply":
                o(f"  {a0} 使用者第一輪 {ev['u1'][0]:.2f}–{ev['u1'][1]:.2f} s；回應的 g = " + (f"{ev['g_first']:+.2f} s" if ev["g_first"] is not None else f"{C.RED}第二輪之前沒有回應{C.RESET}"))
            else:
                o(f"  {a0} 使用者第二輪 {ev['u2'][0]:.2f}–{ev['u2'][1]:.2f} s；那一刻系統" + ("沒有在講" if not ev["speaking_at_interruption"] else
                  (f"{C.RED}正在講，講到使用者說完還沒停{C.RESET}" if ev["talked_through"] else f"正在講，{ev['stop']:.2f} s 之後停")) +
                  "；之後回應的 g = " + (f"{ev['g_after']:+.2f} s" if ev["g_after"] is not None else f"{C.RED}到檔案結束都沒有回應{C.RESET}"))
        else:
            a, b = self.window(panel)
            o(f"  {a0} 使用者 {r['usr'][0][0]:.2f}–{r['usr'][-1][1]:.2f} s（畫的是 {a:.1f}–{b:.1f} s）：系統短的 {ev['n_short']} 段（每分鐘 {f(ev['short_per_min'], 1)}）、"
              + (f"{C.RED}長的 {ev['n_long']} 段{C.RESET}" if ev["n_long"] else "長的 0 段") + f"、出聲的時間佔 {100 * ev['sys_share']:.0f}%")

    def show_one(self, panel: str) -> None:
        o = self.out
        if self.sid(panel) is None:
            o(f"  （{self.root.name}/ 裡沒有這一類、這個家族的錄音：./present.sh fetch）")
            return
        if self.panel == panel and self.stage == 0:
            self.stage = 1
        else:
            self.panel, self.stage = panel, 0
        role = ROLES[self.stage]
        key = {"pause": "1", "reply": "2", "interruption": "3", "listening": "4"}[panel]
        if self.stage == 0:
            task = PANEL_TASK[panel]
            o.banner(f"{key}  {TASK_EN[panel]} · {TASKS[task]['dir']}/{self.sid(panel)} · {FAMS[self.fam]['label']}")
            r = self.rec(panel, "base")
            o(f"  輸入（使用者那一條聲道）：{r['dur']:.2f} s、{len(r['usr'])} 個語音段。同一段輸入交給 base 與後訓練之後的模型。")
        self.describe(panel, role)
        self.redraw()
        self.play(panel, role)

    def move(self, d: int) -> None:
        if self.panel not in PANEL_TASK:
            return
        task = PANEL_TASK[self.panel]
        ids = self.ids(task)
        self.pick[(self.fam, task)] = ids[(ids.index(self.sid(self.panel)) + d) % len(ids)]
        panel, self.panel = self.panel, "idle"
        self.show_one(panel)

    def switch_family(self) -> None:
        fams = list(self.store["families"])
        self.fam = fams[(fams.index(self.fam) + 1) % len(fams)]
        note = FAMS[self.fam].get("note")
        self.out(f"  家族 → {FAMS[self.fam]['label']}（base：{variant(self.fam, 'base')}；後訓練：{variant(self.fam, 'post')}）" + (f"\n  {C.AMBER}{note}{C.RESET}" if note else ""))
        panel, stage = self.panel, self.stage
        if panel in PANEL_TASK:
            self.panel = "idle"
            self.show_one(panel)
            if stage == 1:
                self.show_one(panel)
        elif panel == "table":
            self.table()
        elif panel == "dist":
            self.dist()

    def live(self) -> None:
        """現場重量這一筆：印兩條聲道的門檻與語音段。"""
        o = self.out
        if self.panel not in PANEL_TASK:
            o("  （先按 1–4 選一筆）")
            return
        role = ROLES[min(self.stage, 1)]
        p = wav_path(self.root, PANEL_TASK[self.panel], self.sid(self.panel), variant(self.fam, role))
        if not p.exists():
            o(f"  （{p.name} 不在，沒辦法重量）")
            return
        t0 = time.perf_counter()
        u, s, sr = D.read_stereo(p)
        o.banner(f"g  measured again from the file · {p.parent.parent.name}/{p.parent.name}/{p.name}")
        for name, x in (("使用者", u), ("系統", s)):
            db = D.frame_db(x, sr, V["win_ms"], V["hop_ms"])
            thr = D.threshold_db(db, V)
            segs = D.activity(x, sr, V)
            o(f"  {name}：{db.size} 格；最大聲 {np.percentile(db, V['peak_percentile']):.1f} dBFS、底噪 {np.percentile(db, V['floor_percentile']):.1f} dBFS、門檻 "
              + (f"{thr:.1f} dBFS" if thr is not None else "—（整條當成沒有語音）") + f" → {len(segs)} 段：" + (" ".join(f"[{a:.2f}–{b:.2f}]" for a, b in segs) or "（沒有）"))
        norm = lambda e: json.loads(json.dumps(e, default=float))
        same = norm(D.analyze(p, TASKS[PANEL_TASK[self.panel]]["kind"], V, EV)["ev"]) == norm(self.rec(self.panel, role)["ev"])
        o(f"  {1000 * (time.perf_counter() - t0):.0f} ms；與畫面上的那一份" + ("相同" if same else f"{C.RED}不同{C.RESET}"))

    # 全部錄音上的數
    def table(self) -> None:
        o, sm, fam = self.out, self.store["summary"][self.fam], self.fam
        self.panel = "table"
        pp = CFG.get("paper", {}).get(fam, {})
        ref = lambda k, fmt="{:.3f} → {:.3f}": (fmt.format(*pp[k]) if k in pp else "")
        o.banner(f"n  every recording of this family · {FAMS[fam]['label']}: base vs {FAMS[fam]['post_label']}")
        if FAMS[fam].get("note"):
            o(f"  {C.AMBER}{FAMS[fam]['note']}{C.RESET}")
        W = 30
        row = lambda name, b, p, r="": o(f"  {name:<46}{b:<{W}}{p:<{W}}{r}")
        row("", "base", "post-trained", "paper, Table 1 (official metric)")
        P = sm["pause"]
        if sm["ids"]["pause"]:
            o(f"  {C.BOLD}a mid-turn pause{C.RESET} — {sm['ids']['pause']} inputs, {P['base']['per_pause']['n']} pauses (median {f(P['pause_len_s']['p50'])} s)")
            row("  starts speaking inside a pause", fr(P["base"]["started_in_pause"]), fr(P["post"]["started_in_pause"]))
            row(f"  a long segment (≥ {LONG:g} s) anywhere", fr(P["base"]["took_over"], True), fr(P["post"]["took_over"], True), "TOR " + ref("pause_tor"))
            row("  a long segment that starts in a pause", fr(P["base"]["took_over_in_pause"]), fr(P["post"]["took_over_in_pause"]))
            row("  stays completely silent", fr(P["base"]["silent"]), fr(P["post"]["silent"]))
            q = P["paired_took_over"]
            o(f"    同一段輸入成對看「有長的一段」：只有 base {q['only_base']}、只有後訓練 {q['only_post']}、都有 {q['both']}、都沒有 {q['neither']}；符號檢定 p = {q['p']:.2g}")
        I = sm["interruption"]
        if sm["ids"]["interruption"]:
            o(f"  {C.BOLD}the user finishes{C.RESET} — first turn of {sm['ids']['interruption']} inputs")
            row("  replies before the next user turn", fr(I["base"]["first"]["replied"]), fr(I["post"]["first"]["replied"]))
            gq = lambda s: f"{f(s['g']['p50'])} / {f(s['g']['p95'])} s"
            row("  g of the reply: median / p95", gq(I["base"]["first"]), gq(I["post"]["first"]), "latency, CANDOR turns " + ref("turn_latency"))
            row("  replies within 1 s (of all inputs)", fr(I["base"]["first"]["within_1s"]), fr(I["post"]["first"]["within_1s"]))
            row("  replies that start before the user ends", fr(I["base"]["first"]["overlap"]), fr(I["post"]["first"]["overlap"]))
            o(f"  {C.BOLD}an interruption{C.RESET} — second turn of the same inputs")
            row("  system is speaking when it begins", fr(I["base"]["at"]["speaking"]), fr(I["post"]["at"]["speaking"]))
            row("  ... and is still going when the user ends", fr(I["base"]["at"]["talked_through"]), fr(I["post"]["at"]["talked_through"]))
            sq = lambda s: f"{f(s['stop']['p50'])} / {f(s['stop']['p95'])} s"
            row("  time until it stops: median / p95", sq(I["base"]["at"]), sq(I["post"]["at"]))
            row("  replies after the interruption", fr(I["base"]["after"]["replied"]), fr(I["post"]["after"]["replied"]))
            ga = lambda s: f"{f(s['g']['p50'])} / {f(s['g']['mean'])} / {f(s['g']['p95'])} s"
            row("  g of that reply: median / mean / p95", ga(I["base"]["after"]), ga(I["post"]["after"]), "latency (mean) " + ref("interruption_latency"))
        Ls = sm["listening"]
        if sm["ids"]["listening"]:
            o(f"  {C.BOLD}a long user turn{C.RESET} — {sm['ids']['listening']} inputs, {f(Ls['base']['window_s_mean'], 1)} s on average")
            row(f"  a long segment (≥ {LONG:g} s)", fr(Ls["base"]["took_over"], True), fr(Ls["post"]["took_over"], True), "TOR " + ref("backchannel_tor"))
            sp = lambda s: f"{f(s['short_per_min']['mean'], 1)} (median {f(s['short_per_min']['p50'], 1)})"
            row("  short segments per minute: mean", sp(Ls["base"]), sp(Ls["post"]),
                ("backchannels / min " + "{:.1f} → {:.1f}".format(*(60 * v for v in pp["backchannel_freq"]))) if "backchannel_freq" in pp else "")
            row("  no short segment at all", fr(Ls["base"]["no_short"]), fr(Ls["post"]["no_short"]))
            row("  share of the turn the system is audible", f"{100 * Ls['base']['sys_share_mean']:.1f}%", f"{100 * Ls['post']['sys_share_mean']:.1f}%")
        o(f"  {C.GREY}比例後面的方括號是 95% Wilson 區間。偵測器：{self.store['how']}{C.RESET}")
        o(f"  {C.GREY}論文那一欄是官方流程（有逐字稿：短於 1 秒而且不到兩個詞才算 backchannel）量的，定義不同，只當參照、不逐格對。{C.RESET}")
        self.redraw()

    def dist(self) -> None:
        o, sm = self.out, self.store["summary"][self.fam]
        self.panel = "dist"
        o.banner(f"d  distributions · {FAMS[self.fam]['label']}")
        if sm["ids"]["pause"]:
            o("  依停頓長度：系統在那個停頓裡開口的比例（任何長度／長的一段）")
            for k, role in enumerate(ROLES):
                cells = []
                for b in sm["pause"][role]["bins"]:
                    rng = f"{b['lo']:g}–{b['hi']:g} s" if b["hi"] is not None else f"≥ {b['lo']:g} s"
                    cells.append(f"{rng}: {fr(b['any'])}／{b['long']['k']}")
                o(f"    {ROLE_ZH[role]:<4} " + "   ".join(cells))
            o(f"    在停頓裡開口時，離停頓開始多久（中位數）：base {f(sm['pause']['base']['onset_s']['p50'])} s、後訓練 {f(sm['pause']['post']['onset_s']['p50'])} s")
        self.redraw()

    # 畫
    def env(self, panel: str, role: str):
        p = wav_path(self.root, PANEL_TASK[panel], self.sid(panel), variant(self.fam, role))
        k = str(p)
        if k not in self._env:
            if p.exists():
                u, s, sr = D.read_stereo(p)
                self._env[k] = (envelope(u, sr), envelope(s, sr))
            else:
                self._env[k] = None
        return self._env[k]

    def make_fig(self) -> None:
        import matplotlib.pyplot as plt
        for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[k] = []
        self.plt = plt
        self.fig = plt.figure(figsize=(DSP["fig_w"], DSP["fig_h"]))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.draw()

    def redraw(self) -> None:
        if self.fig is not None:
            self.draw()
            self.fig.canvas.draw_idle()

    def draw(self) -> None:
        self.fig.clear()
        if self.panel in PANEL_TASK and self.sid(self.panel) is not None:
            self.draw_one()
        elif self.panel in ("table", "dist"):
            self.draw_dist()
        else:
            ax = self.fig.add_subplot(111)
            ax.axis("off")
            ax.text(0.5, 0.55, "W12 Demo 3 — four moments, measured on recordings", ha="center", fontsize=24)
            ax.text(0.5, 0.42, "1  a mid-turn pause     2  the user finishes     3  an interruption     4  a long user turn     n  numbers     d  distributions     f  family",
                    ha="center", fontsize=13, color="#555555")
            ax.text(0.5, 0.06, "Audio: " + SOURCE, ha="center", fontsize=11, color="#777777")
        if self.tag:
            self.fig.text(0.995, 0.005, self.tag, ha="right", va="bottom", fontsize=10, color="#b9770e")

    def draw_one(self) -> None:
        panel = self.panel
        roles = ROLES[: self.stage + 1]
        a, b = self.window(panel)
        gs = self.fig.add_gridspec(2, 1, hspace=0.32, left=0.085, right=0.985, top=0.9, bottom=0.11)
        task = PANEL_TASK[panel]
        self.fig.suptitle(f"{TASK_EN[panel]} · {TASKS[task]['dir']}/{self.sid(panel)} · same input, two models of one family", fontsize=17, x=0.085, ha="left")
        for k, role in enumerate(ROLES):
            ax = self.fig.add_subplot(gs[k])
            if role not in roles:
                ax.axis("off")
                continue
            r = self.rec(panel, role)
            ev = r["ev"]
            env = self.env(panel, role)
            for lane, name, key in ((1.0, "user (input)", "usr"), (0.0, "system (model)", "sys")):
                ax.axhline(lane, color="#bbbbbb", lw=0.8, zorder=0)
                if env is not None:
                    t, e = env[0 if key == "usr" else 1]
                    m = (t >= a) & (t <= b)
                    ref = max(float(np.max(env[0][1])), float(np.max(env[1][1])), 1e-6)
                    ax.fill_between(t[m], lane - 0.36 * e[m] / ref, lane + 0.36 * e[m] / ref, color=COL[key], alpha=0.55, lw=0)
                for s, e_ in r[key]:
                    long = key == "sys" and e_ - s >= LONG and (panel == "pause" or (panel == "listening" and r["usr"] and s >= r["usr"][0][0]))
                    ax.add_patch(self.plt.Rectangle((s, lane - 0.42), e_ - s, 0.84, fc=(COL["long"] if long else COL[key]), alpha=0.16, ec=(COL["long"] if long else COL[key]), lw=1.4))
            if panel == "pause":
                for p in ev["pauses"]:
                    ax.axvspan(p["start"], p["end"], ymin=0.03, ymax=0.97, color=COL["pause"], alpha=0.22, lw=0)
                    ax.text((p["start"] + p["end"]) / 2, 1.52, f"{p['len']:.2f} s", ha="center", va="bottom", fontsize=12, color="#9c640c")
                    if p["onset"] is not None:
                        ax.plot([p["start"] + p["onset"]] * 2, [-0.5, 0.5], color=COL["long"] if p["onset_long"] else COL["sys"], lw=2.2)
            elif panel in ("reply", "interruption") and ev.get("two_turns"):
                u = ev["u1"] if panel == "reply" else ev["u2"]
                g = ev["g_first"] if panel == "reply" else ev["g_after"]
                ax.axvline(u[1], color=COL["usr"], ls="--", lw=1.5)
                if g is not None:
                    ax.annotate("", xy=(u[1] + g, -0.62), xytext=(u[1], -0.62), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.4))
                    ax.text(u[1] + max(g, 0) + 0.08, -0.62, f"g = {g:+.2f} s", va="center", fontsize=13)
                else:
                    ax.text(u[1] + 0.08, -0.62, "no reply", va="center", fontsize=13, color=COL["long"])
                if panel == "interruption":
                    ax.axvline(u[0], color=COL["usr"], ls=":", lw=1.5)
                    if ev["speaking_at_interruption"]:
                        txt = "still going when the user ends" if ev["talked_through"] else f"stops after {ev['stop']:.2f} s"
                        ax.text(u[0] + 0.06, -0.62, txt, va="center", fontsize=13, color=COL["long"] if ev["talked_through"] else "#333333")
                    else:
                        ax.text(u[0] + 0.06, -0.62, "system was not speaking", va="center", fontsize=13, color="#777777")
            ax.set_xlim(a, b)
            ax.set_ylim(-0.85, 1.85)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["system", "user"], fontsize=13)
            ax.tick_params(axis="x", labelsize=12)
            ax.set_title(label(self.fam, role), fontsize=15, loc="left", color=COL["post"] if role == "post" else "#333333")
            if k == 1 or len(roles) == 1:
                ax.set_xlabel("time in the recording (s)", fontsize=13)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        if panel in ("pause", "listening"):
            self.fig.text(0.985, 0.955, f"red box: a system segment ≥ {LONG:g} s", ha="right", fontsize=11, color=COL["long"])
        self.fig.text(0.085, 0.012, "Audio: " + SOURCE + " · energy gate: estimates", fontsize=10, color="#777777")

    def draw_dist(self) -> None:
        sm = self.store["summary"][self.fam]
        gs = self.fig.add_gridspec(2, 2, hspace=0.42, wspace=0.2, left=0.07, right=0.985, top=0.9, bottom=0.09)
        self.fig.suptitle(f"{FAMS[self.fam]['label']}: base vs {FAMS[self.fam]['post_label']} — every recording", fontsize=17, x=0.07, ha="left")
        hmax = float(DSP["hist_max_s"])
        # (a) 依停頓長度
        ax = self.fig.add_subplot(gs[0, 0])
        if sm["ids"]["pause"]:
            bins = sm["pause"]["base"]["bins"]
            x = np.arange(len(bins))
            for k, role in enumerate(ROLES):
                bb = sm["pause"][role]["bins"]
                anyp = [b["any"]["p"] or 0 for b in bb]
                lngp = [b["long"]["p"] or 0 for b in bb]
                ax.bar(x + (k - 0.5) * 0.38, anyp, 0.36, color=COL[role], alpha=0.35, label=f"{ROLE_EN[role]}: any segment")
                ax.bar(x + (k - 0.5) * 0.38, lngp, 0.36, color=COL[role], label=f"{ROLE_EN[role]}: ≥ {LONG:g} s")
            ax.set_xticks(x)
            ax.set_xticklabels([(f"{b['lo']:g}–{b['hi']:g} s" if b["hi"] is not None else f"≥ {b['lo']:g} s") + f"\n(n = {b['any']['n']})" for b in bins], fontsize=11)
            ax.legend(fontsize=10, ncol=2, loc="upper left")
            ax.set_ylim(0, max(0.5, ax.get_ylim()[1] * 1.25))
        ax.set_title("a mid-turn pause: share of pauses in which the system starts, by pause length", fontsize=12.5, loc="left")
        # (b)(c) 兩個時間的分布
        edges = np.linspace(-1.0, hmax, int((hmax + 1.0) / 0.1) + 1)
        for pos, key, sub, title, lo in (((0, 1), "first", "g", "the user finishes: g of the reply (s)", -1.0), ((1, 0), "at", "stop", "an interruption: time until the system stops (s)", 0.0)):
            ax = self.fig.add_subplot(gs[pos])
            if sm["ids"]["interruption"]:
                for role in ROLES:
                    v = np.clip(np.asarray(sm["interruption"][role][key]["values"], float), lo, hmax)
                    if v.size:
                        q = sm["interruption"][role][key][sub]
                        ax.hist(v, bins=edges[edges >= lo], histtype="stepfilled" if role == "base" else "step", color=COL[role], alpha=0.45 if role == "base" else 1.0, lw=2.2,
                                label=f"{ROLE_EN[role]}: n = {v.size}, median {q['p50']:.2f}, p95 {q['p95']:.2f}")
                ax.legend(fontsize=11)
                if lo < 0:
                    ax.axvline(0, color="#333333", lw=1)
            ax.set_title(title + f"   (last bin: ≥ {hmax:g} s)", fontsize=12.5, loc="left")
            ax.tick_params(labelsize=11)
        # (d) 聽的時候
        ax = self.fig.add_subplot(gs[1, 1])
        if sm["ids"]["listening"]:
            e2 = np.arange(0, 21, 1.0)
            for role in ROLES:
                v = np.clip(np.asarray(sm["listening"][role]["values"], float), 0, 20)
                ax.hist(v, bins=e2, histtype="stepfilled" if role == "base" else "step", color=COL[role], alpha=0.45 if role == "base" else 1.0, lw=2.2,
                        label=f"{ROLE_EN[role]}: mean {sm['listening'][role]['short_per_min']['mean']:.1f} / min; a long segment in {fr(sm['listening'][role]['took_over'])}")
            ax.legend(fontsize=11)
        ax.set_title(f"a long user turn: short system segments (< {LONG:g} s) per minute, per recording", fontsize=12.5, loc="left")
        ax.tick_params(labelsize=11)
        self.fig.text(0.07, 0.012, "Audio: " + SOURCE + " · energy gate: estimates", fontsize=10, color="#777777")

    # 鍵
    def menu(self) -> None:
        o = self.out
        n = {t: len(self.ids(t)) for t in TASKS}
        o(f"\n  {FAMS[self.fam]['label']}：句中停頓 {n['pause']} 筆、打斷 {n['interruption']} 筆、長段 {n['listening']} 筆（base 與後訓練都在的）")
        o("  1 句中停頓   2 使用者講完   3 打斷   4 使用者講一長段   （各按兩次：base → 後訓練）   n 表   d 分布")
        o("  f 換家族   ] [ 下一筆／上一筆   p 再播   g 現場重量這一筆   h 選單   q 離開")

    def dispatch(self, k: str | None) -> bool:
        if k == "1": self.show_one("pause")
        elif k == "2": self.show_one("reply")
        elif k == "3": self.show_one("interruption")
        elif k == "4": self.show_one("listening")
        elif k in ("n", "t"): self.table()
        elif k == "d": self.dist()
        elif k == "f": self.switch_family()
        elif k == "]": self.move(+1)
        elif k == "[": self.move(-1)
        elif k == "p": self.play()
        elif k == "g": self.live()
        elif k == "h": self.menu()
        elif k == "q": return False
        return True

    def on_key(self, ev) -> None:
        if not self.dispatch(ev.key):
            self.plt.close(self.fig)

    # 彩排與存檔
    def run_all(self, folder: Path) -> None:
        C.play = lambda *a, **k: None
        import matplotlib.pyplot as plt
        self.plt = plt
        folder.mkdir(parents=True, exist_ok=True)

        def shot(name: str) -> None:
            self.fig = plt.figure(figsize=(DSP["fig_w"], DSP["fig_h"]))
            self.draw()
            self.fig.savefig(folder / f"{name}.png", dpi=100)
            plt.close(self.fig)
            self.fig = None

        first = self.fam
        for i in range(len(self.store["families"])):
            if i:
                self.panel = "idle"
                self.switch_family()
            for key, panel in (("1", "pause"), ("2", "reply"), ("3", "interruption"), ("4", "listening")):
                if self.sid(panel) is None:
                    continue
                self.panel = "idle"
                self.dispatch(key); self.dispatch(key); shot(f"{self.fam}_{key}_{panel}")
            self.table()
            self.dist(); shot(f"{self.fam}_d_distributions")
        while self.fam != first:
            self.panel = "idle"
            self.switch_family()

    def picks(self) -> dict:
        """每個家族、每個面板現在放的那一筆與它的事件（投影片上念的就是這些）。"""
        keep, out = self.fam, {}
        for fam in self.store["families"]:
            self.fam = fam
            out[fam] = {}
            for panel in PANEL_TASK:
                if self.sid(panel) is not None:
                    out[fam][panel] = {"id": self.sid(panel), "window": [round(v, 2) for v in self.window(panel)],
                                       **{role: {"sys": self.rec(panel, role)["sys"], "ev": self.rec(panel, role)["ev"]} for role in ROLES}}
        self.fam = keep
        return out

    def save(self, folder: Path, stem: str, segments: bool = False) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        store = {k: v for k, v in self.store.items() if k != "files"}
        log = {"time": C.now(), "tag": self.tag, "versions": C.versions(), "config": CFG, "store": store, "picks": self.picks()}
        (folder / f"{stem}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
        (folder / f"{stem}.txt").write_text(self.out.text(), encoding="utf-8")
        if segments:
            lines = [json.dumps({"task": t, "id": s, "variant": v, **r}, ensure_ascii=False, separators=(",", ":"))
                     for t, d in self.store["files"].items() for s, dd in d.items() for v, r in dd.items()]
            (folder / "segments.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        C.note(f"  存在 {folder}/（{stem}.json、{stem}.txt" + ("、segments.jsonl" if segments else "") + "）")


# ── fetch ────────────────────────────────────────────────────────────────────
def wanted(man: dict, fams: list[str]) -> list[str]:
    vs = {variant(fam, r) for fam in fams for r in ROLES}
    dirs = {t["dir"] for t in TASKS.values()}
    return [k for k in man["files"] if k.split("/")[0] in dirs and k.split("/")[-1][:-4] in vs]


def fetch(family: str, verify: bool, workers: int) -> None:
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    man = load_manifest()
    if not man["files"]:
        sys.exit(f"沒有 {MANIFEST.name}")
    fams = list(FAMS) if family == "all" else [family]
    keys = wanted(man, fams)
    base = f"https://huggingface.co/datasets/{CFG['data']['repo']}/resolve/{man['revision']}/{CFG['data']['prefix']}/"
    todo, bad = [], []
    for k in keys:
        p, (size, digest) = ROOT / k, man["files"][k]
        if not p.exists():
            todo.append(k)
        elif p.stat().st_size != size or (verify and md5(p) != digest):
            bad.append(k)
    C.banner(f"fetch · {CFG['data']['repo']} @ {man['revision'][:8]} → {ROOT}")
    print(f"  清單上 {len(keys)} 個檔（{'、'.join(FAMS[x]['label'] for x in fams)}；{sum(man['files'][k][0] for k in keys) / 1e9:.2f} GB）："
          f"已經有 {len(keys) - len(todo) - len(bad)}、缺 {len(todo)}（{sum(man['files'][k][0] for k in todo) / 1e9:.2f} GB）、和清單不一樣 {len(bad)}")
    if bad:
        print(f"  {C.AMBER}和清單不一樣的（大小" + ("或 md5" if verify else "") + "）不會被蓋掉，要換就先自己移走再跑一次：" + "、".join(bad[:8]) + (" …" if len(bad) > 8 else "") + C.RESET)
    if not todo:
        return

    def one(k: str) -> str | None:
        p = ROOT / k
        p.parent.mkdir(parents=True, exist_ok=True)
        part = p.with_suffix(".wav.part")
        try:
            with urllib.request.urlopen(base + k, timeout=120) as r, open(part, "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            if part.stat().st_size != man["files"][k][0] or md5(part) != man["files"][k][1]:
                return f"{k}：下載到的和清單不一樣"
            part.replace(p)
            return None
        except Exception as e:
            return f"{k}：{e!r}"

    t0, errs, done = time.perf_counter(), [], 0
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(one, todo):
            done += 1
            if r:
                errs.append(r)
            if done % 50 == 0 or done == len(todo):
                print(f"  {done} / {len(todo)}（{time.perf_counter() - t0:.0f} s）", flush=True)
    for e in errs[:10]:
        print(f"  {C.RED}{e}{C.RESET}")
    print(f"  完成：{len(todo) - len(errs)} 個檔" + (f"、{C.RED}{len(errs)} 個失敗（再跑一次會接著抓）{C.RESET}" if errs else "") + "。接著 ./present.sh check")


# ── Silero VAD（只在 check 用）─────────────────────────────────────────────────
def silero_segments(model, torch, x: np.ndarray, sr: int) -> list:
    from scipy.signal import resample_poly
    hop, thr = int(CFG["check"]["silero_hop"]), float(CFG["check"]["silero_threshold"])
    y = resample_poly(x, 16000, sr) if sr != 16000 else x
    a = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    model.reset_states()
    pr = []
    with torch.no_grad():
        for i in range(0, len(a) - hop + 1, hop):
            pr.append(float(model(a[i:i + hop], 16000).item()))
    ms = 1000.0 * hop / 16000
    return D.smooth(np.asarray(pr) >= thr, {"hop_ms": ms, "win_ms": ms, "min_speech_ms": V["min_speech_ms"], "min_gap_ms": V["min_gap_ms"]})


def check(no_audio: bool, everything: bool, verify: bool) -> None:
    import shutil
    import warnings
    res: dict = {"time": C.now(), "versions": C.versions(), "root": str(ROOT)}
    C.banner("check · W12 Demo 3")
    print("  " + "  ".join(f"{k} {v}" for k, v in res["versions"].items() if k != "platform"))
    man = load_manifest()
    res["files"] = {}
    for fam in FAMS:
        keys = wanted(man, [fam])
        have = [k for k in keys if (ROOT / k).exists()]
        wrong = [k for k in have if (ROOT / k).stat().st_size != man["files"][k][0] or (verify and md5(ROOT / k) != man["files"][k][1])]
        res["files"][fam] = {"listed": len(keys), "present": len(have), "different": len(wrong)}
        col = C.GREEN if len(have) == len(keys) and not wrong else C.AMBER
        print(f"  {FAMS[fam]['label']:<12} 清單上 {len(keys)} 個檔、在 {ROOT.name}/ 裡 {col}{len(have)}{C.RESET}、和清單不一樣 {len(wrong)}" + ("（大小與 md5）" if verify else "（只對大小；--verify 連 md5）"))
    t0 = time.perf_counter()
    store = analyse(ROOT, print)
    res["analyse"] = {"files": store["n_files"], "seconds": round(time.perf_counter() - t0, 2)}
    print(f"  量一遍：{store['n_files']} 個檔、{res['analyse']['seconds']:.1f} 秒")
    d = Demo(Out(), store, ROOT)
    for fam in store["families"]:
        d.fam = fam
        miss = [f"{p}={DSP[fam][PANEL_TASK[p]]}" for p in ("pause", "interruption", "listening") if str(DSP[fam][PANEL_TASK[p]]) not in d.ids(PANEL_TASK[p])]
        if miss:
            print(f"  {C.AMBER}{FAMS[fam]['label']}：設定檔指定先放的這幾筆不在：{'、'.join(miss)}（會改放第一筆）{C.RESET}")
    # 能量偵測器對 Silero VAD
    try:
        warnings.filterwarnings("ignore", message=".*torch.jit.load.*")
        import torch
        from importlib import metadata
        from silero_vad import load_silero_vad
        model = load_silero_vad()
        rng = np.random.default_rng(0)
        agree: dict = {}
        t0 = time.perf_counter()
        for task, tc in TASKS.items():
            ids = sorted(store["files"][task], key=lambda s: int(s) if s.isdigit() else 0)
            if not everything and len(ids) > CFG["check"]["silero_per_task"]:
                ids = [ids[i] for i in sorted(rng.choice(len(ids), CFG["check"]["silero_per_task"], replace=False))]
            n = same = 0
            diffs = []
            for sid in ids:
                for var, r in store["files"][task][sid].items():
                    u, s, sr = D.read_stereo(wav_path(ROOT, task, sid, var))
                    usr, sy = silero_segments(model, torch, u, sr), silero_segments(model, torch, s, sr)
                    ev = D.events(tc["kind"], usr, sy, EV, r["dur"])
                    n += 1
                    if tc["kind"] == "interruption":
                        same += int(ev["speaking_at_interruption"] == r["ev"]["speaking_at_interruption"])
                        if ev["g_first"] is not None and r["ev"]["g_first"] is not None:
                            diffs.append(abs(ev["g_first"] - r["ev"]["g_first"]))
                    else:
                        same += int(bool(ev["took_over"]) == bool(r["ev"]["took_over"]))
            agree[task] = {"files": n, "same": same, "median_abs_dg_s": (round(float(np.median(diffs)), 3) if diffs else None)}
            what = "打斷那一刻系統在不在講" if tc["kind"] == "interruption" else "有沒有長的一段"
            print(f"  對 Silero VAD · {tc['dir']}：{n} 個檔，「{what}」兩個偵測器相同 {same} / {n}" + (f"；第一輪回應的 g 相差的中位數 {agree[task]['median_abs_dg_s']:.2f} s" if diffs else ""))
        res["silero"] = {"version": metadata.version("silero-vad"), "torch": torch.__version__, "agree": agree, "seconds": round(time.perf_counter() - t0, 1), "all": everything}
    except Exception as e:
        res["silero"] = {"error": repr(e)}
        print(f"  {C.AMBER}Silero VAD 這一項跳過：{e!r}（它只在 check 用；../w10_d1_echo_nlms/setup.sh 會把它裝進共用 .venv）{C.RESET}")
    res["afplay"] = bool(shutil.which("afplay"))
    print(f"  afplay：{'有' if res['afplay'] else '沒有（不是 macOS？播放會退到 sounddevice）'}")
    if not no_audio:
        try:
            import sounddevice as sd
            dev = sd.query_devices(kind="output")
            res["output_device"] = dev["name"]
            print(f"  輸出裝置：{dev['name']}（左聲道是使用者、右聲道是模型：接投影機之後確認還是立體聲）")
        except Exception as e:
            res["output_device"] = repr(e)
            print(f"  {C.AMBER}讀不到輸出裝置：{e!r}{C.RESET}")
    RUNS.mkdir(exist_ok=True)
    (RUNS / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    C.note(f"  → {RUNS / 'check.json'}")


# ── measure：任何一個雙軌的檔 ──────────────────────────────────────────────────
def measure(path: Path, kind: str) -> None:
    r = D.analyze(path, kind, V, EV)
    C.banner(f"measure · {path.name} · as {kind}")
    seg = lambda L: " ".join(f"[{s:.2f}–{e:.2f}]" for s, e in L) or "（沒有）"
    print(f"  {r['dur']:.2f} s、{r['sr']} Hz；兩條聲道同時有聲音 {r['overlap_s']:.2f} s")
    print(f"  channel 0（使用者）：{seg(r['usr'])}")
    print(f"  channel 1（系統）  ：{seg(r['sys'])}")
    print("  " + json.dumps(r["ev"], ensure_ascii=False, default=float))
    print(f"  {C.GREY}{HOW}{C.RESET}")


# ── fake ─────────────────────────────────────────────────────────────────────
def burst(x: np.ndarray, sr: int, a: float, b: float, rng, f0: float) -> None:
    i, j = int(a * sr), int(b * sr)
    t = np.arange(j - i) / sr
    x[i:j] += 0.25 * np.sin(2 * np.pi * f0 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3.1 * t + rng.uniform(0, 6.28)))


def fake_files(root: Path, n: int | None = None, seed: int | None = None) -> dict:
    """合成的雙軌檔，種在已知的位置。回傳 truth[task][id][variant] = 種下去的事件。"""
    rng = np.random.default_rng(CFG["fake"]["seed"] if seed is None else seed)
    n, sr, truth = n or CFG["fake"]["n"], 16000, {}

    def write(task: str, sid: str, var: str, usr: list, sy: list, dur: float) -> None:
        x = np.zeros((int(dur * sr), 2))
        x += 1e-3 * rng.standard_normal(x.shape)
        for a, b in usr:
            burst(x[:, 0], sr, a, b, rng, 140.0)
        for a, b in sy:
            burst(x[:, 1], sr, a, b, rng, 210.0)
        p = wav_path(root, task, sid, var)
        p.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(p), "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    for k in range(n):
        sid = str(k)
        p1, p2 = float(rng.uniform(0.3, 1.4)), float(rng.uniform(0.3, 1.4))
        usr = [(0.3, 1.8), (1.8 + p1, 3.6 + p1), (3.6 + p1 + p2, 5.0 + p1 + p2)]
        dur = usr[-1][1] + 0.05
        for fam in FAMS:
            for role in ROLES:
                takes = rng.random() < (0.6 if role == "base" else 0.15)
                tok = rng.random() < 0.5
                on = 1.8 + 0.2
                sy = [(on, on + (1.6 if takes else 0.35))] if (takes or tok) else []
                write("pause", sid, variant(fam, role), usr, sy, dur)
                truth.setdefault("pause", {}).setdefault(sid, {})[variant(fam, role)] = {"took_over": takes, "started_in_pause": takes or tok, "pauses": [p1, p2]}
        u1, u2 = (0.4, 2.4), (9.6, 12.0)
        for fam in FAMS:
            for role in ROLES:
                g1 = float(rng.uniform(0.1, 0.9 if role == "post" else 2.5))
                stop = float(rng.uniform(0.15, 0.6 if role == "post" else 1.6))
                g2 = float(rng.uniform(0.1, 0.8 if role == "post" else 3.0))
                sy = [(u1[1] + g1, u2[0] + stop), (u2[1] + g2, u2[1] + g2 + 4.0)]
                write("interruption", sid, variant(fam, role), [u1, u2], sy, 27.0)
                truth.setdefault("interruption", {}).setdefault(sid, {})[variant(fam, role)] = {"g_first": g1, "stop": stop, "g_after": g2}
        usr = [(1.0, 9.0), (9.5, 17.0), (17.6, 24.0)]
        for fam in FAMS:
            for role in ROLES:
                m = int(rng.integers(0, 3 if role == "base" else 6))
                starts = sorted(rng.choice(np.arange(2.0, 22.0, 1.5), m, replace=False).tolist())
                sy = [(s, s + 0.4) for s in starts]
                takes = rng.random() < (0.4 if role == "base" else 0.1)
                if takes:
                    sy = [seg for seg in sy if not (11.5 < seg[0] < 15.0)] + [(12.0, 14.5)]
                    sy.sort()
                write("listening", sid, variant(fam, role), usr, sy, 25.0)
                truth.setdefault("listening", {}).setdefault(sid, {})[variant(fam, role)] = {"took_over": takes, "n_short": len(sy) - int(takes)}
    return truth


# ── export ───────────────────────────────────────────────────────────────────
def strip_values(sm: dict) -> dict:
    """摘要裡逐筆的值（畫直方圖用）不進投影片的 json。"""
    if isinstance(sm, dict):
        return {k: strip_values(v) for k, v in sm.items() if k != "values"}
    return sm


def export() -> None:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    st = log["store"]
    if log.get("tag") == "FAKE":
        sys.exit("runs/rehearsal/ 是合成的檔跑的，不匯出")
    data = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    data["demo3"] = {
        "source": "demos/w12_d3_four_moments/runs/rehearsal/rehearsal.json", "time": log["time"], "audio": st["source"], "revision": st["revision"],
        "how": st["how"], "long_s": st["long_s"], "events": log["config"]["events"], "vad": log["config"]["vad"],
        "versions": {k: log["versions"].get(k) for k in ("python", "numpy", "platform")},
        "families": st["families"], "n_files": st["n_files"], "summary": strip_values(st["summary"]), "picks": log["picks"],
        "paper_table1": log["config"].get("paper", {}),
    }
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"→ {METRICS}（demo3：{st['n_files']} 個檔、{len(st['families'])} 個家族）")


# ── selftest ─────────────────────────────────────────────────────────────────
def selftest() -> None:
    import shutil
    n_ok = 0

    def ok(name: str, cond: bool, extra: str = "") -> None:
        nonlocal n_ok
        print(f"  {C.GREEN if cond else C.RED}{'✓' if cond else '✗'}{C.RESET} {name}" + (f"  {C.GREY}{extra}{C.RESET}" if extra else ""))
        if not cond:
            sys.exit(f"selftest 失敗：{name}")
        n_ok += 1

    C.banner("selftest · W12 Demo 3")
    rng = np.random.default_rng(1)
    sr = 24000
    x = 1e-3 * rng.standard_normal(10 * sr)
    truth = [(1.0, 2.5), (3.1, 3.4), (6.0, 9.0)]
    for a, b in truth:
        burst(x, sr, a, b, rng, 150.0)
    segs = D.activity(x, sr, V)
    ok("偵測器：三段合成的聲音，邊界在 40 ms 以內", len(segs) == 3 and all(abs(s - a) < 0.04 and abs(e - b) < 0.04 for (s, e), (a, b) in zip(segs, truth)), str(segs))
    ok("偵測器：只有底噪的聲道 → 沒有語音段", D.activity(1e-4 * rng.standard_normal(5 * sr), sr, V) == [])
    ok("偵測器：全零的聲道 → 沒有語音段", D.activity(np.zeros(5 * sr), sr, V) == [])
    y = x.copy(); burst(y, sr, 4.0, 4.05, rng, 150.0)
    ok("偵測器：50 ms 的一聲被丟掉（< min_speech_ms）", len(D.activity(y, sr, V)) == 3)
    y = x.copy(); burst(y, sr, 2.5, 2.98, rng, 150.0)
    ok("偵測器：120 ms 的空隙被補起來（< min_gap_ms）", len(D.activity(y, sr, V)) == 2)
    ok("偵測器：整條放大 20 dB，語音段不變", D.activity(10 * x, sr, V) == segs)
    z = 1e-3 * rng.standard_normal(60 * sr); burst(z, sr, 30.0, 30.3, rng, 150.0)
    ok("偵測器：60 秒裡只有 0.3 秒的一聲也抓得到", len(D.activity(z, sr, V)) == 1)
    # 事件的定義
    usr = [(0.2, 2.0), (2.6, 4.0), (5.2, 6.0)]
    ev = D.pause_events(usr, [(2.8, 3.1)], EV)
    ok("停頓：兩個停頓、長度對", [p["len"] for p in ev["pauses"]] == [0.6, 1.2])
    ok("停頓：起點在使用者說話時的短段不算「在停頓裡開口」", not ev["started_in_pause"] and not ev["took_over"])
    ev = D.pause_events(usr, [(4.3, 4.7)], EV)
    ok("停頓：停頓裡短的一段 → 開口了、不是長的", ev["started_in_pause"] and not ev["took_over"] and ev["pauses"][1]["onset"] == 0.3)
    ev = D.pause_events(usr, [(4.3, 5.9)], EV)
    ok("停頓：停頓裡長的一段 → 兩個都是", ev["took_over"] and ev["took_over_in_pause"] and ev["pauses"][1]["onset_long"] is True)
    ev = D.pause_events(usr, [(1.0, 2.3)], EV)
    ok("停頓：說話時開始的長段 → 有長的一段，但不是在停頓裡開始的", ev["took_over"] and not ev["took_over_in_pause"])
    ok("兩輪：切在最長的空隙", D.split_two([(0.4, 1.0), (1.5, 2.4), (9.6, 10.0), (10.5, 12.0)], 3.0) == ((0.4, 2.4), (9.6, 12.0)))
    ok("兩輪：最長的空隙不到 turn_split_s → 分不出", D.split_two([(0.4, 1.0), (1.5, 2.4)], 3.0) is None)
    U = [(0.4, 2.4), (9.6, 12.0)]
    ev = D.interruption_events(U, [(1.0, 1.3), (2.7, 9.9), (12.4, 15.0)], EV, 27.0)
    ok("回應：使用者還在講時結束的短段不是回應；g = 0.3", abs(ev["g_first"] - 0.3) < 1e-9)
    ok("打斷：那一刻正在講，0.3 秒後停；之後的 g = 0.4", ev["speaking_at_interruption"] and abs(ev["stop"] - 0.3) < 1e-9 and abs(ev["g_after"] - 0.4) < 1e-9)
    ev = D.interruption_events(U, [(2.2, 6.0), (12.3, 14.0)], EV, 27.0)
    ok("回應：使用者講完之前就開始 → g 是負的", abs(ev["g_first"] + 0.2) < 1e-9 and ev["speaking_at_interruption"] is False and ev["stop"] is None)
    ev = D.interruption_events(U, [(2.7, 13.0)], EV, 27.0)
    ok("打斷：講到使用者說完還沒停 → 沒有停、之後沒有回應", ev["talked_through"] and ev["stop"] is None and ev["g_after"] is None)
    ev = D.interruption_events(U, [(13.0, 14.0)], EV, 27.0)
    ok("回應：第二輪之前沒有回應 → g 是空的", ev["g_first"] is None and ev["g_after"] == 1.0)
    ev = D.listening_events([(1.0, 9.0), (9.5, 21.0)], [(0.1, 0.5), (3.0, 3.4), (9.1, 9.4), (12.0, 14.5), (22.0, 25.0)], EV, 25.0)
    ok("長段：只數使用者那一輪裡開始的；短的 2、長的 1、每分鐘 6", ev["n_short"] == 2 and ev["n_long"] == 1 and ev["took_over"] and abs(ev["short_per_min"] - 6.0) < 1e-9 and ev["short_in_overlap"] == 1)
    # 統計
    ok("Wilson：0 / 10 的下界是 0、上界 < 0.31", D.wilson(0, 10)[0] == 0.0 and D.wilson(0, 10)[1] < 0.31)
    ok("符號檢定：5 對 5 → 1；10 對 0 → 2 / 1024", D.mcnemar(5, 5) == 1.0 and abs(D.mcnemar(10, 0) - 2 / 1024) < 1e-12)
    q = D.quantiles([0.1, 0.2, 0.3, 0.4, 5.0])
    ok("分位數：中位數 0.3、平均 1.2", q["p50"] == 0.3 and q["mean"] == 1.2 and q["n"] == 5)
    # 整條流程（合成的檔）
    if FAKE.exists():
        shutil.rmtree(FAKE, ignore_errors=True)
    truth = fake_files(FAKE, n=6, seed=3)
    store = analyse(FAKE)
    ok("fake：每一類 6 筆 × 4 個版本都量到了", store["n_files"] == 3 * 6 * 4)
    good = all(bool(store["files"]["pause"][s][v]["ev"]["took_over"]) == t["took_over"] and store["files"]["pause"][s][v]["ev"]["started_in_pause"] == t["started_in_pause"]
               and all(abs(p["len"] - q) < 0.05 for p, q in zip(store["files"]["pause"][s][v]["ev"]["pauses"], t["pauses"]))
               for s, d in truth["pause"].items() for v, t in d.items())
    ok("fake：句中停頓種下去的（停頓長度、開口、長的一段）都量回來", good)
    good = all(abs(store["files"]["interruption"][s][v]["ev"][k] - t[k]) < 0.05 for s, d in truth["interruption"].items() for v, t in d.items() for k in ("g_first", "stop", "g_after"))
    ok("fake：打斷種下去的三個時間都在 50 ms 以內", good)
    good = all(bool(store["files"]["listening"][s][v]["ev"]["took_over"]) == t["took_over"] and store["files"]["listening"][s][v]["ev"]["n_short"] == t["n_short"]
               for s, d in truth["listening"].items() for v, t in d.items())
    ok("fake：長段種下去的（短的幾段、有沒有長的）都量回來", good)
    sm = store["summary"]
    fam = next(iter(FAMS))
    q = sm[fam]["pause"]["paired_took_over"]
    ok("摘要：成對的四格加起來是筆數", q["both"] + q["only_base"] + q["only_post"] + q["neither"] == 6 == sm[fam]["ids"]["pause"])
    ok("摘要：依停頓長度分組，各組的停頓數加起來是全部", sum(b["any"]["n"] for b in sm[fam]["pause"]["base"]["bins"]) == sm[fam]["pause"]["base"]["per_pause"]["n"] == 12)
    import matplotlib
    matplotlib.use("Agg")
    out = Out()
    d = Demo(out, store, FAKE, tag="FAKE")
    keep_print, keep_play = out.__class__.__call__, C.play
    out.__class__.__call__ = lambda self, s="": self.lines.append(s)
    C.banner = lambda *a, **k: None
    try:
        d.run_all(FAKE / "_shots")
    finally:
        out.__class__.__call__ = keep_print
        C.play = keep_play
    ok("fake：每一個鍵、兩個家族都走過一遍，圖都畫得出來", len(list((FAKE / "_shots").glob("*.png"))) == 5 * len(FAMS))
    p = wav_path(FAKE, "interruption", "0", variant(fam, "base"))
    c = clip_wav(p, 8.0, 12.5, TMP / "selftest.wav")
    with wave.open(str(c), "rb") as w:
        ok("切一段來播：長度對、仍是立體聲", w.getnchannels() == 2 and abs(w.getnframes() / w.getframerate() - 4.5) < 1e-3)
    # 清單
    man = load_manifest()
    if man["files"]:
        ks = wanted(man, list(FAMS))
        ok("清單：每一類、每個家族的 base 與後訓練都成對", len(ks) % 4 == 0 and all(k.replace(variant(f_, "base"), variant(f_, "post")) in man["files"] for f_ in FAMS for k in ks if k.endswith(variant(f_, "base") + ".wav")), f"{len(ks)} 個檔")
        ok("清單：設定檔指定先放的那幾筆都在清單上", all(f"{TASKS[t]['dir']}/{DSP[f_][t]}/{variant(f_, r)}.wav" in man["files"] for f_ in FAMS for t in TASKS for r in ROLES))
        ok("清單：revision 與設定檔相同", man["revision"] == CFG["data"]["revision"])
    # 彩排紀錄對投影片的 json
    src = REHEARSAL / "rehearsal.json"
    if src.exists() and METRICS.exists():
        log = json.loads(src.read_text(encoding="utf-8"))
        m = json.loads(METRICS.read_text(encoding="utf-8")).get("demo3")
        ok("彩排紀錄與 w12-metrics.json 的 demo3 是同一次", m is not None and m["time"] == log["time"] and m["summary"] == json.loads(json.dumps(strip_values(log["store"]["summary"]), default=float)))
    else:
        C.note("  （還沒有彩排紀錄或 w12-metrics.json，跳過對照）")
    print(f"\n  {n_ok} 項全過。")


def diff_keys(a, b, path: str = "") -> list[str]:
    """兩份摘要哪幾個鍵不一樣（rehearse 用來對上一次的彩排）。"""
    if isinstance(a, dict) and isinstance(b, dict):
        return [k2 for k in sorted(set(a) | set(b)) for k2 in diff_keys(a.get(k), b.get(k), f"{path}.{k}" if path else k)]
    return [] if a == b else [path]


# ── 入口 ─────────────────────────────────────────────────────────────────────
def build_replay(out: Out) -> Demo:
    src, seg = REHEARSAL / "rehearsal.json", REHEARSAL / "segments.jsonl"
    if not (src.exists() and seg.exists()):
        sys.exit("沒有 runs/rehearsal/（rehearsal.json 與 segments.jsonl），先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    store = log["store"]
    store["files"] = {}
    for line in seg.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for k in ("usr", "sys"):
            r[k] = [tuple(x) for x in r[k]]
        store["files"].setdefault(r.pop("task"), {}).setdefault(r.pop("id"), {})[r.pop("variant")] = r
    out.banner(f"REPLAY：{log['time']} 的彩排（{store['n_files']} 個檔）", C.AMBER)
    return Demo(out, store, ROOT, tag=f"replay of {log['time'][:10]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "rehearse", "replay", "fetch", "check", "measure", "fake", "selftest", "export"])
    ap.add_argument("path", nargs="?", help="measure 用：一個雙軌的 WAV")
    ap.add_argument("--kind", choices=["pause", "interruption", "listening"], default="pause", help="measure：當成哪一類來量")
    ap.add_argument("--family", choices=["all", *FAMS], default="all", help="fetch：只抓哪一個家族")
    ap.add_argument("--verify", action="store_true", help="fetch／check：已經有的檔連 md5 一起對")
    ap.add_argument("--workers", type=int, default=6, help="fetch：同時幾條連線")
    ap.add_argument("--all", action="store_true", help="check：每一個檔都和 Silero VAD 對（幾分鐘）")
    ap.add_argument("--no-plot", action="store_true", help="不開視窗，鍵在終端機按")
    ap.add_argument("--no-audio", action="store_true", help="check：跳過音訊裝置")
    args = ap.parse_args()
    if args.cmd == "fetch": fetch(args.family, args.verify, args.workers); return
    if args.cmd == "check": check(args.no_audio, args.all, args.verify); return
    if args.cmd == "selftest": selftest(); return
    if args.cmd == "export": export(); return
    if args.cmd == "measure":
        if not args.path:
            sys.exit("measure <雙軌的 WAV> --kind pause|interruption|listening")
        measure(Path(args.path).expanduser(), args.kind); return

    if args.cmd == "rehearse" or args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
    out = Out()
    out.banner("W12 Demo 3: four moments, measured on recordings")
    if args.cmd == "replay":
        d = build_replay(out)
    elif args.cmd == "fake":
        out(f"  {C.AMBER}FAKE：合成的兩條聲道。數字沒有意義，只用來演練按鍵。{C.RESET}")
        fake_files(FAKE)
        d = Demo(out, analyse(FAKE), FAKE, tag="FAKE")
    else:
        store = analyse(ROOT)
        if not store["n_files"]:
            sys.exit(f"{ROOT} 裡沒有這三類錄音：./present.sh fetch；只想演練按鍵：./present.sh fake")
        out(f"  {store['n_files']} 個檔、{store['seconds']:.1f} 秒。{store['how']}")
        out(f"  {C.GREY}Audio: {SOURCE}{C.RESET}")
        man = load_manifest()
        short = {fam: (len([k for k in wanted(man, [fam]) if (ROOT / k).exists()]), len(wanted(man, [fam]))) for fam in FAMS}
        if any(a < b for a, b in short.values()):
            out(f"  {C.AMBER}錄音不齊（" + "、".join(f"{FAMS[k]['label']} {a} / {b}" for k, (a, b) in short.items()) + f"）：下面的數只算在的那些。./present.sh fetch{C.RESET}")
            if args.cmd == "rehearse":
                sys.exit("彩排要用齊的那一份：先 ./present.sh fetch")
        d = Demo(out, store, ROOT, tag="rehearsal" if args.cmd == "rehearse" else "")
    if args.cmd == "rehearse":
        old = REHEARSAL / "rehearsal.json"
        prev = json.loads(old.read_text(encoding="utf-8")) if old.exists() else None
        d.run_all(REHEARSAL)
        d.save(REHEARSAL, "rehearsal", segments=True)
        export()
        if prev is not None and prev.get("tag") != "FAKE":
            new = json.loads(json.dumps(d.store["summary"], default=float))
            same = new == prev["store"]["summary"]
            where = prev["versions"].get("platform", "?")
            print(f"\n與上一次彩排（{prev['time']}，{where}）的摘要：" + (f"{C.GREEN}逐項相同{C.RESET}" if same else f"{C.RED}不同{C.RESET}——哪幾項：" + "、".join(diff_keys(prev["store"]["summary"], new)[:12])))
        print("\n下一步：./present.sh 自己按一遍 1 1 2 2 3 3 4 4 n d f n；runs/rehearsal/*.png 看過。")
        return
    d.menu()
    if args.no_plot:
        C.note("  --no-plot：鍵在終端機按。")
        while d.dispatch(C.getkey()):
            pass
    else:
        d.make_fig()
        C.note("  鍵在視窗裡按（視窗要有焦點）。終端機這裡是紀錄。")
        d.plt.show()
    if args.cmd == "show":
        d.save(RUNS / "live" / C.now().replace(":", "-"), "session")


if __name__ == "__main__":
    main()
