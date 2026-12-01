# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W14 demo 1：同一批錄音，三把尺（工作坊那一張、demo 的三張，以及第四站回來的那一張）。

不跑模型。素材與偵測器都是 W12 demo 3 的：一篇 2026 年的論文公開的雙軌樣本（channel 0 = 事先錄好的輸入，當成使用者；
channel 1 = 全雙工模型的輸出），兩條聲道各過一個能量門檻得到語音段（../w12_d3_four_moments/duplex.py）。
這裡在同一批語音段上放三把尺（rulers.py，只用 numpy）：一個平均、事件的計數、一個分布對一條參考曲線的距離。

  show        課堂：把錄音讀一遍（十幾秒），視窗裡單鍵操作。離開時存 runs/live/<時間>/（不進版控）
  rehearse    課前：不互動，同樣量一遍，圖、數字、紀錄存 runs/rehearsal/（進版控 = 現場的退路），並匯出到投影片的 json
  replay      現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵、同樣的畫面，不重量（錄音還在就照樣播）
  fetch       把缺的錄音抓到 slides/_media/（就是 W12 demo 3 的 fetch：同一份清單、同一批檔，約 4 GB）
  check       課前體檢：版本、錄音齊不齊、這裡的切法與 W12 demo 3 的逐段相同、挑的三段在不在、讀一遍幾秒 → runs/check.json
  candidates  列出三種型（搶話、遲鈍、被打斷不停）各有哪些錄音，換 demo_config.toml 的 [[pick]] 時用
  fake        沒有錄音也能演練：合成的兩條聲道（畫面標明；數字沒有意義）
  selftest    不需要錄音：三把尺的算術、名次、整條流程；有彩排紀錄時對 w14-metrics.json
  export      runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w14/w14-metrics.json（鍵 demo1）

視窗裡的鍵（順序照投影片講稿的【操作】）：
  a b c  播第 1／2／3 段（工作坊：只播，畫面上沒有任何數字）
  1      三段錄音的時間軸，旁邊三把尺的數字
  2      三把尺各自排的名次；再按：全部錄音上，兩把尺把一對錄音排成同一個順序的比例
  v      接著按 1／2／3：教室裡最多人選「最好」的那一段（記在名次表的最後一列）
  3      把門檻動幾格：能量門檻（再按：「一秒」那條線）——句中停頓的接手率、四個系統的名次
  4      兩個造出來的系統，平均一樣
  5      （第四站）四個系統＝兩個家族的後訓練之前與之後：回應時間的分布；再按：表
  r      換一條參考分布（同一個形狀，中位數移到 −151 ms）     t  投影片上的兩張表     h  選單     q  離開

三把尺（定義在 rulers.py；語音段與事件在 W12 demo 3 的 duplex.py）：
  回應的 g        使用者那一輪開始之後才開始、使用者講完時還在講的第一段系統語音；g = 它的起點 − 使用者的終點（負的是 overlap）。
                  每一段錄音有兩輪，所以最多兩個 g
  一個平均        有回應的那幾次的 g 的平均（沒有回應的不進平均）
  事件            照 Full-Duplex-Bench v1 的記法：該接手的時候，系統有一段 ≥ 1 秒的語音記 1，沉默或只有短的記 0（只看長度；
                  原定義另有「少於兩個詞」，要逐字稿，這裡沒有做）。句中停頓那一類：整個檔有沒有 ≥ 1 秒的一段。
                  被打斷時多久停：W12 demo 3 的定義，不是 benchmark 的
  一個分布        g 對參考分布的 JSD（0.1 秒一格）與 W1（秒）。參考分布是投影片上那條示意的曲線，不是資料
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMOS = HERE.parent
CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
W12 = (HERE / CFG["source"]["w12"]).resolve()
if not (W12 / "demo.py").exists():
    sys.exit(f"找不到 {W12}/demo.py：這個 demo 用 W12 demo 3 的錄音清單、偵測器與 fetch")
for _p in (DEMOS, W12, HERE):
    sys.path.insert(0, str(_p))
import common as C  # noqa: E402
import duplex as D  # noqa: E402
import rulers as R  # noqa: E402

_spec = importlib.util.spec_from_file_location("w12_d3_demo", W12 / "demo.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)

RUNS = HERE / "runs"
REHEARSAL = RUNS / "rehearsal"
FAKE = RUNS / "_fake"
TMP = RUNS / "_tmp"
ROOT = W.ROOT
METRICS = (DEMOS.parent / "slides" / "assets" / "w14" / "w14-metrics.json").resolve()
DATA = (DEMOS.parent / "slides" / "assets" / "w14" / "w14-data.json").resolve()

V, EV, TASKS = W.V, W.EV, W.TASKS
LONG = float(EV["long_s"])
SYSTEMS: list[dict] = CFG["system"]
SYS = {s["key"]: s for s in SYSTEMS}
PICKS: list[dict] = CFG["pick"]
NOTCH, DSP = CFG["notch"], CFG["display"]
EDGES = R.bin_edges(CFG["bins"])
assert V["peak_drop_db"] in NOTCH["vad_peak_drop_db"] and LONG in NOTCH["long_s"], "[notch] 的兩個清單都要包含 W12 demo 3 的基準值"
SOURCE = W.SOURCE
RULERS = ("mean", "events", "distribution")
RULER_EN = {"mean": "a mean: seconds to respond", "events": "events: turns taken, time to stop", "distribution": "a distribution: g against a reference"}
COL = {"usr": "#1f7a4d", "sys": "#1f4e9c", "bad": "#c0392b", "ref": "#1f7a4d", "base": "#7f8c8d", "post": "#1f4e9c", "amber": "#b9770e",
       "moshi": "#b9770e", "moshi_post": "#7d3c98", "ppx": "#7f8c8d", "ppx_post": "#1f4e9c"}


def var(s: dict) -> str:
    return W.variant(s["family"], s["role"])


def f(v, d: int = 2, unit: str = "") -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}{unit}"


def fr(r: dict | None) -> str:
    return "—" if not r or not r["n"] else f"{r['k']} / {r['n']} = {r['p']:.2f}"


def references() -> dict:
    p = CFG["reference"]
    main = R.Reference(p, 0.0, p["name"])
    return {"main": main, "alt": main.shifted_to_median(float(p["alt_median_s"]), p["alt_name"])}


# ── 讀錄音：每條聲道每 10 ms 一格的位準，留在記憶體裡，動門檻時不必重讀 ─────────────────────────
def load_levels(root: Path) -> tuple[dict, float]:
    t0, lv = time.perf_counter(), {}
    for task in TASKS:
        for sid in W.ids_on_disk(root, task):
            for s in SYSTEMS:
                p = W.wav_path(root, task, sid, var(s))
                if p.exists():
                    u, y, sr = D.read_stereo(p)
                    lv[(task, sid, var(s))] = (D.frame_db(u, sr, V["win_ms"], V["hop_ms"]), D.frame_db(y, sr, V["win_ms"], V["hop_ms"]), len(u) / sr, sr)
    return lv, time.perf_counter() - t0


def segment(lv: dict, v_cfg: dict, e_cfg: dict) -> dict:
    """位準 → 語音段 → 事件。與 duplex.analyze() 逐步相同（check 會對），只是不重讀檔。"""
    def act(db: np.ndarray) -> list:
        thr = D.threshold_db(db, v_cfg)
        return [] if thr is None else D.smooth(db > thr, v_cfg)

    files: dict = {t: {} for t in TASKS}
    for (task, sid, vr), (du, ds, dur, sr) in lv.items():
        usr, sy = act(du), act(ds)
        files[task].setdefault(sid, {})[vr] = {"dur": round(dur, 3), "sr": sr, "usr": usr, "sys": sy, "overlap_s": round(D.overlap(usr, sy), 3),
                                                "ev": D.events(TASKS[task]["kind"], usr, sy, e_cfg, dur)}
    return files


def reevent(files: dict, e_cfg: dict) -> dict:
    """同一份語音段，換一組事件的參數（「一秒」那條線）。"""
    return {t: {sid: {vr: {**r, "ev": D.events(TASKS[t]["kind"], r["usr"], r["sys"], e_cfg, r["dur"])} for vr, r in d.items()} for sid, d in dd.items()}
            for t, dd in files.items()}


# ── 量 ───────────────────────────────────────────────────────────────────────
def pick_recs(files: dict, picks: list[dict]) -> list[dict | None]:
    return [files.get("interruption", {}).get(p["id"], {}).get(var(SYS[p["system"]])) for p in picks]


def measure(files: dict, long_s: float, ref: R.Reference, picks: list[dict]) -> dict:
    systems = {s["key"]: R.system(files, var(s), long_s, ref, EDGES) for s in SYSTEMS}
    rows = []
    for p, rec in zip(picks, pick_recs(files, picks)):
        if rec is None or not rec["ev"].get("two_turns"):
            rows.append(None)
            continue
        rows.append({"id": p["id"], "system": p["system"], **R.recording(rec, long_s, ref, EDGES)})
    ok = all(r is not None for r in rows) and len(rows) > 0
    ranks = {k: (R.ranks([R.KEYS[k](r) for r in rows]) if ok else None) for k in RULERS}
    return {"systems": systems, "picks": rows, "ranks": ranks}


def everyone(files: dict, long_s: float, ref: R.Reference) -> dict:
    """每一段錄音（打斷那一類 × 四個系統）各自的三個分數；兩把尺把一對錄音排成同一個順序的比例。"""
    sc = {k: [] for k in RULERS}
    for sid, d in files.get("interruption", {}).items():
        for s in SYSTEMS:
            rec = d.get(var(s))
            if rec is None or not rec["ev"].get("two_turns"):
                continue
            r = R.recording(rec, long_s, ref, EDGES)
            if not r["n_g"]:
                continue
            sc["mean"].append(r["mean_g"])
            sc["events"].append(100.0 * r["errors"] + (r["stop"] if r["stop"] is not None else 0.0))
            sc["distribution"].append(r["dist"]["w1"])
    out = {"n": len(sc["mean"]), "pairs": {}}
    for a, b in (("mean", "events"), ("mean", "distribution"), ("events", "distribution")):
        out["pairs"][f"{a}|{b}"] = {**R.agreement(np.array(sc[a]), np.array(sc[b])), "spearman": R.spearman(sc[a], sc[b])} if out["n"] >= 3 else None
    return out


def per_recording(files: dict, long_s: float, ref: R.Reference) -> dict:
    """(id, system) → 那一段錄音的平均 g 與走錯的事件數（鍵 3：門檻動一格，單一段錄音的數字動了幾段）。"""
    out = {}
    for sid, d in files.get("interruption", {}).items():
        for s in SYSTEMS:
            rec = d.get(var(s))
            if rec is not None and rec["ev"].get("two_turns"):
                r = R.recording(rec, long_s, ref, EDGES)
                out[(sid, s["key"])] = (r["mean_g"], r["errors"])
    return out


def moved(base: dict, other: dict, tol_s: float) -> dict:
    ks = [k for k in base if k in other]
    g = sum(1 for k in ks if (base[k][0] is None) != (other[k][0] is None) or (base[k][0] is not None and abs(base[k][0] - other[k][0]) > tol_s))
    return {"n": len(ks), "mean_g_moved": g, "events_changed": sum(1 for k in ks if base[k][1] != other[k][1]), "tol_s": tol_s}


def slim(value: float, m: dict) -> dict:
    """一個門檻值底下，鍵 3 要畫、要印的那幾個數。"""
    s = m["systems"]
    order = sorted(s, key=lambda k: (s[k]["tor_pause"]["p"] is None, s[k]["tor_pause"]["p"] or 0.0))
    return {"value": value,
            "systems": {k: {"tor_pause": s[k]["tor_pause"], "tor_turn": s[k]["tor_turn"], "mean_g": s[k]["respond"]["all"]["mean"],
                            "p50_g": s[k]["respond"]["all"]["p50"], "replies": s[k]["respond"]["replies"], "w1": s[k]["dist"]["w1"],
                            "stop_p50": s[k]["stop"]["p50"]} for k in s},
            "order_tor_pause": order,
            "picks": [None if r is None else {"mean_g": r["mean_g"], "errors": r["errors"], "stop": r["stop"], "talked_through": r["talked_through"],
                                              "w1": r["dist"]["w1"], "takeover": r["takeover"]} for r in m["picks"]],
            "ranks": m["ranks"]}


def build(lv: dict, picks: list[dict], seconds: float = 0.0, out=None) -> dict:
    """全部算好：基準的切法、兩條參考分布、每一格門檻。"""
    t0 = time.perf_counter()
    refs = references()
    files = segment(lv, V, EV)
    res: dict = {"how": W.HOW, "source": SOURCE, "revision": W.CFG["data"]["revision"], "n_files": len(lv), "read_s": round(seconds, 2),
                 "base": {"peak_drop_db": V["peak_drop_db"], "long_s": LONG}, "bins": CFG["bins"],
                 "systems": {s["key"]: {**s, "variant": var(s)} for s in SYSTEMS}, "pick_cfg": picks,
                 "counts": {t: len(files[t]) for t in files},
                 "reference": {k: {**r.describe(), "pdf_at_s": [round(float(x), 2) for x in np.arange(DSP["hist_lo_s"], DSP["hist_hi_s"] + 1e-9, 0.05)],
                                   "pdf": [round(float(np.interp(x, r.x, r.pdf, left=0.0, right=0.0)), 4) for x in np.arange(DSP["hist_lo_s"], DSP["hist_hi_s"] + 1e-9, 0.05)]}
                               for k, r in refs.items()},
                 "by_ref": {}}
    for k, r in refs.items():
        m = measure(files, LONG, r, picks)
        m["everyone"] = everyone(files, LONG, r)
        m["toy"] = {n: R.toy(CFG["toy"][f"{n}_ms"], r, EDGES) for n in ("A", "B")}
        res["by_ref"][k] = m
    res["pick_recs"] = [None if rec is None else {"dur": rec["dur"], "usr": rec["usr"], "sys": rec["sys"], "ev": rec["ev"]} for rec in pick_recs(files, picks)]
    sens: dict = {"vad": [], "line": []}
    base_rec = per_recording(files, LONG, refs["main"])
    for drop in NOTCH["vad_peak_drop_db"]:
        fv = files if drop == V["peak_drop_db"] else segment(lv, {**V, "peak_drop_db": drop}, EV)
        sens["vad"].append({**slim(drop, measure(fv, LONG, refs["main"], picks)), "recordings": moved(base_rec, per_recording(fv, LONG, refs["main"]), float(NOTCH["moved_tol_s"]))})
    for L in NOTCH["long_s"]:
        fl = files if L == LONG else reevent(files, {**EV, "long_s": L})
        sens["line"].append({**slim(L, measure(fl, float(L), refs["main"], picks)), "recordings": moved(base_rec, per_recording(fl, float(L), refs["main"]), float(NOTCH["moved_tol_s"]))})
    res["sens"] = sens
    res["paper"] = CFG.get("paper", {})
    res["build_s"] = round(time.perf_counter() - t0, 2)
    return res


# ── Demo ─────────────────────────────────────────────────────────────────────
class Demo:
    """res：build() 的輸出（或從彩排讀回的同一份）。錄音從 root 讀；不在的話時間軸照畫、不播。"""

    def __init__(self, out, res: dict, root: Path, tag: str = ""):
        self.out, self.res, self.root, self.tag = out, res, root, tag
        self.view, self.stage, self.ref = "idle", 0, "main"
        self.vote: int | None = None
        self.await_vote = False
        self.fig = self.plt = None
        self._env: dict = {}

    @property
    def m(self) -> dict:
        return self.res["by_ref"][self.ref]

    def picks_ok(self) -> bool:
        return all(r is not None for r in self.m["picks"])

    def pick_path(self, k: int) -> Path:
        p = self.res["pick_cfg"][k]
        return W.wav_path(self.root, "interruption", p["id"], var(SYS[p["system"]]))

    def window(self, k: int) -> tuple[float, float]:
        rec = self.res["pick_recs"][k]
        return 0.0, min(rec["dur"], rec["ev"]["u2"][1] + float(CFG["play"]["after_s"]))

    # 播
    def play(self, k: int) -> None:
        if k >= len(self.res["pick_recs"]) or self.res["pick_recs"][k] is None:
            self.out(f"  （第 {k + 1} 段不在）")
            return
        p = self.pick_path(k)
        a, b = self.window(k)
        self.out(f"  ▶ recording {k + 1}（{b - a:.1f} s；左：使用者、右：系統）")
        if not p.exists():
            self.out(f"  （{p.name} 不在 {self.root.name}/ 裡，不播；./present.sh fetch）")
            return
        C.play(W.clip_wav(p, a, b, TMP / f"recording_{k + 1}.wav"))

    # 鍵 1
    def one(self) -> None:
        o = self.out
        self.view, self.stage = "one", 0
        o.banner("1  three recordings, three rulers")
        if not self.picks_ok():
            o("  （挑的三段不齊：./present.sh fetch，或改 demo_config.toml 的 [[pick]]）")
            return
        for k, (r, rec) in enumerate(zip(self.m["picks"], self.res["pick_recs"])):
            ev = rec["ev"]
            o(f"  {C.BOLD}recording {k + 1}{C.RESET}  {C.GREY}{SYS[r['system']]['label']} · synthetic_user_interruption/{r['id']}{C.RESET}")
            o(f"    使用者第一輪 {ev['u1'][0]:.2f}–{ev['u1'][1]:.2f} s、第二輪 {ev['u2'][0]:.2f}–{ev['u2'][1]:.2f} s")
            o(f"    平均      ：g = " + "、".join(f"{g:+.2f}" for g in r["g"]) + f" s → 平均 {r['mean_g']:+.2f} s（{r['n_g']} 次回應）")
            st = "那一刻系統沒有在講" if not r["speaking_at_interruption"] else (f"{C.RED}講到使用者說完還沒停{C.RESET}" if r["talked_through"] else f"{r['stop']:.2f} s 之後停")
            o(f"    事件      ：第一輪之後接手 {r['takeover']['turn']}、打斷之後接手 {r['takeover']['after_interruption']}；被打斷時{st} → 走錯的事件 {r['errors']} 個")
            o(f"    分布      ：對參考分布 W1 = {r['dist']['w1']:.2f} s、JSD = {r['dist']['jsd']:.2f}（兩個值的直方圖；上限 ln 2 = 0.69）")
        o(f"  {C.GREY}參考分布：{self.res['reference'][self.ref]['name']}（中位數 {self.res['reference'][self.ref]['median_s']:+.2f} s；一條畫出來的曲線，不是資料）{C.RESET}")
        o(f"  {C.GREY}「接手」只看長度（≥ {LONG:g} s）：benchmark 的另一半（少於兩個詞）要逐字稿，這裡沒有做。{C.RESET}")
        self.redraw()

    # 鍵 2
    def rank_text(self, name: str, r: dict) -> str:
        if name == "mean":
            return f"{r['mean_g']:+.2f} s"
        if name == "events":
            tail = "did not stop" if r["talked_through"] else ("—" if r["stop"] is None else f"stop {r['stop']:.2f} s")
            return f"{r['errors']} wrong · {tail}"
        return f"W1 {r['dist']['w1']:.2f} s"

    def rank(self) -> None:
        o = self.out
        if self.view == "rank" and self.stage == 0:
            self.stage = 1
        else:
            self.view, self.stage = "rank", 0
        if not self.picks_ok():
            o("  （挑的三段不齊）")
            return
        if self.stage == 0:
            o.banner("2  the three rulers, each ranking the three recordings (1 = best)")
            o(f"  {'':<44}" + "".join(f"{'recording ' + str(k + 1):<26}" for k in range(len(self.m['picks']))) + "best")
            for name in RULERS:
                rk = self.m["ranks"][name]
                cells = "".join(f"{self.rank_text(name, r).replace('—', '-'):<18}{'#' + str(rk[k]):<8}" for k, r in enumerate(self.m["picks"]))
                best = "、".join(str(k + 1) for k in range(len(rk)) if rk[k] == 1)
                o(f"  {RULER_EN[name]:<44}{cells}{best}")
            o(f"  {'the room':<44}" + ("（還沒記：按 v 再按 1／2／3）" if self.vote is None else f"最多人選第 {self.vote + 1} 段"))
            bests = [tuple(k for k in range(len(self.m["ranks"][n])) if self.m["ranks"][n][k] == 1) for n in RULERS]
            o(f"  三把尺選的第一名：" + ("都一樣" if len(set(bests)) == 1 else f"{C.AMBER}{len(set(bests))} 種{C.RESET}") + "。每一把都是「越小越好」：平均＝越快；事件＝走錯的越少、再比停得快；分布＝離參考分布越近。")
            o(f"  {C.GREY}這三段是挑過的（各有一種毛病），不是隨機的；再按一次 2 看全部錄音。{C.RESET}")
        else:
            e = self.m["everyone"]
            o.banner(f"2  every recording ({e['n']}): do two rulers order a pair of recordings the same way?")
            for key, a in e["pairs"].items():
                x, y = key.split("|")
                o(f"  {x:<8} vs {y:<14} 同一個順序 {a['same']:,} / {a['untied']:,} = {100 * a['share']:.0f}%（一共 {a['pairs']:,} 對；有一把尺打平手的不算）  Spearman {f(a['spearman'])}")
            o(f"  {C.GREY}50% 是擲銅板。打斷那一類 × 四個系統裡有回應的每一段錄音各算三個分數，再兩兩比。{C.RESET}")
        self.redraw()

    def set_vote(self, k: int) -> None:
        self.vote, self.await_vote = k, False
        self.out(f"  教室：最多人選第 {k + 1} 段。")
        if self.view == "rank":
            self.redraw()

    # 鍵 3
    def notch(self) -> None:
        o = self.out
        if self.view == "notch" and self.stage == 0:
            self.stage = 1
        else:
            self.view, self.stage = "notch", 0
        which = "vad" if self.stage == 0 else "line"
        rows = self.res["sens"][which]
        base = self.res["base"]["peak_drop_db" if which == "vad" else "long_s"]
        unit = "dB below the peak" if which == "vad" else "s"
        o.banner("3  move one threshold: " + ("the energy gate of the detector" if which == "vad" else f"the '{LONG:g} s' line between a backchannel and a take-over"))
        o(f"  句中停頓那一類（{self.m['systems'][SYSTEMS[0]['key']]['tor_pause']['n']} 筆輸入）的 take-over rate：系統有一段 ≥ 那條線的語音就算 1。越低越好。")
        o(f"  {'threshold':<24}" + "".join(f"{SYS[k]['label']:<30}" for k in SYS) + "order (best first)")
        base_order = next(r for r in rows if r["value"] == base)["order_tor_pause"]
        for r in rows:
            mark = " ← base" if r["value"] == base else ""
            order = " < ".join(r["order_tor_pause"])
            flip = "" if r["order_tor_pause"] == base_order else f"  {C.AMBER}名次變了{C.RESET}"
            o(f"  {str(r['value']) + ' ' + unit + mark:<24}" + "".join(f"{fr(r['systems'][k]['tor_pause']):<30}" for k in SYS) + order + flip)
        tol = rows[0]["recordings"]["tol_s"]
        o(f"  單一段錄音（{rows[0]['recordings']['n']} 段）：和基準比，平均 g 動了超過 {tol:g} 秒的有幾段／走錯的事件數變了的有幾段")
        o("    " + "   ".join(f"{r['value']}: {r['recordings']['mean_g_moved']} ／ {r['recordings']['events_changed']}" for r in rows))
        if self.picks_ok():
            o("  那三段錄音（平均／走錯的事件／W1）與三把尺的名次：")
            for r in rows:
                cells = "   ".join(f"{p['mean_g']:+.2f} / {p['errors']} / {p['w1']:.2f}" if p and p["mean_g"] is not None else "—" for p in r["picks"])
                rk = " ".join(f"{n[:4]} {''.join(map(str, r['ranks'][n]))}" for n in RULERS) if r["ranks"]["mean"] else ""
                o(f"    {str(r['value']):<8}{cells}     {rk}")
        self.redraw()

    # 鍵 4
    def toy(self) -> None:
        o, t = self.out, self.m["toy"]
        self.view, self.stage = "toy", 0
        o.banner("4  two made-up systems with one mean (not measurements)")
        o(f"  {'':<34}{'system A':<28}{'system B':<28}")
        o(f"  {'g (ms)':<34}{'always ' + str(CFG['toy']['A_ms'][0]):<28}{'half ' + str(min(CFG['toy']['B_ms'])) + ', half ' + str(max(CFG['toy']['B_ms'])):<28}")
        o(f"  {'a mean (s)':<34}{t['A']['mean_g']:<28.2f}{t['B']['mean_g']:<28.2f}" + ("← 分不出來" if t["A"]["mean_g"] == t["B"]["mean_g"] else ""))
        o(f"  {'events: takes the turn':<34}{t['A']['tor_turn']:<28.2f}{t['B']['tor_turn']:<28.2f}← 分不出來（兩個都每次接手）")
        o(f"  {'  starts before the user ends':<34}{t['A']['before_user_ends']:<28.2f}{t['B']['before_user_ends']:<28.2f}")
        o(f"  {'a distribution: JSD':<34}{t['A']['dist']['jsd']:<28.2f}{t['B']['dist']['jsd']:<28.2f}")
        o(f"  {'a distribution: W1 (s)':<34}{t['A']['dist']['w1']:<28.2f}{t['B']['dist']['w1']:<28.2f}")
        o(f"  {C.GREY}兩個系統是造的；參考分布（{self.res['reference'][self.ref]['name']}）是畫的。這一格只說明尺的性質。{C.RESET}")
        self.redraw()

    # 鍵 5
    def systems(self) -> None:
        o = self.out
        if self.view == "systems" and self.stage == 0:
            self.stage = 1
        else:
            self.view, self.stage = "systems", 0
        if self.stage == 0:
            o.banner("5  the same rulers on four systems: two families, before and after post-training")
            for k, s in SYS.items():
                q = self.m["systems"][k]["respond"]
                o(f"  {s['label']:<30} 回應 {q['replies']['k']} / {q['replies']['n']} 次；g 的平均 {f(q['all']['mean'])}、中位數 {f(q['all']['p50'])}、p95 {f(q['all']['p95'])} s；"
                  f"使用者講完之前就開始的 {100 * (q['all']['below_zero'] or 0):.0f}%")
            o(f"  {C.GREY}每個系統 {self.m['systems'][SYSTEMS[0]['key']]['n_interruption']} 段錄音 × 兩輪。只在同一個家族裡比（兩個家族的輸入條件不同）。再按一次 5 看表。{C.RESET}")
        else:
            self.table_systems()
        self.redraw()

    def system_rows(self) -> list[tuple[str, list[str], str]]:
        S, P = self.m["systems"], self.res.get("paper", {})
        ks = list(SYS)
        pp = lambda key, d=3: "paper: " + " · ".join(("{:.%df} → {:.%df}" % (d, d)).format(*P[fam][key]) for fam in dict.fromkeys(SYS[k]["family"] for k in ks) if fam in P and key in P[fam])
        return [
            ("a mean: seconds to respond", [f(S[k]["respond"]["all"]["mean"]) for k in ks], pp("turn_latency")),
            ("  (the median of the same values)", [f(S[k]["respond"]["all"]["p50"]) for k in ks], ""),
            ("  (replies out of 2 per recording)", [f"{S[k]['respond']['replies']['k']} / {S[k]['respond']['replies']['n']}" for k in ks], ""),
            ("events: take-over in pauses (lower)", [fr(S[k]["tor_pause"]) for k in ks], pp("pause_tor")),
            ("events: takes the turn (higher)", [fr(S[k]["tor_turn"]) for k in ks], ""),
            ("events: time to stop, median (s)", [f(S[k]["stop"]["p50"]) + f" (n = {S[k]['stop']['n']})" for k in ks], ""),
            ("  did not stop", [fr(S[k]["stop"]["talked_through"]) for k in ks], ""),
            ("a distribution: W1 to the reference (s)", [f(S[k]["dist"]["w1"]) for k in ks], ""),
            ("a distribution: JSD to the reference", [f(S[k]["dist"]["jsd"]) for k in ks], ""),
            ("overlap while the user holds a long turn (s / min)", [f(S[k]["listening"]["overlap_s_per_min"]) for k in ks], ""),
            ("  short system sounds there (per min)", [f(S[k]["listening"]["short_per_min"], 1) for k in ks], ""),
        ]

    def table_systems(self) -> None:
        o = self.out
        o.banner("5  the table: every recording, four systems")
        o(f"  {'':<52}" + "".join(f"{SYS[k]['label']:<30}" for k in SYS))
        for name, cells, note in self.system_rows():
            o(f"  {name:<52}" + "".join(f"{c:<30}" for c in cells) + (f"{C.GREY}{note}{C.RESET}" if note else ""))
        c = self.res["counts"]
        o(f"  {C.GREY}輸入：句中停頓 {c.get('pause', 0)}、兩輪（第二輪是打斷）{c.get('interruption', 0)}、長段 {c.get('listening', 0)} 筆。論文的數字是官方流程量的（別的 VAD、有逐字稿），不會相等。{C.RESET}")
        o(f"  {C.GREY}參考分布：{self.res['reference'][self.ref]['name']}。{self.res['how']}{C.RESET}")

    def tables(self) -> None:
        """投影片上的兩張表。"""
        o = self.out
        o.banner("t  the two slide tables")
        if self.picks_ok():
            o(f"  {'(demo slide)':<44}" + "".join(f"{'recording ' + str(k + 1):<24}" for k in range(len(self.m['picks']))) + "ranks them")
            for name in RULERS:
                rk = self.m["ranks"][name]
                o(f"  {RULER_EN[name]:<44}" + "".join(f"{self.rank_text(name, r):<24}" for r in self.m["picks"]) + " ".join(map(str, rk)))
        self.table_systems()

    def swap_reference(self) -> None:
        self.ref = "alt" if self.ref == "main" else "main"
        r = self.res["reference"][self.ref]
        self.out(f"  參考分布 → {r['name']}（中位數 {r['median_s']:+.2f} s、{100 * r['below_zero']:.0f}% 在零以下）。分布那一把尺的數字跟著換；另外兩把不動。")
        view, stage = self.view, self.stage
        if view == "one": self.one()
        elif view == "rank":
            self.view = "idle"; self.rank()
            if stage: self.rank()
        elif view == "toy": self.toy()
        elif view == "systems":
            self.view = "idle"; self.systems()
            if stage: self.systems()
        else:
            self.redraw()

    # 畫
    def env(self, k: int):
        p = self.pick_path(k)
        if str(p) not in self._env:
            if p.exists():
                u, s, sr = D.read_stereo(p)
                self._env[str(p)] = (W.envelope(u, sr), W.envelope(s, sr))
            else:
                self._env[str(p)] = None
        return self._env[str(p)]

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
        fn = {"one": self.draw_one, "rank": self.draw_rank, "notch": self.draw_notch, "toy": self.draw_toy, "systems": self.draw_systems}.get(self.view)
        if fn is not None and (self.view in ("notch", "toy", "systems") or self.picks_ok()):
            fn()
        else:
            ax = self.fig.add_subplot(111)
            ax.axis("off")
            ax.text(0.5, 0.62, "Three recordings", ha="center", fontsize=30)
            ax.text(0.5, 0.47, "a   recording 1          b   recording 2          c   recording 3", ha="center", fontsize=20, color="#333333")
            ax.text(0.5, 0.33, "left ear: the user          right ear: the system", ha="center", fontsize=15, color="#555555")
            ax.text(0.5, 0.06, "Audio: " + SOURCE, ha="center", fontsize=11, color="#777777")
        if self.tag:
            self.fig.text(0.995, 0.005, self.tag, ha="right", va="bottom", fontsize=10, color=COL["amber"])

    def footer(self, extra: str = "") -> None:
        self.fig.text(0.06, 0.012, "Audio: " + SOURCE + " · energy gate: estimates" + extra, fontsize=10, color="#777777")

    def draw_one(self) -> None:
        n = len(self.m["picks"])
        gs = self.fig.add_gridspec(n, 1, hspace=0.62, left=0.075, right=0.985, top=0.9, bottom=0.1)
        self.fig.suptitle("Three recordings, three rulers", fontsize=18, x=0.075, ha="left")
        xmax = max(self.window(k)[1] for k in range(n))
        for k, (r, rec) in enumerate(zip(self.m["picks"], self.res["pick_recs"])):
            ax = self.fig.add_subplot(gs[k])
            ev, env = rec["ev"], self.env(k)
            a, b = self.window(k)
            for lane, key in ((1.0, "usr"), (0.0, "sys")):
                ax.axhline(lane, color="#bbbbbb", lw=0.8, zorder=0)
                if env is not None:
                    t, e = env[0 if key == "usr" else 1]
                    msk = (t >= a) & (t <= b)
                    top = max(float(np.max(env[0][1])), float(np.max(env[1][1])), 1e-6)
                    ax.fill_between(t[msk], lane - 0.36 * e[msk] / top, lane + 0.36 * e[msk] / top, color=COL[key], alpha=0.55, lw=0)
                for s, e_ in rec[key]:
                    if s < b:
                        ax.add_patch(self.plt.Rectangle((s, lane - 0.42), min(e_, b) - s, 0.84, fc=COL[key], alpha=0.16, ec=COL[key], lw=1.3))
            for u, g in ((ev["u1"], ev["g_first"]), (ev["u2"], ev["g_after"])):
                ax.axvline(u[1], color=COL["usr"], ls="--", lw=1.4)
                if g is not None:
                    ax.annotate("", xy=(u[1] + g, -0.66), xytext=(u[1], -0.66), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.3))
                    ax.text(u[1] + max(g, 0) + 0.1, -0.66, f"g = {g:+.2f} s", va="center", fontsize=12)
                else:
                    ax.text(u[1] + 0.1, -0.66, "no reply", va="center", fontsize=12, color=COL["bad"])
            ax.axvline(ev["u2"][0], color=COL["usr"], ls=":", lw=1.4)
            if r["speaking_at_interruption"]:
                ax.text(ev["u2"][0] + 0.08, 1.62, "still going when the user ends" if r["talked_through"] else f"stops after {r['stop']:.2f} s", fontsize=12,
                        color=COL["bad"] if r["talked_through"] else "#333333", va="center")
            ax.set_xlim(0, xmax)
            ax.set_ylim(-0.95, 1.9)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["system", "user"], fontsize=12)
            ax.tick_params(axis="x", labelsize=11)
            ax.set_title(f"recording {k + 1}", fontsize=15, loc="left", fontweight="bold")
            ax.set_title(f"mean g {r['mean_g']:+.2f} s     ·     {r['errors']} event{'s' if r['errors'] != 1 else ''} gone wrong     ·     W1 to the reference {r['dist']['w1']:.2f} s",
                         fontsize=13.5, loc="right", color="#222222")
            if k == n - 1:
                ax.set_xlabel("time in the recording (s)", fontsize=12)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        self.footer(f" · reference: {self.res['reference'][self.ref]['name']} (a drawn curve, not data)")

    def draw_rank(self) -> None:
        if self.stage == 1:
            return self.draw_agreement()
        ax = self.fig.add_axes([0.04, 0.08, 0.92, 0.8])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        self.fig.suptitle("Each ruler ranks the three recordings (1 = best)", fontsize=18, x=0.06, ha="left")
        n = len(self.m["picks"])
        xs = [0.36 + 0.215 * k for k in range(n)]
        for k in range(n):
            ax.text(xs[k], 0.93, f"recording {k + 1}", ha="center", fontsize=16, fontweight="bold")
        names = list(RULERS) + ["room"]
        for i, name in enumerate(names):
            y = 0.76 - 0.2 * i
            ax.plot([0.0, 1.0], [y + 0.1, y + 0.1], color="#dddddd", lw=1)
            if name == "room":
                ax.text(0.0, y, "the room: most hands for 'best'", fontsize=15, va="center", color="#333333")
                for k in range(n):
                    if self.vote == k:
                        ax.text(xs[k], y, "★", ha="center", va="center", fontsize=30, color=COL["amber"])
                if self.vote is None:
                    ax.text(xs[1], y, "v, then 1 / 2 / 3", ha="center", va="center", fontsize=12, color="#999999")
                continue
            ax.text(0.0, y + 0.02, RULER_EN[name], fontsize=15, va="center")
            ax.text(0.0, y - 0.045, {"mean": "lower = faster = better", "events": "fewer wrong, then a faster stop", "distribution": "closer to the reference = better"}[name],
                    fontsize=11, va="center", color="#777777")
            rk = self.m["ranks"][name]
            for k, r in enumerate(self.m["picks"]):
                best = rk[k] == 1
                ax.add_patch(self.plt.Rectangle((xs[k] - 0.095, y - 0.075), 0.19, 0.15, fc="#dcfce7" if best else "#f4f6f7", ec="#15803d" if best else "#cccccc", lw=1.6 if best else 0.8))
                ax.text(xs[k] - 0.08, y, str(rk[k]), fontsize=30, va="center", fontweight="bold", color="#15803d" if best else "#555555")
                ax.text(xs[k] + 0.085, y, self.rank_text(name, r).replace(" · ", "\n"), fontsize=11.5, va="center", ha="right", color="#333333")
        self.footer(f" · three hand-picked recordings · reference: {self.res['reference'][self.ref]['name']}")

    def draw_agreement(self) -> None:
        e = self.m["everyone"]
        ax = self.fig.add_axes([0.3, 0.2, 0.62, 0.6])
        self.fig.suptitle(f"Every recording ({e['n']}): how often do two rulers order a pair the same way?", fontsize=18, x=0.06, ha="left")
        keys = list(e["pairs"])
        vals = [100 * e["pairs"][k]["share"] for k in keys]
        ax.barh(range(len(keys)), vals, color="#1f4e9c", alpha=0.8, height=0.55)
        ax.axvline(50, color=COL["bad"], ls="--", lw=1.5)
        ax.text(50.6, len(keys) - 0.42, "a coin flip", color=COL["bad"], fontsize=12)
        for i, k in enumerate(keys):
            ax.text(vals[i] + 0.8, i, f"{vals[i]:.0f}%   ({e['pairs'][k]['untied']:,} untied pairs)", va="center", fontsize=13)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([k.replace("|", "  vs  ") for k in keys], fontsize=15)
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.set_xlabel("pairs of recordings ordered the same way by both rulers (%)", fontsize=13)
        ax.tick_params(axis="x", labelsize=12)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        self.footer(f" · all four systems pooled · reference: {self.res['reference'][self.ref]['name']}")

    def draw_notch(self) -> None:
        gs = self.fig.add_gridspec(1, 2, wspace=0.2, left=0.07, right=0.87, top=0.86, bottom=0.2)
        n = self.m["systems"][SYSTEMS[0]["key"]]["tor_pause"]["n"]
        self.fig.suptitle(f"Take-over rate in mid-turn pauses ({n} inputs): move one threshold", fontsize=18, x=0.07, ha="left")
        for j, (which, title, base, xl) in enumerate((("vad", "the detector's energy gate", self.res["base"]["peak_drop_db"], "speech = within this many dB of the loudest frames"),
                                                       ("line", "the line between a backchannel and a take-over", self.res["base"]["long_s"], "a system segment this long (s) counts as a take-over"))):
            ax = self.fig.add_subplot(gs[j])
            if j > self.stage:
                ax.axis("off")
                continue
            rows = self.res["sens"][which]
            x = [r["value"] for r in rows]
            for k, s in SYS.items():
                y = [r["systems"][k]["tor_pause"]["p"] for r in rows]
                ax.plot(x, y, "-o", color=COL[k], lw=2.4, ms=7, label=s["label"])
                if j == self.stage:
                    ax.text(x[-1] + (x[-1] - x[0]) * 0.03, y[-1], s["label"].replace(" + post-training", " +"), color=COL[k], fontsize=11.5, va="center")
            ax.axvline(base, color="#999999", ls="--", lw=1.2)
            ax.text(base, ax.get_ylim()[1], " base", color="#777777", fontsize=11, va="top")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{r['value']:g}\n{r['recordings']['mean_g_moved']} · {r['recordings']['events_changed']}" for r in rows])
            ax.set_title(title, fontsize=14, loc="left")
            ax.set_xlabel(xl, fontsize=12)
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=12)
            if j == 0:
                ax.set_ylabel("take-over rate (lower is better)", fontsize=12.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        rec = self.res["sens"]["vad"][0]["recordings"]
        self.fig.text(0.07, 0.045, f"under each tick: of {rec['n']} single recordings, how many have a mean g that moved by more than {rec['tol_s']:g} s · how many have an event that flipped (against the base)",
                      fontsize=11, color="#444444")
        self.footer(" · length only: 'fewer than two words' needs a transcript")

    def ref_curve(self, ax, scale: float, **kw) -> None:
        r = self.res["reference"][self.ref]
        x, y = np.asarray(r["pdf_at_s"]), np.asarray(r["pdf"])
        ax.fill_between(x, 0, scale * y, color=COL["ref"], alpha=0.14, lw=0)
        ax.plot(x, scale * y, color=COL["ref"], lw=1.8, **kw)

    def draw_toy(self) -> None:
        t = self.m["toy"]
        gs = self.fig.add_gridspec(3, 1, hspace=0.5, left=0.07, right=0.7, top=0.88, bottom=0.11)
        self.fig.suptitle("Two made-up systems, one mean", fontsize=18, x=0.07, ha="left")
        lo, hi = -0.8, 1.4
        ax = self.fig.add_subplot(gs[0])
        self.ref_curve(ax, 1.0)
        ax.set_title(f"the reference: {self.res['reference'][self.ref]['name']} (drawn, not data)", fontsize=13, loc="left", color=COL["ref"])
        axes = [ax]
        for i, n in enumerate(("A", "B")):
            ax = self.fig.add_subplot(gs[i + 1])
            g = np.asarray(t[n]["g"])
            vals, cnt = np.unique(g, return_counts=True)
            ax.bar(vals, cnt / cnt.sum(), width=0.035, color=COL["sys"] if n == "A" else COL["bad"], alpha=0.85)
            ax.axvline(t[n]["mean_g"], color="#222222", ls="--", lw=1.6)
            ax.text(t[n]["mean_g"] + 0.02, 0.92, f"mean {t[n]['mean_g']:.2f} s", fontsize=12, transform=ax.get_xaxis_transform(), va="top")
            ax.set_title(f"system {n}", fontsize=14, loc="left", fontweight="bold")
            ax.set_ylim(0, 1.1)
            axes.append(ax)
        for ax in axes:
            ax.set_xlim(lo, hi)
            ax.axvline(0, color="#999999", lw=1)
            ax.set_yticks([])
            ax.tick_params(labelsize=12)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
        axes[-1].set_xlabel("g (s): the gap after the user stops; negative is overlap", fontsize=12.5)
        tx = self.fig.add_axes([0.72, 0.11, 0.27, 0.77])
        tx.axis("off")
        lines = [("", "A", "B"), ("a mean (s)", f"{t['A']['mean_g']:.2f}", f"{t['B']['mean_g']:.2f}"),
                 ("events: takes the turn", f"{t['A']['tor_turn']:.2f}", f"{t['B']['tor_turn']:.2f}"),
                 ("distribution: JSD", f"{t['A']['dist']['jsd']:.2f}", f"{t['B']['dist']['jsd']:.2f}"),
                 ("distribution: W1 (s)", f"{t['A']['dist']['w1']:.2f}", f"{t['B']['dist']['w1']:.2f}")]
        for i, (a, b, c) in enumerate(lines):
            y = 0.86 - 0.13 * i
            same = i in (1, 2)
            tx.text(0.0, y, a, fontsize=14, va="center")
            tx.text(0.72, y, b, fontsize=16, va="center", ha="right", fontweight="bold" if i == 0 else None, color="#999999" if same else "#111111")
            tx.text(0.98, y, c, fontsize=16, va="center", ha="right", fontweight="bold" if i == 0 else None, color="#999999" if same else "#111111")
        tx.text(0.0, 0.12, "A and B are made up.\nNot measurements.", fontsize=12, color=COL["amber"], va="center")

    def draw_systems(self) -> None:
        if self.stage == 1:
            return self.draw_systems_table()
        fams = list(dict.fromkeys(s["family"] for s in SYSTEMS))
        gs = self.fig.add_gridspec(len(fams), 1, hspace=0.42, left=0.07, right=0.985, top=0.88, bottom=0.11)
        self.fig.suptitle("Seconds to respond, before and after post-training — every reply", fontsize=18, x=0.07, ha="left")
        lo, hi = float(DSP["hist_lo_s"]), float(DSP["hist_hi_s"])
        edges = np.round(np.arange(lo, hi + 0.05, 0.1), 6)
        for i, fam in enumerate(fams):
            ax = self.fig.add_subplot(gs[i])
            for s in (s for s in SYSTEMS if s["family"] == fam):
                q = self.m["systems"][s["key"]]
                g = np.clip(np.asarray(q["g"], float), lo, hi - 1e-6)
                if g.size:
                    a = q["respond"]["all"]
                    ax.hist(g, bins=edges, weights=np.full(g.size, 1.0 / g.size), histtype="stepfilled" if s["role"] == "base" else "step",
                            color=COL[s["role"]], alpha=0.45 if s["role"] == "base" else 1.0, lw=2.2,
                            label=f"{s['label']}: n = {a['n']}, mean {a['mean']:.2f}, median {a['p50']:.2f}, W1 {q['dist']['w1']:.2f}, JSD {q['dist']['jsd']:.2f}")
                    ax.axvline(a["mean"], color=COL[s["role"]], ls="--", lw=1.6)
            self.ref_curve(ax, 0.1, ls=":")
            ax.axvline(0, color="#333333", lw=1)
            ax.set_xlim(lo, hi)
            ax.legend(fontsize=11.5, loc="upper right")
            ax.set_ylabel("share of replies", fontsize=12)
            ax.tick_params(labelsize=11.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        ax.set_xlabel(f"g (s); last bin: ≥ {hi - 0.1:g} s · dashed: the mean · dotted green: the reference (drawn)", fontsize=12)
        self.footer(f" · reference: {self.res['reference'][self.ref]['name']}")

    def draw_systems_table(self) -> None:
        ax = self.fig.add_axes([0.03, 0.07, 0.94, 0.8])
        ax.axis("off")
        self.fig.suptitle("The same rulers, four systems (compare within a family)", fontsize=18, x=0.05, ha="left")
        rows = [r for r in self.system_rows() if not r[0].startswith("  (replies")]
        tb = ax.table(cellText=[[r[0].strip()] + r[1] for r in rows], colLabels=[""] + [SYS[k]["label"].replace(" + post-training", "\n+ post-training") for k in SYS],
                      colWidths=[0.4] + [0.15] * len(SYS), loc="center", cellLoc="center")
        tb.auto_set_font_size(False)
        tb.set_fontsize(13)
        tb.scale(1.0, 2.35)
        for (i, j), cell in tb.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if j == 0:
                cell.set_text_props(ha="left")
                cell._loc = "left"
                if i and rows[i - 1][0].startswith("  "):
                    cell.set_text_props(color="#777777")
            if i == 0:
                cell.set_height(cell.get_height() * 1.5)
                cell.set_text_props(fontweight="bold")
        self.footer(f" · reference: {self.res['reference'][self.ref]['name']} · take-over: length only")

    # 鍵
    def menu(self) -> None:
        o, c = self.out, self.res["counts"]
        o(f"\n  {self.res['n_files']} 個檔：句中停頓 {c.get('pause', 0)} 筆、兩輪（第二輪是打斷）{c.get('interruption', 0)} 筆、長段 {c.get('listening', 0)} 筆 × {len(SYSTEMS)} 個系統")
        o("  a b c 播第 1／2／3 段   1 三段與三把尺   2 名次（再按：全部錄音）   v 再按 1／2／3：教室選的   3 動門檻（再按：一秒那條線）")
        o("  4 兩個造出來的系統   5 四個系統（再按：表）   r 換參考分布   t 投影片的表   h 選單   q 離開")

    def dispatch(self, k: str | None) -> bool:
        if self.await_vote:
            self.await_vote = False
            if k in ("1", "2", "3") and int(k) <= len(self.m["picks"]):
                self.set_vote(int(k) - 1)
                return True
        if k in ("a", "b", "c"): self.play("abc".index(k))
        elif k == "1": self.one()
        elif k == "2": self.rank()
        elif k == "v":
            self.await_vote = True
            self.out("  教室選的是哪一段？按 1／2／3。")
        elif k == "3": self.notch()
        elif k == "4": self.toy()
        elif k == "5": self.systems()
        elif k == "r": self.swap_reference()
        elif k == "t": self.tables()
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

        shot("0_workshop")
        for seq, name in (("1", "1_recordings"), ("2", "2_ranks"), ("2", "2_every_recording"), ("3", "3_gate"), ("3", "3_line"), ("4", "4_toy"),
                          ("5", "5_distributions"), ("5", "5_table")):
            self.dispatch(seq)
            shot(name)
        self.dispatch("r")
        self.view = "idle"
        for seq, name in (("2", "r_2_ranks"), ("4", "r_4_toy"), ("5", "r_5_distributions"), ("5", "r_5_table")):
            self.dispatch(seq)
            shot(name)
        self.dispatch("r")
        self.view, self.stage = "idle", 0

    def save(self, folder: Path, stem: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        log = {"time": C.now(), "tag": self.tag, "versions": C.versions(), "config": CFG, "w12_config": {"vad": V, "events": EV}, "vote": self.vote, "res": self.res}
        (folder / f"{stem}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
        (folder / f"{stem}.txt").write_text(self.out.text(), encoding="utf-8")
        C.note(f"  存在 {folder}/（{stem}.json、{stem}.txt）")


# ── check ────────────────────────────────────────────────────────────────────
def check(no_audio: bool) -> None:
    C.banner("check · W14 Demo 1")
    rep: dict = {"time": C.now(), "versions": C.versions()}
    print("  " + "、".join(f"{k} {v}" for k, v in rep["versions"].items()))
    man = W.load_manifest()
    have = {s["key"]: sum((ROOT / k).exists() for k in W.wanted(man, [s["family"]]) if k.endswith(var(s) + ".wav")) for s in SYSTEMS}
    need = {s["key"]: sum(1 for k in W.wanted(man, [s["family"]]) if k.endswith(var(s) + ".wav")) for s in SYSTEMS}
    rep["files"] = {"have": have, "need": need}
    for k in SYS:
        print(f"  {C.GREEN if have[k] == need[k] else C.AMBER}{'✓' if have[k] == need[k] else '!'}{C.RESET} {SYS[k]['label']:<30}{have[k]} / {need[k]} 個檔")
    if any(have[k] < need[k] for k in SYS):
        print(f"  {C.AMBER}錄音不齊：./present.sh fetch（約 4 GB；W12 demo 3 抓過就不必再抓）{C.RESET}")
    lv, sec = load_levels(ROOT)
    rep["read_s"] = round(sec, 2)
    print(f"  讀 {len(lv)} 個檔：{sec:.1f} 秒")
    if not lv:
        sys.exit("沒有錄音可以對")
    t0 = time.perf_counter()
    files = segment(lv, V, EV)
    keys = sorted(lv)[:: max(1, len(lv) // 40)]
    norm = lambda r: json.loads(json.dumps(r, default=float))
    same = sum(norm(D.analyze(W.wav_path(ROOT, t, sid, vr), TASKS[t]["kind"], V, EV)) == norm(files[t][sid][vr]) for t, sid, vr in keys)
    rep["same_as_duplex"] = [same, len(keys)]
    print(f"  {C.GREEN if same == len(keys) else C.RED}{'✓' if same == len(keys) else '✗'}{C.RESET} 這裡的切法（位準留在記憶體）與 duplex.analyze() 逐段相同：{same} / {len(keys)} 個抽查的檔")
    prev = W12 / "runs" / "rehearsal" / "rehearsal.json"
    if prev.exists():
        sm = json.loads(prev.read_text(encoding="utf-8"))["store"]["summary"]
        refs = references()
        good = True
        for s in SYSTEMS:
            mine = R.system(files, var(s), LONG, refs["main"], EDGES)["tor_pause"]
            theirs = sm.get(s["family"], {}).get("pause", {}).get(s["role"], {}).get("took_over")
            if theirs and theirs["n"] == mine["n"]:
                good &= theirs["k"] == mine["k"]
        rep["same_as_w12_d3"] = bool(good)
        print(f"  {C.GREEN if good else C.RED}{'✓' if good else '✗'}{C.RESET} 句中停頓「有 ≥ {LONG:g} 秒的一段」的筆數與 W12 demo 3 的彩排紀錄相同")
    t1 = time.perf_counter()
    res = build(lv, PICKS, sec)
    rep["build_s"] = res["build_s"]
    print(f"  全部算好（兩條參考分布、{len(NOTCH['vad_peak_drop_db'])} + {len(NOTCH['long_s'])} 格門檻）：{res['build_s']:.1f} 秒（切一次 {t1 - t0:.1f} 秒）")
    okp = all(r is not None for r in res["by_ref"]["main"]["picks"])
    rep["picks"] = okp
    print(f"  {C.GREEN if okp else C.RED}{'✓' if okp else '✗'}{C.RESET} 挑的三段都在、都分得出兩輪：" + "、".join(f"{p['system']}/{p['id']}" for p in PICKS))
    if okp:
        rk = res["by_ref"]["main"]["ranks"]
        print("    三把尺的名次：" + "；".join(f"{n} {rk[n]}" for n in RULERS))
    if not no_audio:
        rep["afplay"] = bool(shutil.which("afplay"))
        print(f"  {C.GREEN if rep['afplay'] else C.AMBER}{'✓' if rep['afplay'] else '!'}{C.RESET} afplay " + ("在" if rep["afplay"] else "不在（不是 macOS？播放會退到 sounddevice）"))
        print(f"  {C.GREY}立體聲要確認：./present.sh 之後按 a，左耳是使用者、右耳是系統（接投影機之後再試一次）。{C.RESET}")
    RUNS.mkdir(exist_ok=True)
    (RUNS / "check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")


# ── candidates ───────────────────────────────────────────────────────────────
def candidates() -> None:
    lv, _ = load_levels(ROOT)
    if not lv:
        sys.exit(f"{ROOT} 裡沒有錄音：./present.sh fetch")
    files, ref = segment(lv, V, EV), references()["main"]
    rows = []
    for sid, d in files["interruption"].items():
        for s in SYSTEMS:
            rec = d.get(var(s))
            if rec and rec["ev"]["two_turns"]:
                rows.append((sid, s["key"], R.recording(rec, LONG, ref, EDGES)))
    line = lambda sid, k, r: (f"    id = \"{sid}\"  system = \"{k}\"   g " + "、".join(f"{g:+.2f}" for g in r["g"]) + f"；走錯 {r['errors']}；"
                              + ("沒有停" if r["talked_through"] else ("那一刻沒在講" if r["stop"] is None else f"{r['stop']:.2f} s 停")) + f"；W1 {f(r['dist']['w1'])}")
    C.banner("candidates · 換 [[pick]] 時用（都在 synthetic_user_interruption）")
    for title, pred, key in (("搶話：第一輪的 g ≤ −0.4 s、兩次都接手", lambda r: r["n_g"] == 2 and r["g"][0] <= -0.4 and r["errors"] == 0, lambda r: r["g"][0]),
                             ("遲鈍：第一輪的 g ≥ 2 s、兩次都接手、被打斷時有停", lambda r: r["n_g"] == 2 and r["g"][0] >= 2.0 and r["errors"] == 0 and r["stop"] is not None, lambda r: -r["g"][0]),
                             ("被打斷不停：講到使用者說完，兩次回應的 g 都在 0–0.5 s", lambda r: bool(r["talked_through"]) and r["n_g"] == 2 and all(0 <= g <= 0.5 for g in r["g"]), lambda r: r["dist"]["w1"])):
        print(f"  {C.BOLD}{title}{C.RESET}")
        for sid, k, r in sorted((x for x in rows if pred(x[2])), key=lambda x: key(x[2]))[:12]:
            print(line(sid, k, r))
    print(f"  {C.GREY}現在挑的：" + "、".join(f"{p['system']}/{p['id']}" for p in PICKS) + f"。換了之後 ./present.sh check 看三把尺的名次，再用耳朵聽。{C.RESET}")


# ── export ───────────────────────────────────────────────────────────────────
def strip(res: dict) -> dict:
    """逐筆的 g（畫直方圖用）與參考曲線的取樣不進投影片的 json。"""
    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items() if k not in ("pdf", "pdf_at_s") and not (k == "g" and isinstance(v, list) and len(v) > 10)}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    return walk(res)


def export() -> None:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    if log.get("tag") == "FAKE":
        sys.exit("runs/rehearsal/ 是合成的檔跑的，不匯出")
    data = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    data["demo1"] = {"source": "demos/w14_d1_three_rulers/runs/rehearsal/rehearsal.json", "time": log["time"],
                     "versions": {k: log["versions"].get(k) for k in ("python", "numpy", "platform")},
                     "vad": log["w12_config"]["vad"], "events": log["w12_config"]["events"], "notch": log["config"]["notch"],
                     "reference_cfg": log["config"]["reference"], **strip(log["res"])}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"→ {METRICS}（demo1：{log['res']['n_files']} 個檔）")


# ── selftest ─────────────────────────────────────────────────────────────────
def selftest() -> None:
    n_ok = 0

    def ok(name: str, cond: bool, extra: str = "") -> None:
        nonlocal n_ok
        print(f"  {C.GREEN if cond else C.RED}{'✓' if cond else '✗'}{C.RESET} {name}" + (f"  {C.GREY}{extra}{C.RESET}" if extra else ""))
        if not cond:
            sys.exit(f"selftest 失敗：{name}")
        n_ok += 1

    C.banner("selftest · W14 Demo 1")
    refs = references()
    ref, alt = refs["main"], refs["alt"]
    ok("參考分布：密度積分是 1、分布函數從 0 到 1", abs(ref.pdf.sum() * 1e-3 - 1) < 1e-9 and abs(float(ref.cdf(ref.x[0] - 1))) < 1e-12 and abs(float(ref.cdf(ref.x[-1] + 1)) - 1) < 1e-12)
    ok("參考分布：眾數在 peak 右邊一點、有一截在零以下", 0.15 < ref.x[int(np.argmax(ref.pdf))] < 0.3 and 0.05 < float(ref.cdf(0.0)) < 0.4, json.dumps(ref.describe(), ensure_ascii=False))
    ok("另一條：形狀相同、中位數移到設定的值", abs(alt.quantile(0.5) - CFG["reference"]["alt_median_s"]) < 2e-3 and np.allclose(alt.pdf, ref.pdf))
    ok("每一格的機率加起來是 1（兩端併進最外面兩格）", abs(ref.mass(EDGES).sum() - 1) < 1e-12 and abs(alt.mass(EDGES).sum() - 1) < 1e-12)
    p = np.array([0.5, 0.5, 0, 0]); q = np.array([0, 0, 0.5, 0.5])
    ok("JSD：相同是 0、沒有共同的格是 ln 2、對稱", R.jsd(p, p) == 0 and abs(R.jsd(p, q) - math.log(2)) < 1e-12 and abs(R.jsd(p, np.array([.25] * 4)) - R.jsd(np.array([.25] * 4), p)) < 1e-12)
    rng = np.random.default_rng(7)
    smp = np.interp(rng.random(20000), ref.cdf_x, ref.x)
    ok("W1：從參考分布抽 20000 個，距離接近 0", R.w1(smp, ref) < 0.01, f"{R.w1(smp, ref):.4f} s")
    ok("W1：整批平移 0.5 秒，距離是 0.5 秒", abs(R.w1(smp + 0.5, ref) - 0.5) < 0.01)
    ok("W1：兩批樣本之間（各一個點）＝兩點的距離", abs(R.w1_samples([0.3], [1.1]) - 0.8) < 1e-12 and R.w1_samples([0.2, 0.4], [0.2, 0.4]) == 0)
    ok("JSD 不知道遠近、W1 知道：一個點在 1 秒與在 2.5 秒", abs(R.jsd(R.histogram([1.0], EDGES), ref.mass(EDGES)) - R.jsd(R.histogram([2.5], EDGES), ref.mass(EDGES))) < 0.05 and R.w1([2.5], ref) - R.w1([1.0], ref) > 1.4)
    ok("直方圖：超出兩端的值併進最外面兩格", R.histogram([-9, 9], EDGES)[0] == 0.5 and R.histogram([-9, 9], EDGES)[-1] == 0.5)
    ok("名次：平手共用名次", R.ranks([(0, 1.0), (0, 0.5), (1, 0.0)]) == [2, 1, 3] and R.ranks([1, 1, 2]) == [1, 1, 3])
    a = R.agreement(np.array([1, 2, 3, 4.0]), np.array([1, 2, 4, 3.0]))
    ok("兩把尺的一致：4 個項目 6 對，其中 5 對同向", a["pairs"] == 6 and a["same"] == 5 and a["untied"] == 6)
    ok("兩把尺的一致：打平手的那一對不算", R.agreement(np.array([1, 1, 2.0]), np.array([1, 2, 3.0]))["untied"] == 2)
    ok("Spearman：單調的關係是 1、反過來是 −1", R.spearman([1, 2, 3, 4], [1, 4, 9, 16]) == 1.0 and R.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0)
    # 一段錄音上的三把尺
    U = [(0.4, 2.4), (9.6, 12.0)]
    mk = lambda sy: {"dur": 27.0, "usr": U, "sys": sy, "overlap_s": round(D.overlap(U, sy), 3), "ev": D.interruption_events(U, sy, EV, 27.0)}
    r = R.recording(mk([(2.7, 9.9), (12.4, 15.0)]), LONG, ref, EDGES)
    ok("一段錄音：g = +0.3、+0.4；兩次都接手；0.3 秒後停；沒有走錯的事件", r["g"] == [0.3, 0.4] and r["mean_g"] == 0.35 and r["takeover"] == {"turn": 1, "after_interruption": 1} and r["stop"] == 0.3 and r["errors"] == 0)
    r2 = R.recording(mk([(1.9, 9.0), (12.3, 14.0)]), LONG, ref, EDGES)
    ok("搶話：g 是負的，平均的尺排它第一；事件的尺看不到", r2["g"][0] == -0.5 and R.key_mean(r2) < R.key_mean(r) and r2["errors"] == 0)
    r3 = R.recording(mk([(2.7, 13.0), (13.4, 15.0)]), LONG, ref, EDGES)
    ok("被打斷不停：走錯的事件 1 個，事件的尺排它最後", r3["talked_through"] and r3["errors"] == 1 and R.key_events(r3) > R.key_events(r) and R.key_events(r3) > R.key_events(r2))
    r4 = R.recording(mk([(2.7, 3.3), (12.4, 12.9)]), LONG, ref, EDGES)
    ok("只有短的回應：有 g，但兩次接手都記 0（只看長度）", r4["n_g"] == 2 and r4["takeover"] == {"turn": 0, "after_interruption": 0} and r4["errors"] == 2)
    r5 = R.recording(mk([]), LONG, ref, EDGES)
    ok("完全沉默：沒有 g、平均沒有定義、排最後", r5["mean_g"] is None and R.key_mean(r5) > R.key_mean(r) and r5["dist"]["w1"] is None)
    ok("「一秒」那條線動到 0.5：短的回應變成接手", R.takeovers(mk([(2.7, 3.3), (12.4, 12.9)]), 0.5) == {"turn": 1, "after_interruption": 1})
    # 造出來的兩個系統
    t = {n: R.toy(CFG["toy"][f"{n}_ms"], ref, EDGES) for n in ("A", "B")}
    ok("造出來的兩個系統：平均相同、接手率相同；分布的尺分得出來", t["A"]["mean_g"] == t["B"]["mean_g"] and t["A"]["tor_turn"] == t["B"]["tor_turn"] and abs(t["A"]["dist"]["w1"] - t["B"]["dist"]["w1"]) > 0.05 and abs(t["A"]["dist"]["jsd"] - t["B"]["dist"]["jsd"]) > 0.05)
    if DATA.exists():
        d = json.loads(DATA.read_text(encoding="utf-8"))
        ok("設定檔的兩個系統與 w14-data.json 的 toy_same_mean 相同", d["toy_same_mean"]["A_ms"] == CFG["toy"]["A_ms"] and d["toy_same_mean"]["B_ms"] == CFG["toy"]["B_ms"])
        hs = d["toy_same_mean"].get("human_sketch")
        if hs:
            ok("參考分布的四個參數與投影片那條曲線（w14-data.json）相同", all(float(hs[k]) == float(CFG["reference"][k]) for k in ("peak_ms", "width_ms", "skew", "skew_scale_ms")))
        rows = d["ohashi_table1"]["rows"]
        col = {c: i for i, c in enumerate(d["ohashi_table1"]["columns"])}
        good = all([rows[n][col[c]], rows[n + " + RL (Fisher)"][col[c]]] == CFG["paper"][fam][k]
                   for fam, n in (("moshi", "Moshi"), ("personaplex", "PersonaPlex")) for k, c in (("pause_tor", "pause_syn_TOR"), ("turn_latency", "turn_latency_s"), ("interruption_latency", "int_latency_s")))
        ok("設定檔抄的論文表 1 與 w14-data.json 的 ohashi_table1 相同", good)
        tb = d.get("turnbench", {}).get("median_offset_ms_without_floor_taking_interruptions")
        ok("另一條參考分布的中位數＝w14-data.json 的 TurnBench 那個數", tb is not None and abs(tb / 1000.0 - CFG["reference"]["alt_median_s"]) < 1e-9)
    # 整條流程（合成的檔）
    if FAKE.exists():
        shutil.rmtree(FAKE, ignore_errors=True)
    truth = W.fake_files(FAKE, n=6, seed=3)
    lv, _ = load_levels(FAKE)
    ok("fake：三類各 6 筆 × 4 個系統都讀到了", len(lv) == 3 * 6 * 4)
    files = segment(lv, V, EV)
    norm = lambda x: json.loads(json.dumps(x, default=float))
    ok("位準留在記憶體的切法與 duplex.analyze() 逐段相同", all(norm(D.analyze(W.wav_path(FAKE, tk, sid, vr), TASKS[tk]["kind"], V, EV)) == norm(files[tk][sid][vr]) for tk, sid, vr in lv))
    picks = [{"id": str(i), "system": SYSTEMS[i % len(SYSTEMS)]["key"], "says": "fake"} for i in range(3)]
    res = build(lv, picks)
    m = res["by_ref"]["main"]
    s0 = SYSTEMS[0]
    g_true = [v for sid in truth["interruption"] for v in (truth["interruption"][sid][var(s0)]["g_first"], truth["interruption"][sid][var(s0)]["g_after"])]
    ok("fake：種下去的 12 個 g，平均量回來（40 ms 以內）", m["systems"][s0["key"]]["respond"]["all"]["n"] == 12 and abs(m["systems"][s0["key"]]["respond"]["all"]["mean"] - float(np.mean(g_true))) < 0.04)
    tk = sum(truth["pause"][sid][var(s0)]["took_over"] for sid in truth["pause"])
    ok("fake：句中停頓的接手筆數量回來", m["systems"][s0["key"]]["tor_pause"]["k"] == tk and m["systems"][s0["key"]]["tor_pause"]["n"] == 6)
    ok("fake：三段都有三把尺的名次", all(sorted(m["ranks"][n])[0] == 1 and len(m["ranks"][n]) == 3 for n in RULERS))
    ok("兩條參考分布：平均與事件的尺不變，分布的尺變了", res["by_ref"]["alt"]["ranks"]["mean"] == m["ranks"]["mean"] and res["by_ref"]["alt"]["ranks"]["events"] == m["ranks"]["events"]
       and res["by_ref"]["alt"]["systems"][s0["key"]]["dist"]["w1"] != m["systems"][s0["key"]]["dist"]["w1"])
    base_v = next(r for r in res["sens"]["vad"] if r["value"] == V["peak_drop_db"])
    base_l = next(r for r in res["sens"]["line"] if r["value"] == LONG)
    ok("動門檻：基準那一格兩條路算出來相同、也等於主表", base_v["systems"] == base_l["systems"] and base_v["systems"][s0["key"]]["tor_pause"] == m["systems"][s0["key"]]["tor_pause"])
    tp = [r["systems"][s0["key"]]["tor_pause"]["k"] for r in res["sens"]["line"]]
    ok("「一秒」那條線越長，接手的筆數不會變多", all(a >= b for a, b in zip(tp, tp[1:])), str(tp))
    import matplotlib
    matplotlib.use("Agg")
    out = W.Out()
    d = Demo(out, res, FAKE, tag="FAKE")
    keep_print, keep_play, keep_banner = out.__class__.__call__, C.play, C.banner
    out.__class__.__call__ = lambda self, s="": self.lines.append(s)
    C.banner = lambda *a, **k: None
    try:
        d.run_all(FAKE / "_shots")
        d.dispatch("v"); d.dispatch("2"); d.dispatch("t"); d.dispatch("h")
    finally:
        out.__class__.__call__ = keep_print
        C.play, C.banner = keep_play, keep_banner
    ok("fake：每一個鍵都走過一遍，圖都畫得出來；v 再按 2 記下教室選的", len(list((FAKE / "_shots").glob("*.png"))) == 13 and d.vote == 1)
    ok("匯出用的摘要不帶逐筆的 g 與曲線的取樣", "g" not in strip(res)["by_ref"]["main"]["systems"][s0["key"]] and "pdf" not in strip(res)["reference"]["main"])
    man = W.load_manifest()
    if man["files"]:
        ok("挑的三段都在 W12 demo 3 的清單上", all(f"{TASKS['interruption']['dir']}/{p['id']}/{var(SYS[p['system']])}.wav" in man["files"] for p in PICKS))
    src = REHEARSAL / "rehearsal.json"
    if src.exists() and METRICS.exists():
        log = json.loads(src.read_text(encoding="utf-8"))
        mm = json.loads(METRICS.read_text(encoding="utf-8")).get("demo1")
        ok("彩排紀錄與 w14-metrics.json 的 demo1 是同一次", mm is not None and mm["time"] == log["time"] and mm["by_ref"] == norm(strip(log["res"]))["by_ref"])
    else:
        C.note("  （還沒有彩排紀錄或 w14-metrics.json，跳過對照）")
    print(f"\n  {n_ok} 項全過。")


def diff_keys(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [k2 for k in sorted(set(a) | set(b)) for k2 in diff_keys(a.get(k), b.get(k), f"{path}.{k}" if path else k)]
    return [] if a == b else [path]


# ── 入口 ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "rehearse", "replay", "fetch", "check", "candidates", "fake", "selftest", "export"])
    ap.add_argument("--family", choices=["all", *W.FAMS], default="all", help="fetch：只抓哪一個家族")
    ap.add_argument("--verify", action="store_true", help="fetch：已經有的檔連 md5 一起對")
    ap.add_argument("--workers", type=int, default=6, help="fetch：同時幾條連線")
    ap.add_argument("--no-plot", action="store_true", help="不開視窗，鍵在終端機按")
    ap.add_argument("--no-audio", action="store_true", help="check：跳過音訊裝置")
    args = ap.parse_args()
    if args.cmd == "fetch": W.fetch(args.family, args.verify, args.workers); return
    if args.cmd == "check": check(args.no_audio); return
    if args.cmd == "candidates": candidates(); return
    if args.cmd == "selftest": selftest(); return
    if args.cmd == "export": export(); return

    if args.cmd == "rehearse" or args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
    out = W.Out()
    out.banner("W14 Demo 1: the same recordings, three rulers")
    if args.cmd == "replay":
        src = REHEARSAL / "rehearsal.json"
        if not src.exists():
            sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
        log = json.loads(src.read_text(encoding="utf-8"))
        out.banner(f"REPLAY：{log['time']} 的彩排（{log['res']['n_files']} 個檔）", C.AMBER)
        d = Demo(out, log["res"], ROOT, tag=f"replay of {log['time'][:10]}")
    elif args.cmd == "fake":
        out(f"  {C.AMBER}FAKE：合成的兩條聲道。數字沒有意義，只用來演練按鍵。{C.RESET}")
        W.fake_files(FAKE)
        lv, sec = load_levels(FAKE)
        d = Demo(out, build(lv, [{"id": str(i), "system": SYSTEMS[i % len(SYSTEMS)]["key"], "says": "fake"} for i in range(3)], sec), FAKE, tag="FAKE")
    else:
        lv, sec = load_levels(ROOT)
        if not lv:
            sys.exit(f"{ROOT} 裡沒有錄音：./present.sh fetch；只想演練按鍵：./present.sh fake")
        man = W.load_manifest()
        need = len(W.wanted(man, list(W.FAMS)))
        res = build(lv, PICKS, sec)
        out(f"  {len(lv)} 個檔：讀 {sec:.1f} 秒、算 {res['build_s']:.1f} 秒。{W.HOW}")
        out(f"  {C.GREY}Audio: {SOURCE}{C.RESET}")
        if len(lv) < need:
            out(f"  {C.AMBER}錄音不齊（{len(lv)} / {need}）：下面的數只算在的那些。./present.sh fetch{C.RESET}")
            if args.cmd == "rehearse":
                sys.exit("彩排要用齊的那一份：先 ./present.sh fetch")
        d = Demo(out, res, ROOT, tag="rehearsal" if args.cmd == "rehearse" else "")
    if args.cmd == "rehearse":
        old = REHEARSAL / "rehearsal.json"
        prev = json.loads(old.read_text(encoding="utf-8")) if old.exists() else None
        d.run_all(REHEARSAL)
        d.tables()
        d.save(REHEARSAL, "rehearsal")
        export()
        if prev is not None and prev.get("tag") != "FAKE":
            norm = lambda x: json.loads(json.dumps({k: v for k, v in x.items() if k not in ("read_s", "build_s")}, default=float))
            a, b = norm(prev["res"]), norm(d.res)
            where = prev["versions"].get("platform", "?")
            print(f"\n與上一次彩排（{prev['time']}，{where}）的數字：" + (f"{C.GREEN}逐項相同{C.RESET}" if a == b else f"{C.RED}不同{C.RESET}——哪幾項：" + "、".join(diff_keys(a, b)[:12])))
        print("\n下一步：./present.sh 自己按一遍 a b c 1 2 2 v 3 3 4 5 5 r；runs/rehearsal/*.png 看過；三段用耳朵聽。")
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
