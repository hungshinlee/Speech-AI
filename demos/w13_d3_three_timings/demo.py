# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W13 demo 3：三種時序，一把尺（投影片 p70–p72；p69 是它要驗證的預測，p73 的投票接著它問）。

同一把尺——W12 demo 3 的偵測器，加上 timing.py 的定義——量三樣東西：

  (a) 腳本的   一段寫好的文字對話（dialogue.toml），兩個合成的聲音輪流念，句與句之間的空白照腳本放：
               一版固定 200 ms，一版每次從一個範圍裡抽。拼成雙軌之後才量。
  (b) 模型的   一個全雙工模型和事先錄好的輸入對話的錄音（W12 demo 3 量過的那一批；這裡讀它存下來的語音段）。
  (c) 人的     不是這裡量的：論文裡的數字（literature.toml），量法不同。

  show       課堂：把兩版腳本對話拼起來、量一遍，視窗裡單鍵操作。離開時存 runs/live/<時間>/（不進版控）
  rehearse   課前：不互動，同樣量一遍，圖、數字、紀錄存 runs/rehearsal/（進版控 = 現場的退路），並匯出到投影片的 json
             --preview 寫到 runs/preview/、不匯出
  replay     現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵、同樣的畫面，不重量
  fetch      確認合成器的權重與兩個 voice 在快取裡（要網路）
  tts        合成 dialogue.toml 的每一句 → audio/utt/（進版控）；之後的每一步都不再需要合成器
  check      課前體檢：版本、句子齊不齊、W12 demo 3 的語音段、量到的空隙對腳本給的、音訊裝置 → runs/check.json
  measure    用同一把尺量任何一個雙軌的 WAV：measure <檔>
  fake       沒有合成的聲音也能演練：替身（畫面標明；數字沒有意義）
  selftest   不需要聲音：尺的定義、拼接、文獻的數字、fake 整條流程；有彩排紀錄時對 w13-metrics.json
  export     runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w13/w13-metrics.json（鍵 demo3）

視窗裡的鍵（順序照投影片 p72 講稿的【操作】）：
  1  腳本的（固定 200 ms）：播，畫兩條聲道誰在出聲，每一次換人標上 g
  2  三個分布畫在同一條 g 的數線上：腳本的兩版、模型的、文獻裡人的
  3  短回應每分鐘幾次、兩個人同時出聲佔多少時間、g 小於零的佔幾成
  r  腳本的（隨機抽的那一版）     m  模型的一筆錄音     n  每分鐘幾次、幾秒（對 dGSLM 的表 2）
  k  模型的數字依錄音的類別分開   b  base ↔ 後訓練     f  換模型家族
  t  表（p72 的四列）   g  現場重量腳本的那一段   p  再播   h  選單   q  離開
  播放不擋鍵盤：開始播之後按任何一個鍵就停。

數字的定義（timing.py）：
  語音段／IPU        W12 demo 3 的能量偵測器：短於 80 ms 的丟掉、短於 200 ms 的空隙補起來
  g                  換人說話時，下一個人開始的時刻 − 前一個人停止的時刻；正的是 gap，負的是 overlap
  pause／gap         沉默的前後是同一個人／不同的人
  短回應             短於 1 秒、落在對方的話裡的一段（對方正在講，或對方剛講完、接下來開口的也是對方）
  模型的             只數「換成模型說」的那些 g 與模型自己的短回應——另一邊是事先錄好的，不會反應
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
import warnings
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMOS = HERE.parent
sys.path.insert(0, str(DEMOS))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import timing as T  # noqa: E402

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
LIT = tomllib.loads((HERE / "literature.toml").read_text(encoding="utf-8"))
DLG = tomllib.loads((HERE / "dialogue.toml").read_text(encoding="utf-8"))
TURNS: list[str] = DLG["turns"]
RUNS = HERE / "runs"
REHEARSAL = RUNS / "rehearsal"
FAKE = RUNS / "_fake"
BUILD = RUNS / "_build"
UTT = HERE / "audio" / "utt"
TTS_JSON = HERE / "audio" / "tts.json"
ASSETS = (DEMOS.parent / "slides" / "assets" / "w13").resolve()
METRICS = ASSETS / "w13-metrics.json"
W12 = (HERE / CFG["ruler"]["w12"]).resolve()
SEGMENTS = W12 / CFG["ruler"]["segments"]
MEDIA = (HERE / CFG["ruler"]["media"]).resolve()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = load_module("w12_duplex", W12 / "duplex.py")                      # the ruler's detector: the same file W12 demo 3 runs
W12CFG = tomllib.loads((W12 / "demo_config.toml").read_text(encoding="utf-8"))
V = W12CFG["vad"]
LONG = float(W12CFG["events"]["long_s"])
FAMS: dict = W12CFG["family"]
TASKS: dict = W12CFG["tasks"]
ROLES = ("base", "post")
TTS, SCR, DSP, MOD = CFG["tts"], CFG["script"], CFG["display"], CFG["model"]
SR = int(TTS["sr"])
DIG = int(DSP["digits"])
MODES = ("fixed", "drawn")
MODE_EN = {"fixed": f"scripted · every pause {SCR['fixed_s'] * 1000:.0f} ms",
           "drawn": f"scripted · pauses drawn from {SCR['drawn_lo_s'] * 1000:.0f}–{SCR['drawn_hi_s'] * 1000:.0f} ms"}
MODE_ZH = {"fixed": f"腳本的（固定 {SCR['fixed_s'] * 1000:.0f} ms）", "drawn": f"腳本的（{SCR['drawn_lo_s'] * 1000:.0f}–{SCR['drawn_hi_s'] * 1000:.0f} ms 裡抽）"}
ROLE_EN = {"base": "base", "post": "post-trained"}
ROLE_ZH = {"base": "base", "post": "後訓練"}
HOW = (f"one ruler: energy gate ({V['win_ms']:g} ms RMS every {V['hop_ms']:g} ms; segments ≥ {V['min_speech_ms']:g} ms, gaps < {V['min_gap_ms']:g} ms bridged), "
       f"short reply < {LONG:g} s")
SRC_MODEL = "Ohashi et al., EMNLP 2026 (arXiv:2606.11167) · kyutai/interactivity-alignment-samples · CC BY-NC 4.0"
COL = {"a": "#1f7a4d", "b": "#1f4e9c", "ov": "#c0392b", "fixed": "#c0392b", "drawn": "#e8a33d", "model": "#1f4e9c", "people": "#1f7a4d", "grey": "#7f8c8d"}


def f(v, d: int = DIG, unit: str = "") -> str:
    return "—" if v is None else f"{v:.{d}f}{unit}"


def pct(v, d: int = 0) -> str:
    return "—" if v is None else f"{100 * v:.{d}f}%"


def ms(v) -> str:
    return "—" if v is None else f"{1000 * v:+.0f}"


class Out:
    def __init__(self, quiet: bool = False):
        self.lines: list[str] = []
        self.quiet = quiet

    def __call__(self, s: str = "") -> None:
        if not self.quiet:
            print(s)
        self.lines.append(s)

    def banner(self, s: str, color: str = C.BLUE) -> None:
        if not self.quiet:
            C.banner(s, color)
        self.lines += ["", "─" * 72, s, "─" * 72]

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def versions() -> dict:
    return C.versions()


# ── 聲音的讀寫 ────────────────────────────────────────────────────────────────
def read_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path} must be a 16-bit mono WAV")
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0, sr


def write_stereo(path: Path, x: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def voice_of(i: int) -> str:
    return TTS["voice_a"] if i % 2 == 0 else TTS["voice_b"]


def utt_path(folder: Path, i: int) -> Path:
    return folder / f"{i + 1:02d}_{voice_of(i)}.wav"


def text_hash() -> str:
    return hashlib.sha256(json.dumps([TURNS, TTS["voice_a"], TTS["voice_b"], TTS["lang_code"]], ensure_ascii=False).encode()).hexdigest()[:16]


# ── (a) 腳本的 ────────────────────────────────────────────────────────────────
def measure_stereo(path: Path) -> dict:
    """The ruler on one two-channel file: channel 0 is speaker a, channel 1 is speaker b."""
    a, b, sr = D.read_stereo(path)
    sa, sb = D.activity(a, sr, V), D.activity(b, sr, V)
    dur = len(a) / sr
    return {"file": path.name, "sr": sr, "a": sa, "b": sb, "tally": T.tally(sa, sb, dur, LONG)}


def build_scripted(uttdir: Path, outdir: Path, out=print) -> dict:
    """Lay the utterances out twice (fixed pauses, drawn pauses), write the two stereo files, measure them."""
    utts, spans = [], []
    for i in range(len(TURNS)):
        p = utt_path(uttdir, i)
        if not p.exists():
            sys.exit(f"沒有 {p}。先跑 ./present.sh tts（或 ./present.sh fake 演練）")
        x, sr = read_mono(p)
        if sr != SR:
            sys.exit(f"{p} 的取樣率是 {sr}，設定檔寫 {SR}")
        segs = D.activity(x, sr, V)
        if not segs:
            sys.exit(f"{p} 裡偵測不到語音")
        utts.append(x)
        spans.append((segs[0][0], segs[-1][1]))
    res = {}
    for mode in MODES:
        gaps = T.draw_gaps(len(utts) - 1, mode, SCR)
        stereo, starts = T.assemble(utts, spans, gaps, SR, SCR["lead_s"], SCR["tail_s"])
        path = outdir / f"scripted_{mode}.wav"
        write_stereo(path, stereo, SR)
        m = measure_stereo(path)
        got = [r["g"] for r in m["tally"]["g"]]
        err = [round(g - s, 3) for g, s in zip(got, gaps)] if len(got) == len(gaps) else None
        res[mode] = {**m, "label": MODE_EN[mode], "gaps_script": gaps, "starts": starts, "turns": len(utts),
                     "gap_error": err, "pooled": T.pool([m["tally"]])}
        out(f"  {MODE_ZH[mode]}：{len(utts)} 句、{m['tally']['dur']:.1f} 秒；量到 {len(got)} 次換人"
            + (f"，與腳本給的空白最多差 {1000 * max(abs(e) for e in err):.0f} ms" if err else "（和句數對不上——看鍵 g）"))
    return res


def fake_utterances(folder: Path) -> None:
    """Stand-in utterances: noise bursts whose length follows the text, with a short silence at each comma."""
    rng = np.random.default_rng(int(CFG["fake"]["seed"]))
    folder.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(TURNS):
        pieces = [np.zeros(int(0.12 * SR))]
        for part in [p for p in text.replace("？", "，").replace("。", "，").split("，") if p]:
            n = int((0.22 * len(part) + 0.2) * SR)
            env = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.03 * SR))
            pieces += [0.15 * env * rng.standard_normal(n), 1e-4 * rng.standard_normal(int(0.28 * SR))]
        C.save_wav(utt_path(folder, i), np.concatenate(pieces), SR)


# ── (b) 模型的 ────────────────────────────────────────────────────────────────
def model_store(out=print) -> dict:
    """The ruler on the segments W12 demo 3 stored for every recording. Speaker a = the pre-recorded input, b = the model."""
    if not SEGMENTS.exists():
        sys.exit(f"沒有 {SEGMENTS}。先在 W12 demo 3 跑 ./present.sh rehearse（那一個資料夾的 runs/rehearsal/ 進了版控）")
    rows = [json.loads(line) for line in SEGMENTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    res: dict = {"n_files": len(rows), "families": {}, "example": None}
    for fam, fc in FAMS.items():
        res["families"][fam] = {"label": fc["label"], "note": fc.get("note", ""), "roles": {}}
        for role in ROLES:
            mine = [r for r in rows if r["variant"] == fc[role]]
            tall = {t: [T.tally([tuple(s) for s in r["usr"]], [tuple(s) for s in r["sys"]], r["dur"], LONG) for r in mine if r["task"] == t] for t in TASKS}
            every = [x for t in TASKS for x in tall[t]]
            res["families"][fam]["roles"][role] = {"variant": fc[role], "pooled": T.pool(every, to="b"),
                                                   "by_task": {t: {k: v for k, v in T.pool(tall[t], to="b").items() if k != "g"} for t in TASKS}}
    ex = next((r for r in rows if r["task"] == MOD["example_task"] and r["id"] == str(MOD["example_id"]) and r["variant"] == FAMS[MOD["family"]]["base"]), None)
    if ex is not None:
        res["example"] = {"task": ex["task"], "id": ex["id"], "variant": ex["variant"], "dur": ex["dur"], "a": ex["usr"], "b": ex["sys"],
                          "tally": T.tally([tuple(s) for s in ex["usr"]], [tuple(s) for s in ex["sys"]], ex["dur"], LONG)}
    p = res["families"][MOD["family"]]["roles"]["base"]["pooled"]
    out(f"  模型的：{len(rows)} 個檔的語音段（W12 demo 3 存的）；{FAMS[MOD['family']]['label']} base：{p['files']} 筆、{p['minutes']:.0f} 分鐘、{p['g_stats']['n']} 次換成模型說")
    return res


def analyse(uttdir: Path, outdir: Path, out=print, tag: str = "") -> dict:
    t0 = time.perf_counter()
    scripted = build_scripted(uttdir, outdir, out)
    model = model_store(out)
    tts = json.loads(TTS_JSON.read_text(encoding="utf-8")) if (TTS_JSON.exists() and uttdir == UTT) else {"stand_in": True}
    out(f"  拼接加量測 {time.perf_counter() - t0:.1f} 秒。")
    return {"how": HOW + ("; STAND-IN utterances" if tts.get("stand_in") else ""), "long_s": LONG, "vad": V, "turns": TURNS,
            "voices": [TTS["voice_a"], TTS["voice_b"]], "scripted": scripted, "model": model, "lit": LIT, "tts": tts, "source_model": SRC_MODEL, "tag": tag}


# ── 表 ───────────────────────────────────────────────────────────────────────
def people_cells() -> dict:
    he = LIT["heldner_edlund_2010"]["corpora"]
    gt = LIT["dgslm_table2"]["ground_truth"]
    med = [c["median_ms"] for c in he.values()]
    sd = [c["sd_ms"] for c in he.values()]
    ov = [c["pct_overlap"] for c in he.values()]
    return {"median_ms": [min(med), max(med)], "sd_ms": [min(sd), max(sd)], "pct_overlap": [min(ov), max(ov)],
            "overlap_share": round(gt["overlap_s"] / 60.0, 3), "overlap_s_per_min": gt["overlap_s"]}


def column(p: dict) -> dict:
    s = p["g_stats"]
    return {"n": s["n"], "median": s["median"], "p25": s["p25"], "p75": s["p75"], "sd": s["sd"], "below_zero": s["below_zero"],
            "overlap_share": p["overlap_share"], "short_per_min": p["short_per_min"], "minutes": p["minutes"], "files": p["files"]}


def slide_table(store: dict, fam: str, role: str) -> dict:
    return {"fixed": column(store["scripted"]["fixed"]["pooled"]), "drawn": column(store["scripted"]["drawn"]["pooled"]),
            "model": {**column(store["model"]["families"][fam]["roles"][role]["pooled"]), "family": fam, "role": role}, "people": people_cells()}


# ── Demo ─────────────────────────────────────────────────────────────────────
class Demo:
    """store：analyse() 的輸出（或從 rehearsal.json 讀回的同一份）。腳本對話的聲音在 wavdir（每次從 audio/utt/ 重新拼）。"""

    def __init__(self, out: Out, store: dict, wavdir: Path | None, tag: str = ""):
        self.out, self.store, self.wavdir, self.tag = out, store, wavdir, tag
        self.fam, self.role = MOD["family"], MOD["role"]
        self.panel, self.which = "idle", "fixed"
        self.last_audio: Path | None = None
        self.fig = self.plt = None
        self.mute, self.proc = False, None

    # 取數
    def scr(self, mode: str) -> dict:
        return self.store["scripted"][mode]

    def mod(self, role: str | None = None, fam: str | None = None) -> dict:
        return self.store["model"]["families"][fam or self.fam]["roles"][role or self.role]

    def mlabel(self, role: str | None = None) -> str:
        return f"{self.store['model']['families'][self.fam]['label']} ({ROLE_EN[role or self.role]})"

    # 面板
    def _stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None

    def _play(self, path: Path | None) -> None:
        """Starts playing and returns at once; the next key stops it (the scripted dialogue runs for a minute)."""
        self.last_audio = path
        if path is None or not path.exists():
            self.out("  （這一段的聲音不在這台機器上，只畫不播。）")
            return
        self.redraw()
        if self.mute:
            return
        if shutil.which("afplay"):
            self.proc = subprocess.Popen(["afplay", str(path)])
            self.out("  （播放中；按任何一個鍵就停。）")
        else:
            C.play(path)

    def panel_timeline(self, which: str) -> None:
        o = self.out
        self.panel, self.which = "timeline", which
        if which == "model":
            ex = self.store["model"]["example"]
            if ex is None:
                o("  設定檔指定的那一筆不在 W12 demo 3 的紀錄裡。"); return
            t = ex["tally"]
            o.banner(f"m　模型的一筆：{TASKS[ex['task']]['dir']}/{ex['id']}/{ex['variant']}（上：事先錄好的輸入；下：模型）")
            path = MEDIA / TASKS[ex["task"]]["dir"] / ex["id"] / f"{ex['variant']}.wav"
        else:
            e = self.scr(which)
            t = e["tally"]
            o.banner(f"{'1' if which == 'fixed' else 'r'}　{MODE_ZH[which]}：{e['turns']} 句，兩個合成的聲音輪流（上：{self.store['voices'][0]}；下：{self.store['voices'][1]}）")
            path = None if self.wavdir is None else self.wavdir / e["file"]
        g = [r["g"] for r in t["g"]]
        s = T.g_stats(g)
        o(f"  長度 {t['dur']:.1f} 秒；換人 {len(g)} 次。g：最小 {ms(s['min'])}、中位數 {ms(s['median'])}、最大 {ms(s['max'])} ms")
        o(f"  兩個聲音同時出現：{t['n_overlap']} 次、共 {t['overlap_s']:.2f} 秒。短回應：{t['short']['a'] + t['short']['b']} 次。")
        o(f"  同一個人句子中間的停頓（pause）：{t['n_pause']} 次；換人之間的空白（gap）：{t['n_gap']} 次。")
        if which != "model" and self.scr(which).get("gap_error"):
            e = self.scr(which)
            o(f"  腳本給的空白：{' '.join(f'{1000 * x:.0f}' for x in e['gaps_script'][:8])} … ms；量到的與它最多差 {1000 * max(abs(x) for x in e['gap_error']):.0f} ms（偵測器的一格是 {V['hop_ms']:g} ms）")
        self._play(path)
        self.redraw()

    def panel_hist(self) -> None:
        o = self.out
        self.panel = "hist"
        o.banner("2　三個分布，同一條 g 的數線")
        o(f"  {'':<34}{'n':>5} {'中位數':>7} {'25–75%':>14} {'標準差':>7} {'小於零':>7}")
        for name, p in ((MODE_ZH["fixed"], self.scr("fixed")["pooled"]), (MODE_ZH["drawn"], self.scr("drawn")["pooled"]),
                        (f"模型的：{self.mlabel()}", self.mod()["pooled"])):
            s = p["g_stats"]
            o(f"  {name:<34}{s['n']:>5} {ms(s['median']):>9} {ms(s['p25']) + ' … ' + ms(s['p75']):>16} {f(None if s['sd'] is None else 1000 * s['sd'], 0):>9} {pct(s['below_zero']):>8}   （ms）")
        pc = people_cells()
        he = self.store["lit"]["heldner_edlund_2010"]
        o(f"  人的（文獻，不是這裡量的）：中位數 {pc['median_ms'][0]}–{pc['median_ms'][1]} ms、標準差 {pc['sd_ms'][0]}–{pc['sd_ms'][1]} ms、"
          f"小於零的 {pc['pct_overlap'][0]:g}–{pc['pct_overlap'][1]:g}%、最常見的值在 +{he['mode_ms']} ms 上下")
        o(f"    {he['cite']}；三個語料。量法：{he['method']}")
        o(f"  模型那一列只數「換成模型說」的；另一邊是事先錄好的輸入，不會反應。{self.store['model']['families'][self.fam]['note']}")
        self.redraw()

    def panel_bars(self) -> None:
        o = self.out
        self.panel = "bars"
        o.banner("3　短回應、同時出聲、g 小於零")
        o(f"  {'':<34}{'短回應／分鐘':>10} {'同時出聲佔的時間':>12} {'g 小於零':>8}")
        for name, p in self._bar_rows():
            o(f"  {name:<34}{f(p['short_per_min'], 1):>14} {pct(p['overlap_share'], 1):>18} {pct(p['g_stats']['below_zero']):>12}")
        pc = people_cells()
        o(f"  {'人的（文獻）':<34}{'—':>14} {pct(pc['overlap_share'], 0):>18} {str(pc['pct_overlap'][0]) + '–' + str(pc['pct_overlap'][1]) + '%':>12}")
        o(f"    同時出聲：{self.store['lit']['dgslm_table2']['cite']} 的真人列，每分鐘 {pc['overlap_s_per_min']} 秒 ÷ 60（這一除是本課算的）。短回應：文獻裡沒有同一個定義的數。")
        self.redraw()

    def _bar_rows(self) -> list[tuple[str, dict]]:
        return [(MODE_ZH["fixed"], self.scr("fixed")["pooled"]), (MODE_ZH["drawn"], self.scr("drawn")["pooled"]),
                (f"模型的：{self.mlabel('base')}", self.mod("base")["pooled"]), (f"模型的：{self.mlabel('post')}", self.mod("post")["pooled"])]

    def panel_per_min(self) -> None:
        o = self.out
        o.banner("n　每分鐘幾次／每分鐘幾秒（dGSLM 表 2 的排法）")
        keys = ("ipu", "pause", "gap", "overlap")
        o(f"  {'':<40}" + "".join(f"{k:>9}" for k in keys) + "   |" + "".join(f"{k + ' s':>10}" for k in keys))
        rows = [(n, p["per_min"]) for n, p in self._bar_rows()]
        dg = self.store["lit"]["dgslm_table2"]
        rows += [("文獻：真人（Fisher）", dg["ground_truth"]), ("文獻：文字 cascade（ASR→LM→TTS）", dg["cascaded"])]
        for name, pm in rows:
            o(f"  {name:<40}" + "".join(f"{f(pm[k], 1):>9}" for k in keys) + "   |" + "".join(f"{f(pm[k + '_s'], 1):>10}" for k in keys))
        o(f"  最後兩列：{dg['cite']}（{dg['method']}）。不是同一個偵測器，只比形狀：哪幾欄是零。")

    def panel_tasks(self) -> None:
        o = self.out
        o.banner(f"k　{self.mlabel()}：依錄音的類別")
        o(f"  {'':<30}{'筆數':>5} {'分鐘':>6} {'換成模型說':>8} {'g 中位數':>8} {'小於零':>7} {'同時出聲':>8} {'短回應／分':>9}")
        for t, p in list(self.mod()["by_task"].items()) + [("三類合計", {k: v for k, v in self.mod()["pooled"].items() if k != "g"})]:
            s = p["g_stats"]
            o(f"  {TASKS[t]['dir'] if t in TASKS else t:<30}{p['files']:>6} {p['minutes']:>8.1f} {s['n']:>10} {ms(s['median']):>12} {pct(s['below_zero']):>9} {pct(p['overlap_share'], 1):>10} {f(p['short_per_min'], 1):>12}")
        o("  三類錄音的輸入是為了測三種時刻設計的（句中停頓、打斷、一長段），不是自然的對話；合計只是把它們加起來。")

    def toggle_role(self) -> None:
        self.role = "post" if self.role == "base" else "base"
        self.out(f"  模型換成 {self.mlabel()}（{ROLE_ZH[self.role]}）。")
        if self.panel == "hist":
            self.panel_hist()
        else:
            self.redraw()

    def toggle_family(self) -> None:
        fams = list(self.store["model"]["families"])
        self.fam = fams[(fams.index(self.fam) + 1) % len(fams)]
        self.out(f"  家族換成 {self.store['model']['families'][self.fam]['label']}。兩個家族的輸入條件不同，數字不並排（W12 demo 3）。")
        if self.panel in ("hist", "bars"):
            self.panel_hist() if self.panel == "hist" else self.panel_bars()

    def table(self) -> None:
        o = self.out
        t = slide_table(self.store, self.fam, self.role)
        pc = t["people"]
        o.banner(f"t　p72 的表（模型＝{self.mlabel()}）")
        cell_g = lambda c: f"{ms(c['median'])} ms · sd {f(None if c['sd'] is None else 1000 * c['sd'], 0)} · {pct(c['below_zero'])} < 0"
        o(f"  {'':<26}{'腳本，固定':<30}{'腳本，隨機抽':<30}{'模型的':<30}人的（文獻）")
        o(f"  {'g：中位數 · 散布':<26}{cell_g(t['fixed']):<30}{cell_g(t['drawn']):<30}{cell_g(t['model']):<30}"
          f"+{pc['median_ms'][0]}…+{pc['median_ms'][1]} ms · sd {pc['sd_ms'][0]}…{pc['sd_ms'][1]} · {pc['pct_overlap'][0]:g}…{pc['pct_overlap'][1]:g}% < 0")
        o(f"  {'同時出聲佔的時間':<26}{pct(t['fixed']['overlap_share'], 1):<30}{pct(t['drawn']['overlap_share'], 1):<30}{pct(t['model']['overlap_share'], 1):<30}{pct(pc['overlap_share'])}")
        o(f"  {'短回應／分鐘':<26}{f(t['fixed']['short_per_min'], 1):<30}{f(t['drawn']['short_per_min'], 1):<30}{f(t['model']['short_per_min'], 1):<30}—")
        o(f"  n：腳本各 {t['fixed']['n']} 次換人；模型 {t['model']['n']} 次（{t['model']['files']} 筆、{t['model']['minutes']:.0f} 分鐘）。人的那一欄是另一把尺。")

    def remeasure(self) -> None:
        o = self.out
        o.banner("g　現場重量腳本的那一段（固定的那一版）")
        if self.wavdir is None or not (self.wavdir / self.scr("fixed")["file"]).exists():
            o("  聲音不在這台機器上（replay 而且沒有 audio/utt/）。"); return
        p = self.wavdir / self.scr("fixed")["file"]
        a, b, sr = D.read_stereo(p)
        t0 = time.perf_counter()
        for name, x in (("上", a), ("下", b)):
            db = D.frame_db(x, sr, V["win_ms"], V["hop_ms"])
            segs = D.activity(x, sr, V)
            o(f"  {name}：門檻 {D.threshold_db(db, V):.1f} dBFS；{len(segs)} 段：" + " ".join(f"[{s:.2f},{e:.2f}]" for s, e in segs[:6]) + (" …" if len(segs) > 6 else ""))
        m = measure_stereo(p)
        o(f"  量一遍 {1000 * (time.perf_counter() - t0):.0f} ms。換人 {len(m['tally']['g'])} 次：" + " ".join(ms(r["g"]) for r in m["tally"]["g"]) + " ms")

    # 視窗
    def make_fig(self):
        import matplotlib.pyplot as plt
        for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[k] = []
        warnings.filterwarnings("ignore", message="Glyph .* missing from font")
        self.plt = plt
        self.fig = plt.figure(figsize=(DSP["fig_w"], DSP["fig_h"]))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.draw()
        return self.fig

    def redraw(self) -> None:
        if self.fig is not None:
            self.draw()
            self.fig.canvas.draw_idle()
            self.plt.pause(0.05)

    def _note(self) -> str:
        return f"[{self.store['how']}{'; ' + self.tag if self.tag else ''}]"

    def draw(self) -> None:
        fig = self.fig
        fig.clear()
        fig.text(0.01, 0.012, self._note(), fontsize=8, color=COL["grey"])
        if self.panel == "timeline":
            self._draw_timeline()
        elif self.panel == "hist":
            self._draw_hist()
        elif self.panel == "bars":
            self._draw_bars()
        else:
            fig.text(0.5, 0.55, "Three kinds of timing, one ruler", ha="center", fontsize=26, weight="bold")
            fig.text(0.5, 0.45, "1 scripted dialogue · 2 three distributions · 3 short replies and overlap", ha="center", fontsize=15, color=COL["grey"])

    def _draw_timeline(self) -> None:
        if self.which == "model":
            ex = self.store["model"]["example"]
            a, b, t, title = ex["a"], ex["b"], ex["tally"], f"a model's · {ex['variant']} · {TASKS[ex['task']]['dir']}/{ex['id']}"
            names = ("pre-recorded input", "model")
        else:
            e = self.scr(self.which)
            a, b, t, title = e["a"], e["b"], e["tally"], e["label"]
            names = (f"voice A ({self.store['voices'][0]})", f"voice B ({self.store['voices'][1]})")
        ax = self.fig.add_axes([0.17, 0.30, 0.80, 0.48])
        hi = min(float(DSP["timeline_s"]), t["dur"])
        ax.broken_barh([(s, e - s) for s, e in a], (1.1, 0.8), color=COL["a"])
        ax.broken_barh([(s, e - s) for s, e in b], (0.1, 0.8), color=COL["b"])
        for s, e in T.overlaps([tuple(x) for x in a], [tuple(x) for x in b]):
            ax.axvspan(s, e, color=COL["ov"], alpha=0.35)
        last = {"a": (-9.0, 0), "b": (-9.0, 0)}                     # stagger labels that would collide
        for r in t["g"]:
            if r["t"] <= hi:
                up = r["to"] == "a"
                lvl = (last[r["to"]][1] + 1) % 2 if r["t"] - last[r["to"]][0] < 0.035 * hi else 0
                last[r["to"]] = (r["t"], lvl)
                ax.text(r["t"], (2.02 + 0.16 * lvl) if up else (-0.08 - 0.16 * lvl), ms(r["g"]), ha="center", va="bottom" if up else "top",
                        fontsize=11, color=COL["ov"] if r["g"] < 0 else "#333333")
        ax.set_xlim(0, hi); ax.set_ylim(-0.45, 2.45)
        ax.set_yticks([0.5, 1.5]); ax.set_yticklabels([names[1], names[0]], fontsize=13)
        ax.set_xlabel(f"time (s) — first {hi:.0f} s of {t['dur']:.0f} s; numbers: transition time g in ms at each change of speaker", fontsize=12)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        self.fig.text(0.07, 0.90, title, fontsize=20, weight="bold")
        g = T.g_stats([r["g"] for r in t["g"]])
        self.fig.text(0.07, 0.84, f"{g['n']} changes of speaker · moments with both voices: {t['n_overlap']} ({t['overlap_s']:.2f} s) · short replies: {t['short']['a'] + t['short']['b']}",
                      fontsize=15, color=COL["ov"] if t["n_overlap"] == 0 and self.which != "model" else "#333333")
        self.fig.text(0.07, 0.16, "red band = both speaking", fontsize=11, color=COL["ov"])

    def _draw_hist(self) -> None:
        lo, hi, w = float(DSP["g_lo_s"]), float(DSP["g_hi_s"]), float(DSP["bin_s"])
        axs = [self.fig.add_axes([0.08, y, 0.88, 0.22]) for y in (0.70, 0.40, 0.10)]

        def bars(ax, g, color, label, **kw):
            n, edges = T.histogram(g, lo, hi, w)
            share = n / max(1, n.sum())
            ax.bar(1000 * edges[:-1], share, width=1000 * w, align="edge", color=color, label=label, **kw)

        bars(axs[0], self.scr("fixed")["pooled"]["g"], COL["fixed"], f"every pause {SCR['fixed_s'] * 1000:.0f} ms (n = {self.scr('fixed')['pooled']['g_stats']['n']})")
        bars(axs[0], self.scr("drawn")["pooled"]["g"], COL["drawn"], f"drawn from {SCR['drawn_lo_s'] * 1000:.0f}–{SCR['drawn_hi_s'] * 1000:.0f} ms (n = {self.scr('drawn')['pooled']['g_stats']['n']})", alpha=0.75)
        axs[0].set_title("scripted: two synthetic voices taking turns", loc="left", fontsize=14, weight="bold", color=COL["fixed"])
        p = self.mod()["pooled"]
        s = p["g_stats"]
        bars(axs[1], p["g"], COL["model"], f"n = {s['n']} changes to the model · median {ms(s['median'])} ms · {pct(s['below_zero'])} below zero")
        axs[1].set_title(f"a model's: {self.mlabel()} — against pre-recorded input, {p['files']} recordings", loc="left", fontsize=14, weight="bold", color=COL["model"])
        pc = people_cells()
        he = self.store["lit"]["heldner_edlund_2010"]
        axs[2].axvspan(pc["median_ms"][0], pc["median_ms"][1], color=COL["people"], alpha=0.8)
        axs[2].axvline(he["mode_ms"], color=COL["people"], ls="--", lw=1.5)
        axs[2].annotate("", xy=(1000 * lo * 0.9, 0.5), xytext=(-20, 0.5), arrowprops=dict(arrowstyle="->", color=COL["people"], lw=2))
        axs[2].text(-900, 0.62, f"{pc['pct_overlap'][0]:.0f}–{pc['pct_overlap'][1]:.0f}% of all changes of speaker are here", ha="center", fontsize=13, color=COL["people"], weight="bold")
        axs[2].text(pc["median_ms"][1] + 130, 0.72, f"medians +{pc['median_ms'][0]} … +{pc['median_ms'][1]} ms (band) · most frequent ≈ +{he['mode_ms']} ms (dashed)", fontsize=12, color=COL["people"], va="center")
        axs[2].text(pc["median_ms"][1] + 130, 0.30, f"standard deviation {pc['sd_ms'][0]} … {pc['sd_ms'][1]} ms · three corpora", fontsize=12, color=COL["people"], va="center")
        axs[2].set_ylim(0, 1); axs[2].set_yticks([])
        axs[2].set_title("people's: published figures (Heldner & Edlund 2010) — a different ruler, not measured here; no histogram is drawn", loc="left", fontsize=14, weight="bold", color=COL["people"])
        for ax in axs:
            ax.set_xlim(1000 * lo, 1000 * hi)
            ax.axvline(0, color="#333333", lw=1)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        for ax, where in zip(axs[:2], ("upper right", "upper left")):
            ax.set_ylabel("share", fontsize=11); ax.legend(loc=where, fontsize=11, frameon=False)
        axs[0].text(1000 * lo * 0.55, axs[0].get_ylim()[1] * 0.5, "nothing left of zero", ha="center", fontsize=14, color=COL["fixed"])
        axs[2].set_xlabel("transition time g (ms) — overlap  ◀  0  ▶  gap", fontsize=13)

    def _draw_bars(self) -> None:
        rows = self._bar_rows()
        pc = people_cells()
        names = ["scripted\nfixed", "scripted\ndrawn", "model\nbase", "model\npost-trained", "people\n(papers)"]
        cols = [COL["fixed"], COL["drawn"], COL["model"], COL["model"], COL["people"]]
        specs = (("short replies per minute", [p["short_per_min"] for _, p in rows] + [None], lambda v: f"{v:.1f}"),
                 ("share of time with both speaking", [100 * p["overlap_share"] for _, p in rows] + [100 * pc["overlap_share"]], lambda v: f"{v:.1f}%"),
                 ("share of speaker changes with g < 0", [100 * (p["g_stats"]["below_zero"] or 0) for _, p in rows] + [sum(pc["pct_overlap"]) / 2], lambda v: f"{v:.0f}%"))
        people = {1: f"{100 * pc['overlap_share']:.0f}%", 2: f"{pc['pct_overlap'][0]:.0f}–{pc['pct_overlap'][1]:.0f}%"}
        for k, (title, vals, fmt) in enumerate(specs):
            ax = self.fig.add_axes([0.06 + 0.32 * k, 0.20, 0.27, 0.60])
            x = np.arange(len(vals))
            bs = ax.bar(x, [0 if v is None else v for v in vals], color=cols, alpha=0.9)
            bs[-1].set_hatch("//"); bs[-1].set_edgecolor("white")
            top = max([v for v in vals if v is not None] + [1e-6])
            for i, v in enumerate(vals):
                ax.text(i, (0 if v is None else v) + 0.02 * top, "—" if v is None else (people[k] if i == len(vals) - 1 and k in people else fmt(v)), ha="center", fontsize=13, weight="bold")
            ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
            ax.set_title(title, fontsize=14, weight="bold", loc="left")
            ax.set_ylim(0, 1.18 * top)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        self.fig.text(0.06, 0.90, f"model: {self.store['model']['families'][self.fam]['label']} · people (hatched): a different ruler — overlap: dGSLM Table 2, Fisher; g < 0: Heldner & Edlund 2010",
                      fontsize=13, color=COL["grey"])

    def menu(self) -> None:
        self.out("\n  1 腳本的（固定）   2 三個分布   3 短回應與重疊   |   r 腳本的（隨機抽）   m 模型的一筆   n 每分鐘幾次   k 依類別   "
                 "b base↔後訓練   f 換家族   t 表   g 現場重量   p 再播   h 選單   q 離開")

    def dispatch(self, k: str | None) -> bool:
        self._stop()
        if k == "1": self.panel_timeline("fixed")
        elif k == "r": self.panel_timeline("drawn")
        elif k == "m": self.panel_timeline("model")
        elif k == "2": self.panel_hist()
        elif k == "3": self.panel_bars()
        elif k == "n": self.panel_per_min()
        elif k == "k": self.panel_tasks()
        elif k == "b": self.toggle_role()
        elif k == "f": self.toggle_family()
        elif k == "t": self.table()
        elif k == "g": self.remeasure()
        elif k == "p": self._play(self.last_audio)
        elif k == "h": self.menu()
        elif k == "q": return False
        return True

    def on_key(self, ev) -> None:
        if not self.dispatch(ev.key):
            self.plt.close(self.fig)

    # 彩排與存檔
    def run_all(self, folder: Path) -> None:
        self.mute = True
        import matplotlib.pyplot as plt
        warnings.filterwarnings("ignore", message="Glyph .* missing from font")
        self.plt = plt
        folder.mkdir(parents=True, exist_ok=True)

        def shot(name: str) -> None:
            self.fig = plt.figure(figsize=(DSP["fig_w"], DSP["fig_h"]))
            self.draw()
            self.fig.savefig(folder / f"{name}.png", dpi=100)
            plt.close(self.fig)
            self.fig = None

        self.dispatch("1"); shot("1_scripted_fixed")
        self.dispatch("r"); shot("r_scripted_drawn")
        self.dispatch("m"); shot("m_model_example")
        self.dispatch("2"); shot("2_distributions_base")
        self.dispatch("b"); shot("2_distributions_post"); self.dispatch("b")
        self.dispatch("3"); shot("3_short_replies_overlap")
        for k in ("n", "k", "b", "k", "b", "g", "t"):
            self.dispatch(k)
        self.dispatch("f"); self.dispatch("2"); shot("2_distributions_other_family"); self.dispatch("t"); self.dispatch("f")

    def save(self, folder: Path, stem: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        log = {"time": C.now(), "tag": self.tag, "versions": versions(), "config": CFG, "store": self.store}
        (folder / f"{stem}.json").write_text(json.dumps(log, ensure_ascii=False, separators=(",", ":"), default=float) + "\n", encoding="utf-8")
        (folder / f"{stem}.txt").write_text(self.out.text(), encoding="utf-8")
        C.note(f"  存在 {folder}/（{stem}.json、{stem}.txt）")


# ── tts／fetch ───────────────────────────────────────────────────────────────
def read_lock() -> dict:
    p = (HERE / TTS["lock"]).resolve()
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                repo, sha = line.split()[:2]
                out[repo] = sha
    return out


class Worker:
    """W8 demo 2 的 mlx_worker.py：stdin 一行一個 JSON 指令、stdout 一行一個 JSON 結果。"""

    def __init__(self, outdir: Path):
        outdir.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen([sys.executable, str((HERE / TTS["worker"]).resolve()), "--out", str(outdir)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=os.environ.copy())
        self.ready = self._read()
        if not self.ready.get("ok"):
            sys.exit(f"worker 起不來：{self.ready.get('error')}")

    def _read(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            sys.exit("worker 沒有回應（看上面的錯誤訊息）")
        return json.loads(line)

    def ask(self, **req) -> dict:
        self.p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        r = self._read()
        if not r.get("ok"):
            sys.exit(f"worker：{r.get('error')}")
        return r

    def close(self) -> None:
        try:
            self.ask(cmd="quit")
        finally:
            self.p.wait(timeout=30)


def fetch() -> None:
    lock = read_lock()
    w = Worker(RUNS / "_build")
    r = w.ask(cmd="fetch", repos={"kokoro": TTS["repo"]}, lock=lock)["fetched"]["kokoro"]
    w.close()
    print(f"  {r['repo']} @ {r['sha'][:8]}（{r['size_mb']} MB；license {r['license']}）")
    if lock.get(TTS["repo"]) and lock[TTS["repo"]] != r["sha"]:
        print(f"  {C.AMBER}和 W8 demo 2 的 model.lock（{lock[TTS['repo']][:8]}）不同。{C.RESET}")
    for v in (TTS["voice_a"], TTS["voice_b"]):
        hit = list(Path(r["path"]).rglob(f"{v}.*"))
        print(f"  voice {v}：{'在' if hit else C.RED + '不在快照裡——換一個（設定檔 [tts]）' + C.RESET}")


def tts() -> None:
    lock = read_lock()
    sha = lock.get(TTS["repo"])
    w = Worker(UTT)
    print(f"  worker：{w.ready['versions']}")
    t0 = time.perf_counter()
    loaded = w.ask(cmd="load", kokoro=TTS["repo"], revision={"kokoro": sha})["loaded"]
    rows = []
    for i, text in enumerate(TURNS):
        name = utt_path(UTT, i).stem
        r = w.ask(cmd="kokoro", name=name, text=text, voice=voice_of(i), lang_code=TTS["lang_code"], seed=int(TTS["seed"]))
        rows.append({"file": f"{name}.wav", "voice": voice_of(i), "text": text, "audio_seconds": r["audio_seconds"], "n_results": r["n_results"]})
        print(f"  {name}  {r['audio_seconds']:5.2f} s  {text}")
    w.close()
    info = {"time": C.now(), "repo": TTS["repo"], "revision": sha, "lang_code": TTS["lang_code"], "seed": int(TTS["seed"]), "text_hash": text_hash(),
            "versions": w.ready["versions"], "loaded": loaded, "utterances": rows}
    TTS_JSON.write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"  {len(rows)} 句、共 {sum(r['audio_seconds'] for r in rows):.1f} 秒，{time.perf_counter() - t0:.0f} 秒合成完 → {UTT}/、{TTS_JSON.name}")
    print("  下一步：./present.sh check，然後 ./present.sh rehearse")


# ── check／measure／export ───────────────────────────────────────────────────
def check(no_audio: bool = False) -> None:
    rep: dict = {"time": C.now(), "versions": versions(), "ok": True}
    bad = lambda s: (print(f"  {C.RED}✗ {s}{C.RESET}"), rep.__setitem__("ok", False))
    good = lambda s: print(f"  {C.GREEN}✓{C.RESET} {s}")
    C.banner("check")
    print(f"  {rep['versions']}")
    miss = [utt_path(UTT, i).name for i in range(len(TURNS)) if not utt_path(UTT, i).exists()]
    if miss:
        bad(f"audio/utt/ 少 {len(miss)} 句（{miss[0]} …）：./present.sh tts")
    else:
        good(f"audio/utt/ 有 {len(TURNS)} 句")
        info = json.loads(TTS_JSON.read_text(encoding="utf-8")) if TTS_JSON.exists() else {}
        if info.get("text_hash") != text_hash():
            bad("audio/tts.json 記的文字或 voice 和現在的 dialogue.toml／設定檔不同：重跑 ./present.sh tts")
        else:
            good(f"合成的是現在這一份文字（{info['repo']} @ {str(info['revision'])[:8]}，{info['time'][:10]}）")
    if SEGMENTS.exists():
        n = sum(1 for line in SEGMENTS.read_text(encoding="utf-8").splitlines() if line.strip())
        good(f"W12 demo 3 的語音段：{n} 個檔") if n == 1568 else bad(f"W12 demo 3 的語音段只有 {n} 個檔（預期 1568）")
        rep["segments"] = n
    else:
        bad(f"沒有 {SEGMENTS}")
    if not miss and SEGMENTS.exists():
        st = analyse(UTT, BUILD, out=lambda s="": None)
        for mode in MODES:
            e = st["scripted"][mode]
            t = e["tally"]
            if e["gap_error"] is None:
                bad(f"{MODE_ZH[mode]}：量到 {len(t['g'])} 次換人，句數是 {e['turns']}——有一句被偵測器切掉或併掉了（鍵 g 看語音段）")
            else:
                worst = max(abs(x) for x in e["gap_error"])
                (good if worst <= 0.03 else bad)(f"{MODE_ZH[mode]}：量到的空隙與腳本給的最多差 {1000 * worst:.0f} ms；重疊 {t['n_overlap']} 次、短回應 {t['short']['a'] + t['short']['b']} 次、句中停頓 {t['n_pause']} 次")
            rep[mode] = {"gap_error": e["gap_error"], "n_overlap": t["n_overlap"], "short": t["short"], "n_pause": t["n_pause"], "dur": t["dur"]}
        ex = st["model"]["example"]
        wav = MEDIA / TASKS[ex["task"]]["dir"] / ex["id"] / f"{ex['variant']}.wav" if ex else None
        print(f"  鍵 m 要播的那一筆：{'在' if wav and wav.exists() else '不在（只畫不播；W12 demo 3 的 ./present.sh fetch 會抓）'}")
    if not no_audio:
        try:
            import sounddevice as sd
            dev = sd.query_devices(kind="output")
            (good if dev["max_output_channels"] >= 2 else bad)(f"輸出裝置：{dev['name']}（{dev['max_output_channels']} 聲道）——兩個聲音分在左右")
            rep["output"] = {"name": dev["name"], "channels": dev["max_output_channels"]}
        except Exception as e:
            print(f"  音訊裝置查不到：{e}")
    RUNS.mkdir(exist_ok=True)
    (RUNS / "check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"\n  {'都過了' if rep['ok'] else '有沒過的項目'} → runs/check.json")


def measure(path: Path) -> None:
    m = measure_stereo(path)
    t = m["tally"]
    p = T.pool([t])
    s = p["g_stats"]
    print(f"{path}：{t['dur']:.2f} 秒；channel 0 有 {len(m['a'])} 段、channel 1 有 {len(m['b'])} 段")
    print(f"  換人 {s['n']} 次：" + " ".join(f"{ms(r['g'])}→{r['to']}" for r in t["g"]) + " ms")
    print(f"  g 中位數 {ms(s['median'])} ms、小於零 {pct(s['below_zero'])}；同時出聲 {pct(p['overlap_share'], 1)}；短回應每分鐘 {f(p['short_per_min'], 1)}；每分鐘 {p['per_min']}")


def summary(store: dict) -> dict:
    scr = {}
    for mode in MODES:
        e = store["scripted"][mode]
        t = e["tally"]
        scr[mode] = {"label": e["label"], "turns": e["turns"], "seconds": t["dur"], "gaps_script_ms": [round(1000 * x) for x in e["gaps_script"]],
                     "g_ms": [round(1000 * r["g"]) for r in t["g"]], "max_gap_error_ms": None if e["gap_error"] is None else round(1000 * max(abs(x) for x in e["gap_error"])),
                     **column(e["pooled"]), "n_overlap": t["n_overlap"], "n_pause": t["n_pause"], "per_min": e["pooled"]["per_min"]}
    mod = {}
    for fam, fe in store["model"]["families"].items():
        mod[fam] = {"label": fe["label"], "note": fe["note"]}
        for role in ROLES:
            r = fe["roles"][role]
            lo, hi, w = float(DSP["g_lo_s"]), float(DSP["g_hi_s"]), float(DSP["bin_s"])
            mod[fam][role] = {"variant": r["variant"], **column(r["pooled"]), "per_min": r["pooled"]["per_min"],
                              "hist": {"lo_s": lo, "hi_s": hi, "bin_s": w, "counts": T.histogram(r["pooled"]["g"], lo, hi, w)[0].tolist()},
                              "by_task": {t: {**{k: p["g_stats"][k] for k in ("n", "median", "below_zero")}, "files": p["files"], "minutes": p["minutes"],
                                              "overlap_share": p["overlap_share"], "short_per_min": p["short_per_min"]} for t, p in r["by_task"].items()}}
    return {"scripted": scr, "model": mod, "people": people_cells()}


def export() -> None:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    st = log["store"]
    if "STAND-IN" in st["how"]:
        sys.exit("runs/rehearsal/ 是替身跑的，不匯出")
    data = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    data["demo3"] = {"source": "demos/w13_d3_three_timings/runs/rehearsal/rehearsal.json", "time": log["time"], "how": st["how"],
                     "definitions": {"g": "start of the incoming speaker minus end of the outgoing speaker, at every change of speaker (short replies included)",
                                     "short_reply": f"a segment under {st['long_s']:g} s inside the other speaker's talk; durations only, no transcript",
                                     "model": "only changes of speaker that hand the floor to the model, and the model's own short replies; the other channel is pre-recorded"},
                     "versions": {k: log["versions"].get(k) for k in ("python", "numpy", "matplotlib")},
                     "tts": {k: st["tts"].get(k) for k in ("repo", "revision", "time", "versions")}, "voices": st["voices"],
                     "model_audio": st["source_model"], "model_segments": "demos/w12_d3_four_moments/runs/rehearsal/segments.jsonl",
                     "default": {"family": MOD["family"], "role": MOD["role"]}, **summary(st),
                     "literature": {"heldner_edlund_2010": st["lit"]["heldner_edlund_2010"], "dgslm_table2": st["lit"]["dgslm_table2"]}}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    d = data["demo3"]
    print(f"→ {METRICS}（demo3：腳本 g 中位數 {d['scripted']['fixed']['median']} s、模型 {d['model'][MOD['family']][MOD['role']]['median']} s）")


# ── selftest ─────────────────────────────────────────────────────────────────
def selftest() -> None:
    n_ok = n_bad = 0

    def chk(name: str, cond: bool, extra: str = "") -> None:
        nonlocal n_ok, n_bad
        n_ok, n_bad = n_ok + bool(cond), n_bad + (not cond)
        print(f"  {C.GREEN + '✓' if cond else C.RED + '✗'}{C.RESET} {name}{'  ' + extra if extra else ''}")

    C.banner("selftest")
    a, b = [(0.0, 2.0), (3.0, 5.0), (8.0, 9.0)], [(2.2, 2.9), (4.5, 6.0), (6.5, 7.6), (8.2, 8.5)]
    tr = T.transitions(a, b)
    chk("換人四次，方向與 g 都對", [(r["to"], r["g"]) for r in tr] == [("b", 0.2), ("a", 0.1), ("b", -0.5), ("a", 0.4)], str(tr))
    sil = T.silences(a, b)
    chk("pause 一段、gap 三段", sil["pause"] == [(6.0, 6.5)] and [round(y - x, 2) for x, y in sil["gap"]] == [0.2, 0.1, 0.4])
    chk("overlap 兩段", T.overlaps(a, b) == [(4.5, 5.0), (8.2, 8.5)])
    sr = T.short_replies(a, b, 1.0)
    chk("短回應：b 的兩段（一段在空隙裡、一段在對方的話裡），a 沒有", sr == {"a": [], "b": [(2.2, 2.9), (8.2, 8.5)]}, str(sr))
    chk("在對方的話裡開始又先結束：不算換人", T.transitions([(0.0, 5.0)], [(2.0, 3.0)]) == [])
    chk("句首的短段、後面接的是自己：不算短回應", T.short_replies([(0.0, 2.0)], [(2.3, 2.7), (3.0, 5.0)], 1.0)["b"] == [])
    chk("第一個開口的人沒有 g", T.transitions([(1.0, 2.0)], []) == [])
    t = T.tally(a, b, 10.0, 1.0)
    p = T.pool([t])
    chk("tally／pool：每分鐘的次數", p["per_min"]["gap"] == 18.0 and p["per_min"]["pause"] == 6.0 and p["per_min"]["overlap"] == 12.0 and p["overlap_share"] == 0.08, str(p["per_min"]))
    chk("pool(to='b') 只留換成 b 的", [round(x, 2) for x in T.pool([t], to="b")["g"]] == [0.2, -0.5] and T.pool([t], to="b")["short"] == 2)
    s = T.g_stats([0.2, 0.2, 0.2])
    chk("g_stats：三個一樣的值，標準差 0、沒有小於零的", s["sd"] == 0.0 and s["below_zero"] == 0.0 and s["median"] == 0.2)
    h, edges = T.histogram([-5.0, 0.2, 0.21, 9.0], -2.0, 2.0, 0.05)
    chk("histogram：超出範圍的堆在兩端、總數不變", h.sum() == 4 and h[0] == 1 and h[-1] == 1 and len(h) == 80)
    g1, g2 = T.draw_gaps(17, "drawn", SCR), T.draw_gaps(17, "drawn", SCR)
    chk("隨機抽的空白：同一個 seed 同一串、都在範圍裡", g1 == g2 and all(SCR["drawn_lo_s"] <= x <= SCR["drawn_hi_s"] for x in g1))
    chk("固定的空白", T.draw_gaps(3, "fixed", SCR) == [SCR["fixed_s"]] * 3)
    u = [np.ones(int(0.5 * SR)), np.ones(int(0.4 * SR)), np.ones(int(0.3 * SR))]
    st, starts = T.assemble(u, [(0.1, 0.4), (0.05, 0.35), (0.0, 0.3)], [0.2, 0.6], SR, 0.5, 0.5)
    chk("assemble：下一句的語音起點 − 上一句的語音終點 = 腳本給的空白", abs((starts[1] + 0.05) - (starts[0] + 0.4) - 0.2) < 1e-9 and abs(starts[2] - (starts[1] + 0.35) - 0.6) < 1e-9, str(starts))
    chk("assemble：輪流放在兩條聲道", st[int((starts[0] + 0.2) * SR), 0] == 1 and st[int((starts[1] + 0.2) * SR), 1] == 1 and st[int((starts[1] + 0.2) * SR), 0] == 0)
    chk("尺讀的是 W12 demo 3 的設定", V["min_gap_ms"] == 200 and LONG == 1.0, f"min_gap {V['min_gap_ms']}, long {LONG}")
    data = ASSETS / "w13-data.json"
    if data.exists():
        ref = json.loads(data.read_text(encoding="utf-8"))["dgslm"]["table2"]
        chk("literature.toml 的 dGSLM 表 2 與 w13-data.json 相同", all(LIT["dgslm_table2"][k] == ref[k] for k in ("ground_truth", "cascaded")))
    pc = people_cells()
    chk("人的那一欄：中位數 110–130 ms、重疊 40–41.7%、同時出聲 6%", pc["median_ms"] == [110, 130] and pc["pct_overlap"] == [40.0, 41.7] and pc["overlap_share"] == 0.06, str(pc))
    chk("每一句都排到一個 voice，A 先", voice_of(0) == TTS["voice_a"] and voice_of(1) == TTS["voice_b"] and len(TURNS) % 2 == 0)
    # 整條流程：替身的句子
    import matplotlib
    matplotlib.use("Agg")
    tmp = RUNS / "_selftest"
    fake_utterances(tmp / "utt")
    quiet = Out(quiet=True)
    store = analyse(tmp / "utt", tmp, out=quiet)
    for mode in MODES:
        e = store["scripted"][mode]
        chk(f"替身 {mode}：換人 {len(TURNS) - 1} 次、與腳本最多差一格", e["gap_error"] is not None and max(abs(x) for x in e["gap_error"]) <= 0.011,
            "" if e["gap_error"] is None else f"{1000 * max(abs(x) for x in e['gap_error']):.0f} ms")
        chk(f"替身 {mode}：沒有重疊、沒有短回應、沒有負的 g", e["tally"]["n_overlap"] == 0 and sum(e["tally"]["short"].values()) == 0 and e["pooled"]["g_stats"]["below_zero"] == 0.0)
    chk("替身 fixed：g 的標準差 < 10 ms；drawn 的範圍對", store["scripted"]["fixed"]["pooled"]["g_stats"]["sd"] < 0.01
        and SCR["drawn_lo_s"] - 0.011 <= store["scripted"]["drawn"]["pooled"]["g_stats"]["min"] and store["scripted"]["drawn"]["pooled"]["g_stats"]["max"] <= SCR["drawn_hi_s"] + 0.011)
    m = store["model"]
    chk("模型的：1568 個檔、每個版本 392 筆", m["n_files"] == 1568 and all(fe["roles"][r]["pooled"]["files"] == 392 for fe in m["families"].values() for r in ROLES))
    chk("模型的：三類的筆數加起來等於合計", all(sum(p["files"] for p in fe["roles"][r]["by_task"].values()) == 392 for fe in m["families"].values() for r in ROLES))
    chk("模型的例子在紀錄裡", m["example"] is not None)
    d = Demo(quiet, store, tmp, tag="selftest")
    d.run_all(tmp / "figs")
    chk("每個鍵都走過、七張圖都存了", len(list((tmp / "figs").glob("*.png"))) == 7)
    chk("summary 可以序列化", len(json.dumps(summary(store), default=float)) > 1000)
    src = REHEARSAL / "rehearsal.json"
    if src.exists() and METRICS.exists() and "demo3" in json.loads(METRICS.read_text(encoding="utf-8")):
        got = json.loads(METRICS.read_text(encoding="utf-8"))["demo3"]
        want = summary(json.loads(src.read_text(encoding="utf-8"))["store"])
        chk("w13-metrics.json 的 demo3 與彩排紀錄一致", json.dumps(got["scripted"], sort_keys=True, default=float) == json.dumps(want["scripted"], sort_keys=True, default=float))
    print(f"\n  {n_ok} 項過、{n_bad} 項沒過")
    sys.exit(1 if n_bad else 0)


def build_replay(out: Out) -> Demo:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    out.banner(f"REPLAY：{log['time']} 的彩排", C.AMBER)
    wavdir = None
    if all(utt_path(UTT, i).exists() for i in range(len(TURNS))):
        build_scripted(UTT, BUILD, out=lambda s="": None)             # 只為了有聲音可以播；數字用彩排的
        wavdir = BUILD
    return Demo(out, log["store"], wavdir, tag=f"replay of {log['time'][:10]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "rehearse", "replay", "fetch", "tts", "check", "measure", "fake", "selftest", "export"])
    ap.add_argument("path", nargs="?", help="measure：一個雙軌的 WAV")
    ap.add_argument("--no-plot", action="store_true", help="不開視窗，鍵在終端機按")
    ap.add_argument("--no-audio", action="store_true", help="check：跳過音訊裝置")
    ap.add_argument("--preview", action="store_true", help="rehearse：寫到 runs/preview/，不匯出")
    args = ap.parse_args()
    if args.cmd == "fetch": fetch(); return
    if args.cmd == "tts": tts(); return
    if args.cmd == "check": check(args.no_audio); return
    if args.cmd == "selftest": selftest(); return
    if args.cmd == "export": export(); return
    if args.cmd == "measure":
        if not args.path:
            sys.exit("measure 要一個檔：./present.sh measure <雙軌.wav>")
        measure(Path(args.path)); return

    if args.cmd == "rehearse" or args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
    out = Out()
    out.banner("W13 Demo 3: three kinds of timing, one ruler")
    if args.cmd == "replay":
        d = build_replay(out)
    elif args.cmd == "fake":
        out(f"  {C.AMBER}FAKE：替身的句子（雜訊）。腳本那兩版的數字沒有意義，只用來演練按鍵。{C.RESET}")
        fake_utterances(FAKE / "utt")
        d = Demo(out, analyse(FAKE / "utt", FAKE, out), FAKE, tag="FAKE")
    else:
        d = Demo(out, analyse(UTT, BUILD, out, tag="rehearsal" if args.cmd == "rehearse" else ""), BUILD, tag="rehearsal" if args.cmd == "rehearse" else "")
    if args.cmd == "rehearse":
        folder = RUNS / "preview" if args.preview else REHEARSAL
        d.run_all(folder)
        d.save(folder, "rehearsal")
        if args.preview:
            print(f"\n--preview：寫在 {folder}/，沒有匯出。")
            return
        export()
        print("\n下一步：./present.sh 自己按一遍 1 2 3 r m n k b 2 t；runs/rehearsal/*.png 看過；數字對 p72 的表。")
        return
    d.menu()
    if args.no_plot:
        d.mute = True
        C.note("  --no-plot：鍵在終端機按（不播）。")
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
