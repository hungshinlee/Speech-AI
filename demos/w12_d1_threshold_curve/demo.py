# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W12 demo 1：一個門檻、一條曲線（投影片 p25–p27；p28、p29、p36 用它的數字）。

  show       課堂：讀 audio/*.wav 與 data/labels.json，Silero VAD 逐格跑過每一句，算好全部，視窗裡單鍵操作。離開時存 runs/live/<時間>/（不進版控）
  rehearse   課前：不互動，同樣算一遍，表、圖、數字存 runs/rehearsal/（進版控 = 現場的退路），並匯出到投影片的 json
  replay     現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵、同樣的畫面，不算、不碰 torch
  list       印出錄音清單（sentences.toml）：每一句的字、停在哪裡、錄了沒、標了沒
  record     錄音：record（接著錄還沒錄的）｜record all｜record <id>  → audio/<id>.wav
  label      手標每一句的語音邊界：label（接著標還沒標的）｜label all｜label <id>  → data/labels.json
             （視窗一開始畫的是能量門檻的提案；沒改就按 Enter 的句子，check／rehearse／表都會標出來——那不是手標）
  check      課前體檢：版本、Silero VAD 載不載得起來與速度、錄音與標記齊不齊、每一句句尾之後的安靜夠不夠、音訊裝置 → runs/check.json
  fake       沒有錄音也能演練：合成的「句子」加能量門檻的替身偵測器（畫面標明；數字沒有意義）
  selftest   不需要模型、麥克風、錄音：規則與存活函數的恆等式、切分、整條流程走一遍
  export     runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w12/w12-metrics.json（鍵 demo1；投影片數字進版控的出處）

視窗裡的鍵（順序照投影片 p27 講稿的【操作】）：
  1  一句話：播，畫波形、手標的語音段、VAD 逐格的機率。再按一次：三個門檻（300／700／1500 ms）各在哪裡開口
  ]  [  下一句／上一句        w  跳到 W1 Demo 2 的那一句        p  再播一次
  2  所有句子：掃 20 個門檻的曲線（每個門檻一個點）。再按一次：疊上「停頓長度的統計」
  3  同一張圖上疊「用手標的邊界再掃一次」
  x  橫軸在「門檻的設定值」與「句尾之後實際多等的時間」之間切換
  4  一輪話至少被開口一次的比例，依這一輪有幾次停頓分組
  l  依語言分開的停頓統計
  t  表（p27 的五列）        h  選單        q  離開

數字的定義（都在 endpoint.py）：
  一格                Silero VAD：512 個樣本 = 32 ms；手標：邊界取到 10 ms
  a_t = 1             VAD 那一格的機率 ≥ [vad] threshold；手標：那一格落在手標的語音段裡
  句中停頓            同一句裡兩段語音之間的空隙，不短於 [sweep] min_pause_ms。「用 VAD 的切分」與「用手標的切分」各有各的一批
  門檻 T 的規則        a 連續 ⌈T ÷ 一格⌉ 格是 0 就開口；逐格、因果地跑
  P_cut(T)            句中停頓裡被規則開口的比例（規則跑出來的）
  停頓長度的統計 S(T)  長度 ≥ T 的句中停頓佔多少（把長度排一排數出來的）
  句尾之後多等多久     句尾之後那一次開口的時刻 − 手標的句尾；錄音在開口之前結束時假設沉默繼續
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import tomllib
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import dsp  # noqa: E402
import endpoint as E  # noqa: E402

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
SENT = tomllib.loads((HERE / "sentences.toml").read_text(encoding="utf-8"))["sentence"]
FS = int(CFG["audio"]["fs"])
DIG = int(CFG["display"]["digits"])
AUDIO = HERE / "audio"
DATA = HERE / "data"
LABELS = DATA / "labels.json"
RUNS = HERE / "runs"
REHEARSAL = RUNS / "rehearsal"
FAKE = RUNS / "_fake"
METRICS = (HERE.parent.parent / "slides" / "assets" / "w12" / "w12-metrics.json").resolve()

TS = [int(t) for t in CFG["sweep"]["thresholds_ms"]]
MIN_PAUSE = float(CFG["sweep"]["min_pause_ms"])
assert MIN_PAUSE <= min(TS), "[sweep] min_pause_ms 不能比最短的門檻長"
MARKS = [int(t) for t in CFG["display"]["marks_ms"]]
TABLE_T = [int(t) for t in CFG["display"]["table_ms"]]
HOP = {"vad": int(CFG["vad"]["hop"]), "hand": int(CFG["hand"]["hop"])}
SRC_EN = {"vad": "the VAD's boundaries", "hand": "hand-marked boundaries"}
SRC_ZH = {"vad": "VAD 的切分", "hand": "手標的切分"}
LANG_EN = {"zh": "Mandarin", "nan": "Taiwanese", "en": "English"}
LANG_ZH = {"zh": "華語", "nan": "台語", "en": "英語"}
COL = {"vad": "#1f4e9c", "stats": "#d35400", "hand": "#1f7a4d", "zh": "#1f4e9c", "nan": "#c0392b", "en": "#6c3483"}
MARK_COL = ["#c0392b", "#b9770e", "#6c3483", "#1f4e9c"]
BAR = "｜"

CJK_FONT_FILES = (
    "/System/Library/PrivateFrameworks/FontServices.framework/Versions/A/Resources/Fonts/ApplePingFang.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
)


def cjk_font_for(text: str):
    """畫得出 text 每一個字的 FontProperties；找不到回 None（畫面上是方塊，不影響數字）。做法同 W3 demo 1。"""
    from matplotlib import font_manager as fm
    from matplotlib.ft2font import FT2Font
    need = [c for c in text if not c.isascii() and not c.isspace()]
    for path in CJK_FONT_FILES:
        if not Path(path).is_file():
            continue
        try:
            face = FT2Font(path)
            if all(face.get_char_index(ord(c)) for c in need):
                return fm.FontProperties(fname=path)
        except Exception:
            continue
    return None


def f(v, d: int = DIG, unit: str = "") -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}{unit}"


def plain(text: str) -> str:
    return text.replace(BAR, " … ")


def script(s: dict) -> str:
    """錄音時給自己看的版本：停的地方換成說明。"""
    parts, ps = s["text"].split(BAR), list(s.get("pauses", []))
    out = parts[0]
    for k, p in enumerate(parts[1:]):
        out += f" {C.AMBER}‖（{ps[k] if k < len(ps) else '停'}）{C.RESET} " + p
    return out


def by_id(sid: str) -> dict:
    for s in SENT:
        if s["id"] == sid:
            return s
    sys.exit(f"sentences.toml 裡沒有 {sid}；有的是：{' '.join(s['id'] for s in SENT)}")


def load_labels() -> dict:
    return json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else {}


def save_labels(lab: dict) -> None:
    DATA.mkdir(exist_ok=True)
    LABELS.write_text(json.dumps(lab, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def unedited_labels() -> list[str]:
    """哪幾句的「手標」與能量門檻的起始提案逐字相同（＝視窗裡沒有改就存了）。那幾句的邊界不是人標的。"""
    lab, out = load_labels(), []
    for s in SENT:
        p = AUDIO / f"{s['id']}.wav"
        if p.exists() and s["id"] in lab and [[round(float(a), 3), round(float(b), 3)] for a, b in lab[s["id"]]["segments"]] == propose(C.load_wav(p, FS)):
            out.append(s["id"])
    return out


# ── 起始提案（給 label 用；不是 VAD）──────────────────────────────────────────
def frame_db(x: np.ndarray) -> tuple[np.ndarray, float]:
    p = CFG["propose"]
    L, H = int(p["win_ms"] * FS / 1000), int(p["hop_ms"] * FS / 1000)
    n = max(1, 1 + (len(x) - L) // H)
    idx = np.arange(L)[None, :] + H * np.arange(n)[:, None]
    e = np.mean(x[np.minimum(idx, len(x) - 1)] ** 2, axis=1)
    return 10 * np.log10(e + 1e-12), H / FS


def propose(x: np.ndarray) -> list[list[float]]:
    """能量門檻的切分：label 視窗一開始畫出來的那幾段，手標是從它改起。"""
    p = CFG["propose"]
    db, hop = frame_db(x)
    thr = max(float(db.max()) - float(p["threshold_db"]), float(np.percentile(db, 10)) + float(p["floor_margin_db"]))
    segs = [[s * hop, e * hop + p["win_ms"] / 1000 - hop] for s, e in E.runs(db > thr)]
    out: list[list[float]] = []
    for s, e in segs:
        if out and s - out[-1][1] < p["min_gap_ms"] / 1000:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [[round(s, 3), round(e, 3)] for s, e in out if e - s >= p["min_speech_ms"] / 1000]


# ── 偵測器 ───────────────────────────────────────────────────────────────────
class Silero:
    """Silero VAD（torch JIT，權重在 pip 套件裡）。只取逐格的機率。"""

    def __init__(self):
        warnings.filterwarnings("ignore", message=".*torch.jit.load.*")
        import torch
        from importlib import metadata
        from silero_vad import load_silero_vad
        self.torch, self.model = torch, load_silero_vad()
        self.how = f"Silero VAD {metadata.version('silero-vad')}, per-frame probability ≥ {CFG['vad']['threshold']:g}, frame {1000 * HOP['vad'] / FS:g} ms"

    def probs(self, x: np.ndarray) -> np.ndarray:
        torch, m, H = self.torch, self.model, HOP["vad"]
        a = torch.from_numpy(x.astype(np.float32))
        m.reset_states()
        out = []
        with torch.no_grad():
            for i in range(0, len(a) - H + 1, H):
                out.append(float(m(a[i:i + H], FS).item()))
        m.reset_states()
        return np.asarray(out)


class StandIn:
    """fake／selftest 用的替身：32 ms 一格的能量門檻。不是 VAD。"""
    how = "STAND-IN energy gate (not a VAD), frame 32 ms"

    def probs(self, x: np.ndarray) -> np.ndarray:
        H = HOP["vad"]
        n = len(x) // H
        e = 10 * np.log10(np.mean(x[:n * H].reshape(n, H) ** 2, axis=1) + 1e-12)
        return (e > e.max() - 30).astype(float)


# ── 計算 ─────────────────────────────────────────────────────────────────────
def analyse(items: list[dict], det, out=print) -> dict:
    """items：[{id, lang, text, x, hand}]。回傳的 store 可以直接存成 json；replay 與 show 都只讀它。"""
    sents: dict = {}
    skipped: list[str] = []
    for it in items:
        x, hand = it["x"], sorted([float(s), float(e)] for s, e in it["hand"])
        pr = det.probs(x)
        acts = {"vad": pr >= float(CFG["vad"]["threshold"]),
                "hand": E.activity_from_segments(hand, len(x) // HOP["hand"] + 1, HOP["hand"], FS)}
        entry = {"lang": it["lang"], "text": it["text"], "dur_s": len(x) / FS, "planned_pauses": it["text"].count(BAR), "hand": hand,
                 "probs": [round(float(p), 3) for p in pr], "src": {}}
        ok = True
        for src, a in acts.items():
            hop, sec = HOP[src], HOP[src] / FS
            tr = E.turn(a, hop, FS, hand[0][0], hand[-1][1], MIN_PAUSE, float(CFG["sweep"]["lead_s"]))
            if tr is None:
                ok = False
                break
            per = {}
            for T in TS:
                n = E.frames_for(T, hop, FS)
                r = E.apply_rule(a, tr, n)
                per[str(T)] = {"cut": r["cut"], "fires_s": [round(k * sec, 3) for k in r["fires"]], "end_fire_s": round(r["end_fire"] * sec, 3),
                               "wait_ms": round(1000 * (r["end_fire"] * sec - hand[-1][1]), 1), "extrapolated": r["extrapolated"]}
            entry["src"][src] = {"ipu_s": [[round(s * sec, 3), round(e * sec, 3)] for s, e in tr["ipu"]],
                                 "pauses_s": [[round(s * sec, 3), round(e * sec, 3)] for s, e in tr["pauses"]],
                                 "pauses_ms": [round(1000 * (e - s) * sec, 1) for s, e in tr["pauses"]],
                                 "end_s": round(tr["end"] * sec, 3), "per_T": per}
        if not ok:
            skipped.append(it["id"])
            out(f"  {C.RED}{it['id']}：偵測器在這一句上沒有找到語音，略過{C.RESET}")
            continue
        sents[it["id"]] = entry
    store = {"how": det.how, "fs": FS, "thresholds_ms": TS, "min_pause_ms": MIN_PAUSE, "hop_ms": {k: 1000 * v / FS for k, v in HOP.items()},
             "order": [it["id"] for it in items if it["id"] in sents], "skipped": skipped, "sentences": sents}
    store["sweep"] = {src: sweep(sents, src) for src in ("vad", "hand")}
    step = int(CFG["sweep"]["dense_step_ms"])
    grid = list(range(0, max(TS) + 101, step))
    store["dense"] = {src: {"T_ms": grid, "S": [round(float(v), 6) for v in E.survival(pause_list(sents, src), grid)]} for src in ("vad", "hand")}
    store["summary"] = summarise(store)
    return store


def pause_list(sents: dict, src: str, lang: str | None = None) -> list[float]:
    return [d for s in sents.values() if lang in (None, s["lang"]) for d in s["src"][src]["pauses_ms"]]


def sweep(sents: dict, src: str) -> list[dict]:
    rows = []
    hop = HOP[src]
    durs = pause_list(sents, src)
    for T in TS:
        n = E.frames_for(T, hop, FS)
        waits = [s["src"][src]["per_T"][str(T)]["wait_ms"] for s in sents.values()]
        row = {"T_ms": T, "n_frames": n, "quantised_ms": 1000 * n * hop / FS,
               "pauses": len(durs), "cut_pauses": sum(len(s["src"][src]["per_T"][str(T)]["cut"]) for s in sents.values()),
               "S": float(E.survival(durs, T)[0]) if durs else None,
               "sentences": len(sents), "cut_sentences": sum(1 for s in sents.values() if s["src"][src]["per_T"][str(T)]["cut"]),
               "wait_ms_mean": float(np.mean(waits)), "wait_ms_median": float(np.median(waits)), "wait_ms_min": float(np.min(waits)), "wait_ms_max": float(np.max(waits)),
               "extrapolated": sum(1 for s in sents.values() if s["src"][src]["per_T"][str(T)]["extrapolated"]), "by_lang": {}, "by_n": {}}
        row["P_cut"] = row["cut_pauses"] / row["pauses"] if row["pauses"] else None
        for lg in LANG_EN:
            sub = [s for s in sents.values() if s["lang"] == lg]
            npz = sum(len(s["src"][src]["pauses_ms"]) for s in sub)
            if sub:
                row["by_lang"][lg] = {"sentences": len(sub), "pauses": npz, "cut_pauses": sum(len(s["src"][src]["per_T"][str(T)]["cut"]) for s in sub),
                                      "cut_sentences": sum(1 for s in sub if s["src"][src]["per_T"][str(T)]["cut"])}
        for s in sents.values():
            k = str(len(s["src"][src]["pauses_ms"]))
            g = row["by_n"].setdefault(k, {"sentences": 0, "cut_sentences": 0})
            g["sentences"] += 1
            g["cut_sentences"] += 1 if s["src"][src]["per_T"][str(T)]["cut"] else 0
        rows.append(row)
    return rows


def summarise(store: dict) -> dict:
    sents, sw = store["sentences"], store["sweep"]
    sm: dict = {"sentences": len(sents), "by_lang_sentences": {lg: sum(1 for s in sents.values() if s["lang"] == lg) for lg in LANG_EN}}
    one = CFG["display"]["sentence"] if CFG["display"]["sentence"] in sents else (store["order"][0] if store["order"] else None)
    if one:
        s = sents[one]
        sm["one"] = {"id": one, "text": s["text"], "pauses_ms": s["src"]["vad"]["pauses_ms"], "hand_pauses_ms": s["src"]["hand"]["pauses_ms"],
                     "marks": {str(T): {"cut": bool(s["src"]["vad"]["per_T"][str(T)]["cut"]), "fires_s": s["src"]["vad"]["per_T"][str(T)]["fires_s"],
                                        "wait_ms": s["src"]["vad"]["per_T"][str(T)]["wait_ms"]} for T in MARKS if str(T) in s["src"]["vad"]["per_T"]}}
    sm["zero_cut"], sm["identity_max_abs"], sm["pauses"], sm["longest_pause_ms"], sm["median_pause_ms"] = {}, {}, {}, {}, {}
    for src in ("vad", "hand"):
        durs = pause_list(sents, src)
        sm["pauses"][src] = len(durs)
        sm["longest_pause_ms"][src] = max(durs) if durs else None
        sm["median_pause_ms"][src] = float(np.median(durs)) if durs else None
        zero = [r for r in sw[src] if r["pauses"] and r["cut_pauses"] == 0]
        sm["zero_cut"][src] = {"T_ms": zero[0]["T_ms"], "wait_ms_mean": zero[0]["wait_ms_mean"], "under_1s": zero[0]["wait_ms_mean"] < 1000} if zero else None
        sm["identity_max_abs"][src] = max((abs(r["P_cut"] - r["S"]) for r in sw[src] if r["pauses"]), default=None)
    if sm["pauses"]["vad"] and sm["pauses"]["hand"]:
        dp = [abs(a["P_cut"] - b["P_cut"]) for a, b in zip(sw["vad"], sw["hand"])]
        k = int(np.argmax(dp))
        sm["hand_vs_vad"] = {"max_abs_dP": dp[k], "at_T_ms": sw["vad"][k]["T_ms"], "mean_abs_dP": float(np.mean(dp)),
                             "wait_shift_ms_mean": float(np.mean([a["wait_ms_mean"] - b["wait_ms_mean"] for a, b in zip(sw["vad"], sw["hand"])])),
                             "one_pause_is": 1.0 / sm["pauses"]["hand"]}
    sm["by_lang"] = {}
    for lg in LANG_EN:
        e = {}
        for src in ("vad", "hand"):
            durs = pause_list(sents, src, lg)
            e[src] = {"pauses": len(durs), "median_ms": float(np.median(durs)) if durs else None, "max_ms": max(durs) if durs else None,
                      "S": {str(T): (float(E.survival(durs, T)[0]) if durs else None) for T in TABLE_T}}
        sm["by_lang"][lg] = e
    return sm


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


# ── Demo ─────────────────────────────────────────────────────────────────────
class Demo:
    """store：analyse() 的輸出（或從 rehearsal.json 讀回的同一份）。波形從 wavdir/<id>.wav 讀。"""

    def __init__(self, out: Out, store: dict, wavdir: Path, tag: str = ""):
        self.out, self.store, self.wavdir, self.tag = out, store, wavdir, tag
        self.order = store["order"]
        one = CFG["display"]["sentence"]
        self.i = self.order.index(one) if one in self.order else 0
        self.mode, self.stage, self.layers, self.xaxis = "idle", 0, [], "threshold"
        self.fig = self.plt = None
        self._x: dict = {}
        self.font = None

    # 波形與播放
    def wave(self, sid: str) -> np.ndarray | None:
        if sid not in self._x:
            p = self.wavdir / f"{sid}.wav"
            self._x[sid] = C.load_wav(p, FS) if p.exists() else None
        return self._x[sid]

    def play(self) -> None:
        p = self.wavdir / f"{self.sid}.wav"
        if p.exists():
            C.play(p)
        else:
            self.out(f"  （沒有 {p.name}）")

    @property
    def sid(self) -> str:
        return self.order[self.i]

    @property
    def s(self) -> dict:
        return self.store["sentences"][self.sid]

    # 面板
    def panel_one(self, advance: bool = True) -> None:
        o, s = self.out, self.s
        if self.mode == "one" and advance and self.stage == 0:
            self.stage = 1
        elif advance:
            self.stage = 0
        self.mode = "one"
        v, h = s["src"]["vad"], s["src"]["hand"]
        if self.stage == 0:
            o.banner(f"1  one sentence · {self.sid} ({LANG_EN[s['lang']]})  {plain(s['text'])}")
            o(f"  長度 {s['dur_s']:.2f} s；手標：{len(h['ipu_s'])} 段語音、句尾 {s['hand'][-1][1]:.2f} s、句中停頓 {' '.join(f'{d:.0f}' for d in h['pauses_ms']) or '（無）'} ms")
            o(f"  VAD：  {len(v['ipu_s'])} 段語音、最後一段結束 {v['end_s']:.2f} s、句中停頓 {' '.join(f'{d:.0f}' for d in v['pauses_ms']) or '（無）'} ms")
            self.redraw()
            self.play()
        else:
            o(f"  三個門檻在 {self.sid} 上（VAD 的切分）：")
            for T in MARKS:
                r = v["per_T"][str(T)]
                where = "、".join(f"{t:.2f} s" for t in r["fires_s"])
                o(f"    {T:>5} ms   " + (f"{C.RED}句中開口 {len(r['fires_s'])} 次（{where}）{C.RESET}" if r["fires_s"] else f"{C.GREEN}句中沒有開口{C.RESET}")
                  + f"   句尾之後 {r['wait_ms']:.0f} ms 開口" + ("（錄音已結束，假設沉默繼續）" if r["extrapolated"] else ""))
            self.redraw()

    def move(self, d: int | None = None, sid: str | None = None) -> None:
        if sid is not None:
            if sid not in self.order:
                self.out(f"  （這一份裡沒有 {sid}）")
                return
            self.i = self.order.index(sid)
        else:
            self.i = (self.i + d) % len(self.order)
        self.mode, self.stage = "idle", 0
        self.panel_one(advance=False)

    def panel_curve(self, layer: str) -> None:
        o, sw = self.out, self.store["sweep"]
        if self.mode != "curve":
            self.mode, self.layers = "curve", []
        if layer == "sweep" and "sweep" in self.layers and "stats" not in self.layers:
            layer = "stats"
        if layer in self.layers:
            self.redraw()
            return
        if layer != "sweep" and "sweep" not in self.layers:
            self.layers.append("sweep")
        self.layers.append(layer)
        sm = self.store["summary"]
        if layer == "sweep":
            o.banner(f"2  all {sm['sentences']} sentences · the rule at {len(TS)} thresholds · {SRC_EN['vad']}")
            o(f"  {sm['pauses']['vad']} 個句中停頓。每一列：門檻、實際等的格數、句尾之後多等（平均）、被開口的停頓、被開口過的句子")
            o(f"  {'T (ms)':>7}  {'frames':>6}  {'wait (ms)':>9}  {'cut pauses':>12}  {'P_cut':>6}  {'cut sentences':>14}")
            for r in sw["vad"]:
                o(f"  {r['T_ms']:>7}  {r['n_frames']:>6}  {r['wait_ms_mean']:>9.0f}  {r['cut_pauses']:>5} / {r['pauses']:<4}  {f(r['P_cut']):>6}  {r['cut_sentences']:>6} / {r['sentences']:<5}")
            z = sm["zero_cut"]["vad"]
            o(f"  沒有任何停頓被開口的最短門檻：" + (f"{z['T_ms']} ms，句尾之後平均多等 {z['wait_ms_mean']:.0f} ms" if z else f"這 {len(TS)} 個裡沒有") + f"（最長的停頓 {f(sm['longest_pause_ms']['vad'], 0)} ms）")
        elif layer == "stats":
            o.banner("2  + the pause-length statistics (same pauses, counted by sorting their lengths)")
            o(f"  {'T (ms)':>7}  {'P_cut (rule)':>12}  {'S (lengths)':>12}  {'difference':>10}")
            for r in sw["vad"]:
                if r["T_ms"] in TABLE_T or r["T_ms"] in (TS[0], TS[-1]):
                    o(f"  {r['T_ms']:>7}  {f(r['P_cut'], 4):>12}  {f(r['S'], 4):>12}  {f(abs(r['P_cut'] - r['S']), 4) if r['pauses'] else '—':>10}")
            o(f"  {len(TS)} 個門檻上兩者相差最多 {f(sm['identity_max_abs']['vad'], 4)}")
        elif layer == "hand":
            o.banner(f"3  the same sweep on {SRC_EN['hand']}")
            un = self.store.get("labels_unedited") or []
            if un:
                o(f"  {C.RED}注意：{len(un)} / {sm['sentences']} 句的「手標」是沒改過的能量提案（{' '.join(un)}）。這一步現在比的是 Silero 與一個能量門檻，不是 Silero 與人。{C.RESET}")
            hv = sm.get("hand_vs_vad")
            o(f"  句中停頓：VAD 的切分 {sm['pauses']['vad']} 個、手標 {sm['pauses']['hand']} 個（一個停頓 = {f(100 * hv['one_pause_is'], 1) if hv else '—'} 個百分點）")
            o(f"  {'T (ms)':>7}  {'P_cut VAD':>10}  {'P_cut hand':>10}  {'wait VAD':>9}  {'wait hand':>9}")
            for a, b in zip(sw["vad"], sw["hand"]):
                if a["T_ms"] in TABLE_T or a["T_ms"] in (TS[0], TS[-1]):
                    o(f"  {a['T_ms']:>7}  {f(a['P_cut']):>10}  {f(b['P_cut']):>10}  {a['wait_ms_mean']:>9.0f}  {b['wait_ms_mean']:>9.0f}")
            if hv:
                o(f"  P_cut 相差最多 {f(hv['max_abs_dP'])}（在 {hv['at_T_ms']} ms）、平均 {f(hv['mean_abs_dP'])}；句尾之後多等的時間，VAD 比手標平均多 {hv['wait_shift_ms_mean']:.0f} ms")
            z = sm["zero_cut"]["hand"]
            o(f"  手標：沒有任何停頓被開口的最短門檻 " + (f"{z['T_ms']} ms" if z else "不在這幾個裡") + f"（最長的停頓 {f(sm['longest_pause_ms']['hand'], 0)} ms）")
        self.redraw()

    def toggle_x(self) -> None:
        self.xaxis = "wait" if self.xaxis == "threshold" else "threshold"
        self.out(f"  橫軸 → {'句尾之後實際多等的時間（平均，對手標的句尾）' if self.xaxis == 'wait' else '門檻的設定值'}")
        if self.mode != "curve":
            self.panel_curve("sweep")
        else:
            self.redraw()

    def panel_turn(self) -> None:
        o, sw = self.out, self.store["sweep"]["vad"]
        self.mode = "turn"
        o.banner("4  cut at least once in a turn, by the number of pauses in the turn")
        ns = sorted({k for r in sw for k in r["by_n"]}, key=int)
        o(f"  每一格：被開口過的句子 / 那一組的句子；括號是 1 − (1 − S)^n（各次獨立的算法，S 取同一個門檻的全體值）")
        o("  " + f"{'T (ms)':>7}  {'S':>5}  " + "  ".join(f"{'n = ' + k:>18}" for k in ns))
        for r in sw:
            if r["T_ms"] in TABLE_T:
                cells = []
                for k in ns:
                    g = r["by_n"].get(k)
                    cells.append(f"{(str(g['cut_sentences']) + ' / ' + str(g['sentences'])) if g else '—':>9} ({f(E.cut_at_least_once(r['S'], int(k)) if r['S'] is not None else None)})")
                o("  " + f"{r['T_ms']:>7}  {f(r['S']):>5}  " + "  ".join(f"{c:>18}" for c in cells))
        self.redraw()

    def panel_lang(self) -> None:
        o, sm = self.out, self.store["summary"]
        self.mode = "lang"
        o.banner("l  pause statistics by language (the VAD's boundaries)")
        o(f"  {'':>10}  {'sentences':>9}  {'pauses':>6}  {'median':>7}  {'longest':>7}  " + "  ".join(f"{'S(' + str(T) + ')':>8}" for T in TABLE_T))
        for lg in LANG_EN:
            e = sm["by_lang"][lg]["vad"]
            if sm["by_lang_sentences"][lg]:
                o(f"  {LANG_EN[lg]:>10}  {sm['by_lang_sentences'][lg]:>9}  {e['pauses']:>6}  {f(e['median_ms'], 0):>7}  {f(e['max_ms'], 0):>7}  " + "  ".join(f"{f(e['S'][str(T)]):>8}" for T in TABLE_T))
        o("  一個人、刻意錄的句子：每一種語言的停頓數就是上面那一欄。")
        self.redraw()

    def table(self) -> None:
        o, sm = self.out, self.store["summary"]
        o.banner("t  the table on p27", C.AMBER)
        if "one" in sm:
            cuts = [f"{T} ms {'cuts in' if m['cut'] else 'does not'}" for T, m in sm["one"]["marks"].items()]
            o(f"  one sentence ({sm['one']['id']}; pauses {', '.join(f'{d:.0f}' for d in sm['one']['pauses_ms']) or 'none'} ms):  " + " · ".join(cuts))
        z = sm["zero_cut"]["vad"]
        o("  no cut-in and under one second of waiting?  " + (f"{'yes' if z['under_1s'] else 'no'}: the shortest threshold with no cut-in is {z['T_ms']} ms; mean wait after the end {z['wait_ms_mean']:.0f} ms" if z
                                                              else f"no threshold up to {TS[-1]} ms has zero cut-ins") + f"  (longest pause {f(sm['longest_pause_ms']['vad'], 0)} ms, {sm['pauses']['vad']} pauses)")
        o(f"  swept curve against the pause-length statistics:  largest gap over {len(TS)} thresholds {f(sm['identity_max_abs']['vad'], 4)}")
        hv = sm.get("hand_vs_vad")
        un = self.store.get("labels_unedited") or []
        if un:
            o(f"  {C.RED}the same sweep on hand-marked boundaries:  NOT AVAILABLE — {len(un)} of {sm['sentences']} sentences still carry the energy proposal unchanged; "
              f"what follows compares two detectors, not a detector with a person{C.RESET}")
        if hv:
            o(f"  the same sweep on {'the stored boundaries' if un else 'hand-marked boundaries'}:  P_cut differs by at most {f(hv['max_abs_dP'])} (at {hv['at_T_ms']} ms), {f(hv['mean_abs_dP'])} on average; "
              f"{sm['pauses']['vad']} pauses against {sm['pauses']['hand']}; the wait is {hv['wait_shift_ms_mean']:.0f} ms longer with the VAD")
        zh, nan = sm["by_lang"]["zh"]["vad"], sm["by_lang"]["nan"]["vad"]
        if nan["pauses"]:
            o(f"  Taiwanese (n = {sm['by_lang_sentences']['nan']} sentences, {nan['pauses']} pauses) against Mandarin ({zh['pauses']} pauses):  "
              + " · ".join(f"S({T}) {f(nan['S'][str(T)])} / {f(zh['S'][str(T)])}" for T in TABLE_T))
        o(f"  [{self.store['how']}{'; ' + self.tag if self.tag else ''}]")

    # 圖
    def make_fig(self):
        import matplotlib.pyplot as plt
        for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[k] = []
        warnings.filterwarnings("ignore", message="Glyph .* missing from font")
        self.plt = plt
        self.font = cjk_font_for("".join(s["text"] for s in self.store["sentences"].values()))
        d = CFG["display"]
        self.fig = plt.figure(figsize=(d["fig_w"], d["fig_h"]))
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
        if self.mode == "one":
            self._draw_one()
        elif self.mode == "curve":
            self._draw_curve()
        elif self.mode == "turn":
            self._draw_turn()
        elif self.mode == "lang":
            self._draw_lang()
        else:
            fig.text(0.5, 0.55, "W12 Demo 1 — one threshold, one curve", ha="center", fontsize=24, weight="bold")
            fig.text(0.5, 0.45, "1  one sentence     2  all sentences     3  hand-marked boundaries     t  table     h  menu", ha="center", fontsize=14, color="#555555")
        fig.text(0.995, 0.005, self._note(), ha="right", va="bottom", fontsize=9, color="#888888")

    def _draw_one(self) -> None:
        s, sid = self.s, self.sid
        v, h = s["src"]["vad"], s["src"]["hand"]
        gs = self.fig.add_gridspec(2, 1, height_ratios=[3, 2], hspace=0.12, left=0.07, right=0.98, top=0.9, bottom=0.09)
        ax, bx = self.fig.add_subplot(gs[0]), self.fig.add_subplot(gs[1])
        x = self.wave(sid)
        dur = s["dur_s"]
        if x is not None:
            t = np.arange(len(x)) / FS
            ax.plot(t, x / (np.max(np.abs(x)) + 1e-9), color="#555555", lw=0.6)
        for a, b in h["ipu_s"]:
            ax.axvspan(a, b, color="#1f7a4d", alpha=0.13, lw=0)
        end = s["hand"][-1][1]
        ax.axvline(end, color="#1f7a4d", ls="--", lw=1.6)
        ax.text(end, -1.22, " hand-marked end", color="#1f7a4d", fontsize=12, va="bottom", ha="left")
        for (a, b), d in zip(h["pauses_s"], h["pauses_ms"]):
            ax.text((a + b) / 2, 1.08, f"{d:.0f} ms", ha="center", va="bottom", fontsize=12, color="#1f7a4d")
        ax.set_ylim(-1.25, 1.78)
        ax.set_xlim(0, dur)
        ax.set_yticks([])
        ax.tick_params(labelbottom=False)
        kw = {"fontproperties": self.font} if self.font is not None else {}
        ax.set_title(f"{sid} · {LANG_EN[s['lang']]} · {plain(s['text'])}", fontsize=16, loc="left", **kw)
        if self.stage >= 1:
            for k, T in enumerate(MARKS):
                r, col = v["per_T"][str(T)], MARK_COL[k % len(MARK_COL)]
                y = 1.72 - 0.15 * k
                for tf in r["fires_s"]:
                    for axx in (ax, bx):
                        axx.axvline(tf, color=col, lw=2.2)
                    ax.text(tf, y, f" {T} ms: cuts in", color=col, fontsize=12, weight="bold", va="top", ha="left")
                tf = r["end_fire_s"]
                if tf <= dur:
                    right = tf > 0.86 * dur
                    for axx in (ax, bx):
                        axx.axvline(tf, color=col, lw=2.2, ls=":")
                    ax.text(tf, -0.72 - 0.16 * k, f"{T} ms: +{r['wait_ms']:.0f} " if right else f" {T} ms: +{r['wait_ms']:.0f}", color=col, fontsize=12, va="top", ha="right" if right else "left")
        pr = np.asarray(s["probs"])
        hop = self.store["hop_ms"]["vad"] / 1000
        bx.step(np.arange(len(pr) + 1) * hop, np.concatenate([pr, pr[-1:]]), where="post", color=COL["vad"], lw=1.3)
        bx.axhline(float(CFG["vad"]["threshold"]), color="#999999", lw=0.8, ls="--")
        for a, b in v["ipu_s"]:
            bx.axvspan(a, b, ymin=0.0, ymax=0.06, color=COL["vad"], lw=0)
        for (a, b), d in zip(v["pauses_s"], v["pauses_ms"]):
            bx.text((a + b) / 2, 0.52, f"{d:.0f} ms", ha="center", va="bottom", fontsize=12, color=COL["vad"])
        bx.set_ylim(-0.02, 1.08)
        bx.set_xlim(0, dur)
        bx.set_ylabel("VAD: P(speech)", fontsize=12)
        bx.set_xlabel("time (s)", fontsize=12)

    def _xs(self, src: str) -> list[float]:
        return [r["wait_ms_mean"] if self.xaxis == "wait" else r["T_ms"] for r in self.store["sweep"][src]]

    def _draw_curve(self) -> None:
        ax = self.fig.add_axes([0.08, 0.11, 0.88, 0.8])
        sw, dn, sm = self.store["sweep"], self.store["dense"], self.store["summary"]
        if "stats" in self.layers and self.xaxis == "threshold":
            ax.step(dn["vad"]["T_ms"], dn["vad"]["S"], where="post", color=COL["stats"], lw=5, alpha=0.45,
                    label=f"pause-length statistics: share of the {sm['pauses']['vad']} pauses at least this long")
        if "sweep" in self.layers:
            ax.plot(self._xs("vad"), [r["P_cut"] for r in sw["vad"]], "o-", color=COL["vad"], lw=1.4, ms=8,
                    label=f"the rule on {SRC_EN['vad']}: share of pauses it speaks into")
        if "hand" in self.layers:
            if self.xaxis == "threshold":
                ax.step(dn["hand"]["T_ms"], dn["hand"]["S"], where="post", color=COL["hand"], lw=1.2, alpha=0.6)
            ax.plot(self._xs("hand"), [r["P_cut"] for r in sw["hand"]], "s", color=COL["hand"], ms=8, mfc="none", mew=2,
                    label=f"the rule on {'UNEDITED ENERGY-GATE boundaries (not hand marks)' if self.store.get('labels_unedited') else SRC_EN['hand']} ({sm['pauses']['hand']} pauses)")
        ax.set_xlim(0, max(TS) + 100 if self.xaxis == "threshold" else max(max(self._xs("vad")), max(TS)) + 150)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("threshold setting (ms)" if self.xaxis == "threshold" else "extra wait after the hand-marked end, mean over sentences (ms)", fontsize=14)
        ax.set_ylabel("share of mid-turn pauses the rule speaks into", fontsize=14)
        ax.set_title(f"{sm['sentences']} sentences, {len(TS)} thresholds", fontsize=16, loc="left")
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=12, loc="upper right")

    def _draw_turn(self) -> None:
        ax = self.fig.add_axes([0.08, 0.11, 0.88, 0.8])
        sw = self.store["sweep"]["vad"]
        ns = sorted({k for r in sw for k in r["by_n"]}, key=int)
        cols = ["#888888", "#1f4e9c", "#c0392b", "#6c3483", "#1f7a4d"]
        for j, k in enumerate(ns):
            c = cols[j % len(cols)]
            tot = sw[0]["by_n"][k]["sentences"]
            ax.plot([r["T_ms"] for r in sw], [r["by_n"][k]["cut_sentences"] / r["by_n"][k]["sentences"] for r in sw], "o-", color=c, ms=7,
                    label=f"{k} pause{'s' if k != '1' else ''} in the turn ({tot} sentences): cut at least once")
            if int(k) > 0:
                ax.plot([r["T_ms"] for r in sw], [E.cut_at_least_once(r["S"], int(k)) for r in sw], "--", color=c, lw=1.2, label=f"1 − (1 − S)^{k}")
        ax.set_xlim(0, max(TS) + 100)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("threshold setting (ms)", fontsize=14)
        ax.set_ylabel("share of turns cut into at least once", fontsize=14)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=12, loc="upper right")

    def _draw_lang(self) -> None:
        ax = self.fig.add_axes([0.08, 0.11, 0.88, 0.8])
        sents, sm = self.store["sentences"], self.store["summary"]
        grid = self.store["dense"]["vad"]["T_ms"]
        for lg in LANG_EN:
            durs = pause_list(sents, "vad", lg)
            if durs:
                ax.step(grid, E.survival(durs, grid), where="post", color=COL[lg], lw=2.4,
                        label=f"{LANG_EN[lg]}: {sm['by_lang_sentences'][lg]} sentences, {len(durs)} pauses")
        ax.set_xlim(0, max(TS) + 100)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("threshold setting (ms)", fontsize=14)
        ax.set_ylabel("share of pauses at least this long", fontsize=14)
        ax.set_title("one speaker, scripted sentences", fontsize=14, loc="left")
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=12, loc="upper right")

    # 鍵
    def menu(self) -> None:
        o = self.out
        o(f"\n  {len(self.order)} 句：{' '.join(self.order)}" + (f"   略過：{' '.join(self.store['skipped'])}" if self.store.get("skipped") else ""))
        o("  1 一句話（再按：三個門檻）   ] [ 下一句／上一句   w W1 那一句   p 再播   |   2 掃門檻的曲線（再按：疊停頓長度的統計）   3 疊手標的邊界")
        o("  x 換橫軸   4 依停頓數分組   l 依語言   t 表   h 選單   q 離開")

    def dispatch(self, k: str | None) -> bool:
        if k == "1": self.panel_one()
        elif k in ("]", "n"): self.move(+1)
        elif k in ("[", "b"): self.move(-1)
        elif k == "w": self.move(sid="w1")
        elif k == "p": self.play()
        elif k == "2": self.panel_curve("sweep")
        elif k == "3": self.panel_curve("hand")
        elif k == "x": self.toggle_x()
        elif k == "4": self.panel_turn()
        elif k == "l": self.panel_lang()
        elif k == "t": self.table()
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
        for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[k] = []
        warnings.filterwarnings("ignore", message="Glyph .* missing from font")
        self.plt = plt
        self.font = cjk_font_for("".join(s["text"] for s in self.store["sentences"].values()))
        d = CFG["display"]
        folder.mkdir(parents=True, exist_ok=True)

        def shot(name: str) -> None:
            self.fig = plt.figure(figsize=(d["fig_w"], d["fig_h"]))
            self.draw()
            self.fig.savefig(folder / f"{name}.png", dpi=100)
            plt.close(self.fig)
            self.fig = None

        self.dispatch("1"); self.dispatch("1"); shot(f"one_{self.sid}")
        if "w1" in self.order and self.sid != "w1":
            self.dispatch("w"); self.dispatch("1"); shot("one_w1")
        self.dispatch("2"); shot("curve_1_sweep")
        self.dispatch("2"); shot("curve_2_stats")
        self.dispatch("3"); shot("curve_3_hand")
        self.dispatch("x"); shot("curve_4_wait"); self.dispatch("x")
        self.dispatch("4"); shot("turn")
        self.dispatch("l"); shot("lang")
        self.table()

    def versions(self) -> dict:
        v = C.versions()
        from importlib import metadata
        for pkg in ("torch", "silero-vad", "onnxruntime"):
            try:
                v[pkg] = metadata.version(pkg)
            except Exception:
                v[pkg] = None
        return v

    def save(self, folder: Path, stem: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        log = {"time": C.now(), "tag": self.tag, "versions": self.versions(), "config": CFG, "store": self.store}
        (folder / f"{stem}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
        (folder / f"{stem}.txt").write_text(self.out.text(), encoding="utf-8")
        C.note(f"  存在 {folder}/（{stem}.json、{stem}.txt）")


# ── 素材 ─────────────────────────────────────────────────────────────────────
def status() -> list[dict]:
    lab = load_labels()
    return [{**s, "recorded": (AUDIO / f"{s['id']}.wav").exists(), "labelled": s["id"] in lab} for s in SENT]


def list_sentences() -> None:
    C.banner("錄音清單（sentences.toml）", C.AMBER)
    un = unedited_labels()
    for s in status():
        mark = (C.GREEN + "錄" if s["recorded"] else C.GREY + "－") + C.RESET + ((C.AMBER + "提" if s["id"] in un else C.GREEN + "標") if s["labelled"] else C.GREY + "－") + C.RESET
        print(f"  {mark}  {s['id']:<4} {LANG_ZH[s['lang']]}  {script(s)}")
    st = status()
    print(f"\n  錄了 {sum(s['recorded'] for s in st)} / {len(st)}、標了 {sum(s['labelled'] for s in st)} / {len(st)}。"
          + (f"其中 {len(un)} 句存的是沒改過的能量提案（「提」）。" if un else "")
          + "\n  ./present.sh record（接著錄） → ./present.sh label（接著標） → ./present.sh check → ./present.sh rehearse")


def tail_silence(x: np.ndarray) -> tuple[float, int]:
    """（最後一段語音之後還有幾秒、能量切分看到幾個句中空隙）——只用來提醒重錄，不進任何數字。"""
    segs = propose(x)
    if not segs:
        return 0.0, 0
    return len(x) / FS - segs[-1][1], len(segs) - 1


def load_items(only_ready: bool = True) -> list[dict]:
    lab = load_labels()
    items = []
    for s in SENT:
        p = AUDIO / f"{s['id']}.wav"
        if p.exists() and s["id"] in lab and lab[s["id"]].get("segments"):
            items.append({"id": s["id"], "lang": s["lang"], "text": s["text"], "x": C.load_wav(p, FS), "hand": lab[s["id"]]["segments"]})
    return items


def record(which: str | None) -> None:
    rc = CFG["record"]
    AUDIO.mkdir(exist_ok=True)
    todo = []
    for s in SENT:
        p = AUDIO / f"{s['id']}.wav"
        if "copy_from" in s:
            src = (HERE / s["copy_from"]).resolve()
            if not p.exists() and src.exists():
                C.save_wav(p, C.load_wav(src, FS), FS)
                print(f"  {s['id']}：從 {s['copy_from']} 複製過來 → audio/{s['id']}.wav")
            elif not p.exists():
                print(f"  {C.AMBER}{s['id']}：找不到 {s['copy_from']}（那個檔不進版控，只在錄它的那台機器上）；沒有它也能跑，只是少一句{C.RESET}")
            continue
        if which in (None, "next") and p.exists():
            continue
        if which not in (None, "next", "all") and s["id"] != which:
            continue
        todo.append(s)
    if which not in (None, "next", "all") and not todo and "copy_from" not in by_id(which):
        sys.exit(f"沒有 {which}")
    if not todo:
        print("  沒有要錄的（全部錄過了；要重錄某一句：./present.sh record <id>，全部重錄：record all）")
        return
    C.banner(f"錄 {len(todo)} 句，每句 {rc['seconds']:g} 秒 → audio/<id>.wav", C.AMBER)
    print("  用內建麥克風或有線麥克風（不要藍牙），安靜的房間，離麥克風一個手臂以內、每一句同樣的距離。")
    print("  念成對語音助理說的話；‖ 的地方照括號裡的說明停。講完之後保持安靜，等畫面說錄完。")
    print("  每一句錄完：Enter 留下、r 重錄、p 聽一次、q 先停（下次 ./present.sh record 會接著錄）。")
    for k, s in enumerate(todo):
        while True:
            print(f"\n{C.BOLD}[{k + 1}/{len(todo)}] {s['id']}（{LANG_ZH[s['lang']]}）{C.RESET}\n    {script(s)}")
            try:
                input("    按 Enter 開始錄……")
            except EOFError:
                pass
            time.sleep(float(rc["countdown_s"]))
            print(f"    {C.RED}● 錄音中{C.RESET}")
            x = C.record(float(rc["seconds"]), FS)
            p = AUDIO / f"{s['id']}.wav"
            C.save_wav(p, x, FS)
            tail, gaps = tail_silence(x)
            peak = float(np.max(np.abs(x)))
            print(f"    ■ 錄完。峰值 {peak:.3f}、句尾之後的安靜約 {tail:.1f} 秒、能量上看到 {gaps} 個空隙（清單上是 {s['text'].count(BAR)} 個）")
            if peak < 0.02:
                print(f"    {C.RED}幾乎沒錄到東西：麥克風權限（系統設定 → 隱私權 → 麥克風 → 這個終端機）或輸入裝置不對（./present.sh check）{C.RESET}")
            if peak > 0.985:
                print(f"    {C.AMBER}削波了：離麥克風遠一點或把輸入音量調小{C.RESET}")
            if tail < float(rc["min_tail_s"]):
                print(f"    {C.AMBER}句尾之後的安靜不到 {rc['min_tail_s']:g} 秒：講快一點開始，或把 [record] seconds 調大，重錄這一句{C.RESET}")
            lab = load_labels()
            if s["id"] in lab:
                lab.pop(s["id"])
                save_labels(lab)
                print(f"    （這一句舊的手標已作廢，要重新 ./present.sh label {s['id']}）")
            nxt = ""
            while nxt not in ("\n", "\r", "r", "q"):
                print("    Enter 留下／r 重錄／p 聽／q 停：", end="", flush=True)
                nxt = C.getkey()
                print()
                if nxt == "p":
                    C.play(p)
            if nxt == "q":
                print("  停在這裡。./present.sh record 會接著錄。")
                return
            if nxt != "r":
                break
    print("\n下一步：./present.sh label（手標每一句的語音邊界）")


# ── 手標 ─────────────────────────────────────────────────────────────────────
class Labeler:
    """一個視窗標一句。邊界是一串時刻，兩兩一對：第 1–2 個之間是語音、第 3–4 個之間是語音……所以個數要是偶數。
    點一下：附近有邊界就拿掉它，沒有就加一個。"""

    def __init__(self, s: dict, x: np.ndarray, segs: list, plt, font=None):
        self.s, self.x, self.plt, self.font = s, x, plt, font
        self.b = sorted(round(float(t), 3) for seg in segs for t in seg)
        self.start = list(self.b)
        self.result: str = "quit"
        self.view = (0.0, len(x) / FS)
        self.cursor = 0.0
        self.fig = plt.figure(figsize=(CFG["display"]["fig_w"], 6.6))
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_move)
        self.draw()

    def segments(self) -> list[list[float]]:
        return [[self.b[i], self.b[i + 1]] for i in range(0, len(self.b) - 1, 2)]

    def toggle(self, t: float) -> None:
        tol = 0.012 * (self.view[1] - self.view[0])
        near = [k for k, v in enumerate(self.b) if abs(v - t) <= tol]
        if near:
            self.b.pop(min(near, key=lambda k: abs(self.b[k] - t)))
        else:
            self.b = sorted(self.b + [round(float(t), 3)])

    def draw(self) -> None:
        fig, x = self.fig, self.x
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.08, left=0.05, right=0.99, top=0.88, bottom=0.14)
        ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        t = np.arange(len(x)) / FS
        ax.plot(t, x / (np.max(np.abs(x)) + 1e-9), color="#444444", lw=0.6)
        S = dsp.spectrogram_db(x, FS, 25.0, 5.0, 512)
        bx.imshow(S, origin="lower", aspect="auto", extent=(0, len(x) / FS, 0, FS / 2000), cmap="gray_r", vmin=S.max() - 60, vmax=S.max())
        bx.set_ylim(0, 5)
        for a, b in self.segments():
            for axx in (ax, bx):
                axx.axvspan(a, b, color="#1f7a4d", alpha=0.16, lw=0)
            ax.text((a + b) / 2, 1.05, "speech", ha="center", va="bottom", fontsize=10, color="#1f7a4d")
        for v in self.b:
            for axx in (ax, bx):
                axx.axvline(v, color="#1f7a4d", lw=1.4)
        segs = self.segments()
        for (a0, b0), (a1, b1) in zip(segs[:-1], segs[1:]):
            ax.text((b0 + a1) / 2, -1.18, f"{1000 * (a1 - b0):.0f} ms", ha="center", va="bottom", fontsize=11, color="#c0392b")
        for axx in (ax, bx):
            axx.set_xlim(*self.view)
        ax.set_ylim(-1.22, 1.25)
        ax.set_yticks([])
        ax.tick_params(labelbottom=False)
        bx.set_ylabel("kHz")
        bx.set_xlabel("time (s)")
        kw = {"fontproperties": self.font} if self.font is not None else {}
        odd = ("   （還是起始的提案，沒有改過）" if self.b == self.start else "") if len(self.b) % 2 == 0 else "   ← 邊界是奇數個，還不能存"
        fig.suptitle(f"{self.s['id']} · {plain(self.s['text'])}    {len(segs)} 段語音、{max(len(segs) - 1, 0)} 個停頓（清單上 {self.s['text'].count(BAR)} 個）{odd}", fontsize=13, x=0.05, ha="left", **kw)
        fig.text(0.05, 0.02, "點一下：加一個邊界／拿掉附近那一個　　空白鍵：播整句　　p：播游標所在的那一段　　z：放大游標附近　　a：看全部　　r：回到起始的提案　　Enter：存、下一句　　s：跳過　　q：停",
                 fontsize=10, color="#555555", **kw)
        fig.canvas.draw_idle()

    def on_move(self, ev) -> None:
        if ev.xdata is not None:
            self.cursor = float(ev.xdata)

    def on_click(self, ev) -> None:
        if ev.xdata is None or ev.button != 1:
            return
        self.toggle(float(ev.xdata))
        self.draw()

    def play_span(self, a: float, b: float) -> None:
        tmp = RUNS / "_tmp" / "label.wav"
        C.save_wav(tmp, self.x[int(a * FS):int(b * FS)], FS)
        C.play(tmp)

    def on_key(self, ev) -> None:
        k = ev.key
        if k == " ":
            self.play_span(0, len(self.x) / FS)
        elif k == "p":
            cuts = [0.0] + self.b + [len(self.x) / FS]
            j = int(np.searchsorted(cuts, self.cursor, side="right")) - 1
            j = min(max(j, 0), len(cuts) - 2)
            self.play_span(cuts[j], cuts[j + 1])
        elif k == "z":
            self.view = (max(0.0, self.cursor - 0.75), min(len(self.x) / FS, self.cursor + 0.75))
            self.draw()
        elif k == "a":
            self.view = (0.0, len(self.x) / FS)
            self.draw()
        elif k == "r":
            self.b = list(self.start)
            self.draw()
        elif k in ("enter", "return"):
            if len(self.b) % 2 or len(self.b) < 2:
                print("    邊界要是偶數個（一段語音一個起點一個終點）")
                return
            self.result = "save"
            self.plt.close(self.fig)
        elif k == "s":
            self.result = "skip"
            self.plt.close(self.fig)
        elif k == "q":
            self.result = "quit"
            self.plt.close(self.fig)


def label(which: str | None) -> None:
    import matplotlib.pyplot as plt
    for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
        plt.rcParams[k] = []
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")
    lab = load_labels()
    todo = [s for s in SENT if (AUDIO / f"{s['id']}.wav").exists()
            and (which == "all" or s["id"] == which or (which in (None, "next") and s["id"] not in lab))]
    if not todo:
        print("  沒有要標的（要重標某一句：./present.sh label <id>；全部重看一遍：label all）")
        return
    font = cjk_font_for("".join(s["text"] for s in SENT) + "點一下加個邊界拿掉附近那空白鍵播整句游標所在的段放大看全部回到起始提案存跳過停語音頓清單上還不能奇數")
    C.banner(f"手標 {len(todo)} 句 → data/labels.json", C.AMBER)
    print("  綠色的是語音。標的是你聽到的：每一段語音的起點與終點；最後一個邊界就是這一句真正的句尾。")
    print("  「嗯」「那個」算語音。塞音前那種幾十毫秒的閉合不算停頓——不到 0.1 秒的空隙程式本來就不當成停頓。")
    for s in todo:
        x = C.load_wav(AUDIO / f"{s['id']}.wav", FS)
        segs = lab[s["id"]]["segments"] if s["id"] in lab else propose(x)
        L = Labeler(s, x, segs, plt, font)
        plt.show()
        if L.result == "save":
            lab[s["id"]] = {"segments": L.segments(), "time": C.now(), "seeded_from": "previous label" if s["id"] in lab else "energy proposal",
                            "edited": L.b != L.start}
            save_labels(lab)
            ps = [1000 * (b[0] - a[1]) for a, b in zip(L.segments()[:-1], L.segments()[1:])]
            print(f"  {s['id']}：{len(L.segments())} 段語音、句尾 {L.segments()[-1][1]:.2f} s、停頓 {' '.join(f'{p:.0f}' for p in ps) or '（無）'} ms")
        elif L.result == "quit":
            print("  停在這裡。./present.sh label 會接著標。")
            return
    un = unedited_labels()
    if un:
        print(f"\n  {C.AMBER}{len(un)} 句存的仍是能量門檻的提案、沒有改過：{' '.join(un)}。提案常把詞與詞之間的閉合當成停頓、把句尾之後的雜音當成語音——"
              f"./present.sh label all 逐句看過（至少看最後一個邊界是不是真正的句尾）。{C.RESET}")
    print("\n下一步：./present.sh check → ./present.sh rehearse")


# ── fake ─────────────────────────────────────────────────────────────────────
def fake_items(n: int | None = None, seed: int | None = None, folder: Path | None = None) -> list[dict]:
    """合成的「句子」：幾段嗡嗡聲（synth_vowel）之間夾著只有底噪的停頓；手標 = 合成時用的邊界。"""
    fk = CFG["fake"]
    rng = np.random.default_rng(int(fk["seed"]) if seed is None else seed)
    n = int(fk["n"]) if n is None else n
    items = []
    langs = ["zh"] * (n - 2 * (n // 5)) + ["nan"] * (n // 5) + ["en"] * (n // 5)
    for k in range(n):
        npz = int(rng.integers(1, 3))
        t, segs, parts = 0.6, [], [np.zeros(int(0.6 * FS))]
        for j in range(npz + 1):
            d = float(rng.uniform(0.5, 1.3))
            f0 = np.linspace(rng.uniform(110, 150), rng.uniform(90, 120), int(d * FS))
            v = dsp.synth_vowel(FS, d, f0, (700, 1200, 2500))
            v = v / (np.max(np.abs(v)) + 1e-9) * 0.3 * np.hanning(len(v)) ** 0.25
            parts.append(v)
            segs.append([round(t, 3), round(t + d, 3)])
            t += d
            if j < npz:
                p = round(float(rng.gamma(2.0, 0.3)) + 0.12, 2)
                parts.append(np.zeros(int(round(p * FS))))
                t += int(round(p * FS)) / FS
        parts.append(np.zeros(int(2.6 * FS)))
        x = np.concatenate(parts) + 0.001 * rng.standard_normal(sum(len(p) for p in parts))
        it = {"id": f"f{k + 1:02d}", "lang": langs[k], "text": BAR.join(["FAKE"] * (npz + 1)), "x": x, "hand": segs}
        items.append(it)
        if folder is not None:
            C.save_wav(folder / f"{it['id']}.wav", x, FS)
    return items


# ── check ────────────────────────────────────────────────────────────────────
def check(no_audio: bool = False) -> None:
    C.banner("課前體檢", C.AMBER)
    res: dict = {"time": C.now(), "versions": Demo(Out(), {"order": [], "sentences": {}}, RUNS).versions()}
    print("  版本：" + "、".join(f"{k} {v}" for k, v in res["versions"].items() if k != "platform"))
    print(f"  onnxruntime：{'有 ' + res['versions']['onnxruntime'] if res['versions']['onnxruntime'] else '沒有（這個 demo 不需要；Demo 2 的 Smart Turn 要）'}")
    try:
        det = Silero()
        rng = np.random.default_rng(0)
        x = 0.01 * rng.standard_normal(10 * FS)
        t0 = time.perf_counter()
        pr = det.probs(x)
        dt = time.perf_counter() - t0
        res["silero"] = {"how": det.how, "frames": len(pr), "seconds_per_10s": dt, "max_prob_on_noise": float(pr.max())}
        print(f"  Silero VAD：載得起來；10 秒的訊號 {len(pr)} 格、{dt:.2f} 秒；白噪音上最高的機率 {pr.max():.2f}")
    except Exception as e:
        res["silero"] = {"error": repr(e)}
        print(f"  {C.RED}Silero VAD 載不起來：{e!r}（../w10_d1_echo_nlms/setup.sh 會把 silero-vad 裝進共用 .venv）{C.RESET}")
        det = None
    st = status()
    res["recorded"] = [s["id"] for s in st if s["recorded"]]
    res["labelled"] = [s["id"] for s in st if s["labelled"]]
    print(f"  錄音 {len(res['recorded'])} / {len(st)}、手標 {len(res['labelled'])} / {len(st)}"
          + ("" if len(res["recorded"]) == len(st) else f"   還沒錄：{' '.join(s['id'] for s in st if not s['recorded'])}")
          + ("" if len(res["labelled"]) == len(st) else f"   還沒標：{' '.join(s['id'] for s in st if not s['labelled'])}"))
    res["labels_unedited"] = unedited_labels()
    if res["labels_unedited"]:
        print(f"  {C.RED}{len(res['labels_unedited'])} 句的「手標」與能量門檻的提案逐字相同（沒有改過）：{' '.join(res['labels_unedited'])}{C.RESET}")
        print(f"  {C.RED}→ 鍵 3（手標的邊界）與「句尾之後多等多久」在這幾句上不是對人標的邊界算的。./present.sh label all 逐句看過再彩排。{C.RESET}")
    lab = load_labels()
    res["sentences"] = {}
    for s in st:
        if not s["recorded"]:
            continue
        x = C.load_wav(AUDIO / f"{s['id']}.wav", FS)
        e: dict = {"dur_s": len(x) / FS, "peak": float(np.max(np.abs(x)))}
        msg = []
        if s["labelled"]:
            segs = lab[s["id"]]["segments"]
            e["tail_s"] = len(x) / FS - segs[-1][1]
            ht = E.turn(E.activity_from_segments(segs, len(x) // HOP["hand"] + 1, HOP["hand"], FS), HOP["hand"], FS, segs[0][0], segs[-1][1], MIN_PAUSE)
            e["hand_pauses"] = len(ht["pauses"]) if ht else 0
            if e["tail_s"] < float(CFG["record"]["min_tail_s"]):
                msg.append(f"句尾之後只有 {e['tail_s']:.2f} 秒（比 {CFG['record']['min_tail_s']:g} 短：長的門檻要靠「假設沉默繼續」才開得了口）")
            if e["hand_pauses"] != s["text"].count(BAR):
                msg.append(f"手標 {e['hand_pauses']} 個停頓、清單上 {s['text'].count(BAR)} 個")
            if det is not None:
                a = det.probs(x) >= float(CFG["vad"]["threshold"])
                tr = E.turn(a, HOP["vad"], FS, segs[0][0], segs[-1][1], MIN_PAUSE, float(CFG["sweep"]["lead_s"]))
                e["vad_pauses"] = len(tr["pauses"]) if tr else None
                if tr is None:
                    msg.append("VAD 在這一句上沒有找到語音")
                elif e["vad_pauses"] != e["hand_pauses"]:
                    msg.append(f"VAD 的切分 {e['vad_pauses']} 個停頓、手標 {e['hand_pauses']} 個")
        if e["peak"] < 0.02:
            msg.append("幾乎沒有聲音")
        res["sentences"][s["id"]] = e
        if msg:
            print(f"    {C.AMBER}{s['id']}{C.RESET}：" + "；".join(msg))
    print("  （上面列的不一定是錯：VAD 與手標數到的停頓數不同，本來就是鍵 3 要看的事。句尾太短、沒有聲音才需要重錄。）")
    if no_audio:
        print("  --no-audio：跳過音訊裝置")
    else:
        try:
            import sounddevice as sd
            di, do = sd.query_devices(kind="input"), sd.query_devices(kind="output")
            res["devices"] = {"input": di["name"], "output": do["name"], "input_fs": di["default_samplerate"], "output_fs": do["default_samplerate"]}
            print(f"  輸入：{di['name']}（{di['default_samplerate']:g} Hz）   輸出：{do['name']}（{do['default_samplerate']:g} Hz）")
            if any(w in (di["name"] + do["name"]).lower() for w in ("airpods", "bluetooth")):
                print(f"  {C.RED}輸入或輸出是藍牙裝置：錄音請用內建或有線麥克風{C.RESET}")
        except Exception as e:
            res["devices"] = {"error": repr(e)}
            print(f"  {C.RED}音訊裝置查不到：{e!r}{C.RESET}")
    RUNS.mkdir(exist_ok=True)
    (RUNS / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"  → runs/check.json")


# ── export ───────────────────────────────────────────────────────────────────
def export() -> None:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    st = log["store"]
    if st["how"].startswith("STAND-IN"):
        sys.exit("runs/rehearsal/ 是替身偵測器跑的，不匯出")
    data = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    keep = ("T_ms", "n_frames", "pauses", "cut_pauses", "P_cut", "S", "sentences", "cut_sentences", "wait_ms_mean", "wait_ms_median", "extrapolated", "by_lang", "by_n")
    data["demo1"] = {
        "source": "demos/w12_d1_threshold_curve/runs/rehearsal/rehearsal.json", "time": log["time"], "how": st["how"],
        "fs": st["fs"], "hop_ms": st["hop_ms"], "min_pause_ms": st["min_pause_ms"], "thresholds_ms": st["thresholds_ms"],
        "versions": {k: log["versions"].get(k) for k in ("python", "numpy", "scipy", "matplotlib", "torch", "silero-vad")},
        "order": st["order"], "skipped": st.get("skipped", []), "labels_unedited": st.get("labels_unedited", []), "summary": st["summary"],
        "sweep": {s: [{k: r[k] for k in keep} for r in st["sweep"][s]] for s in ("vad", "hand")},
        "dense": st["dense"],
        "pauses_ms": {s: {sid: e["src"][s]["pauses_ms"] for sid, e in st["sentences"].items()} for s in ("vad", "hand")},
        "lang": {sid: e["lang"] for sid, e in st["sentences"].items()},
    }
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"→ {METRICS}（demo1：{len(st['order'])} 句、{st['summary']['pauses']['vad']} 個停頓）")


# ── selftest ─────────────────────────────────────────────────────────────────
def selftest() -> None:
    C.banner("selftest（不需要模型、麥克風、錄音）", C.AMBER)
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")
    bad = 0

    def chk(name: str, cond: bool, extra: str = "") -> None:
        nonlocal bad
        bad += 0 if cond else 1
        print(f"  {C.GREEN + '✓' if cond else C.RED + '✗'}{C.RESET} {name}" + (f"   {C.GREY}{extra}{C.RESET}" if extra else ""))

    # 1. 小工具
    a = np.array([0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    chk("runs()", E.runs(a) == [(1, 3), (6, 7), (9, 11)])
    chk("frames_for：100 ms 在 32 ms 一格下是 4 格、800 ms 是 25 格、在 10 ms 一格下是 10 格",
        (E.frames_for(100, 512, 16000), E.frames_for(800, 512, 16000), E.frames_for(801, 512, 16000), E.frames_for(100, 160, 16000)) == (4, 25, 26, 10))
    chk("rule()：語音出現之前的沉默不開口；一段沉默只開口一次", E.rule(a, 2) == [5, 9, 13] and E.rule(a, 3) == [6, 14] and E.rule(a, 1)[0] == 4)
    chk("rule() 是因果的：把未來的格改掉，之前開口的時刻不變", E.rule(np.concatenate([a[:8], ~a[8:]]), 3)[:1] == E.rule(a, 3)[:1])
    # 2. turn()：併掉短的空隙、手標決定哪幾段屬於這一輪
    hop, fs = 160, 16000
    act = E.activity_from_segments([[0.5, 1.0], [1.05, 1.5], [2.0, 2.4], [5.0, 5.2]], 700, hop, fs)
    tr = E.turn(act, hop, fs, 0.5, 2.4, 100.0)
    chk("turn()：50 ms 的空隙併掉、句尾之後的那一段不算", tr["ipu"] == [(50, 150), (200, 240)] and tr["pauses"] == [(150, 200)] and tr["end"] == 240)
    r = E.apply_rule(act, tr, E.frames_for(300, hop, fs))
    chk("apply_rule()：300 ms 在 500 ms 的停頓裡開口，句尾之後 300 ms 再開口一次", r["cut"] == [0] and r["fires"] == [180] and r["end_fire"] == 270 and not r["extrapolated"])
    r = E.apply_rule(act, tr, E.frames_for(600, hop, fs))
    chk("apply_rule()：600 ms 不在停頓裡開口", r["cut"] == [] and r["end_fire"] == 300)
    r = E.apply_rule(act[:260], tr, E.frames_for(600, hop, fs))
    chk("apply_rule()：錄音太短時假設沉默繼續", r["extrapolated"] and r["end_fire"] == 300)
    # 3. 存活函數
    S = E.survival([200, 500, 500, 900], [100, 200, 201, 500, 900, 901])
    chk("survival()：長度 ≥ T 的比例", np.allclose(S, [1, 1, 0.75, 0.75, 0.25, 0]))
    chk("cut_at_least_once(0.1, 5) = 0.41（p29 的表）", abs(E.cut_at_least_once(0.1, 5) - 0.40951) < 1e-9)
    # 4. 整條流程：合成的句子＋替身偵測器
    items = fake_items(n=24, seed=5)
    st = analyse(items, StandIn(), out=lambda s: None)
    sm = st["summary"]
    chk("analyse()：24 句都進來", len(st["order"]) == 24 and not st["skipped"], f"{sm['pauses']['vad']} 個停頓（替身）、{sm['pauses']['hand']} 個（手標）")
    planned = sum(it["text"].count(BAR) for it in items)
    chk("手標的切分數到的停頓 = 合成時放的", sm["pauses"]["hand"] == planned, f"{planned}")
    for src in ("vad", "hand"):
        chk(f"規則跑出來的 P_cut = 把長度排一排數出來的 S，{len(TS)} 個門檻（{SRC_ZH[src]}）", sm["identity_max_abs"][src] == 0.0)
    rows = st["sweep"]["hand"]
    chk("P_cut 隨門檻不增", all(x["cut_pauses"] >= y["cut_pauses"] for x, y in zip(rows[:-1], rows[1:])))
    chk("手標的切分：句尾之後多等的時間 = 門檻本身（邊界取到 10 ms，所以差不到 5 ms）", all(abs(x["wait_ms_min"] - x["T_ms"]) <= 5.001 and abs(x["wait_ms_max"] - x["T_ms"]) <= 5.001 for x in rows))
    chk("VAD 的切分：等的格數 × 一格 ≥ 門檻、差不到一格", all(0 <= x["quantised_ms"] - x["T_ms"] < 32 for x in st["sweep"]["vad"]))
    truth = [round(1000 * (b[0] - a_[1])) for it in items for a_, b in zip(it["hand"][:-1], it["hand"][1:])]
    got = sorted(pause_list(st["sentences"], "hand"))
    chk("手標的停頓長度 = 合成時的長度（10 ms 以內）", len(got) == len(truth) and max(abs(x - y) for x, y in zip(got, sorted(truth))) <= 10.0)
    z = sm["zero_cut"]["hand"]
    chk("沒有停頓被開口的最短門檻 = 比最長的停頓長的第一個門檻", (z is None and max(truth) >= TS[-1]) or (z is not None and z["T_ms"] == min(T for T in TS if T > sm["longest_pause_ms"]["hand"])))
    k1 = sum(1 for it in items if it["text"].count(BAR) == 1)
    chk("依停頓數分組：句數加起來對", all(sum(g["sentences"] for g in x["by_n"].values()) == 24 for x in rows) and rows[0]["by_n"]["1"]["sentences"] == k1)
    chk("依語言：停頓數加起來對", all(sum(g["pauses"] for g in x["by_lang"].values()) == x["pauses"] for x in rows))
    # 5. 提案與標記工具的邏輯
    pr = propose(items[0]["x"])
    chk("propose()：段數與合成時相同、邊界差不到 60 ms", len(pr) == len(items[0]["hand"]) and max(abs(p[0] - h[0]) + abs(p[1] - h[1]) for p, h in zip(pr, items[0]["hand"])) < 0.12,
        f"{pr[0]} 對 {items[0]['hand'][0]}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = Labeler({"id": "f01", "text": items[0]["text"]}, items[0]["x"], pr, plt)
    n0 = len(L.b)
    L.toggle(0.2); ok1 = len(L.b) == n0 + 1
    L.toggle(0.2 + 0.001); ok2 = len(L.b) == n0
    chk("Labeler：點一下加一個、點附近拿掉", ok1 and ok2 and L.segments() == [list(p) for p in pr])
    plt.close(L.fig)
    chk("沒有改過的提案認得出來", L.b == L.start)
    # 6. 存檔、讀回、每個鍵走一遍
    tmp = RUNS / "_selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    for it in items:
        C.save_wav(tmp / f"{it['id']}.wav", it["x"], FS)
    out = Out()
    quiet, C.play = print, (lambda *a_, **k: None)
    d = Demo(out, st, tmp, tag="selftest")
    import builtins, io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        d.run_all(tmp)
        d.save(tmp, "rehearsal")
        back = json.loads((tmp / "rehearsal.json").read_text(encoding="utf-8"))["store"]
        d2 = Demo(Out(), back, tmp, tag="replay")
        for k in "11]][w2233xx4lth":
            d2.dispatch(k)
    chk("run_all()＋存檔＋讀回＋每個鍵", back["summary"] == json.loads(json.dumps(st["summary"], default=float)) and (tmp / "curve_3_hand.png").exists())
    print(f"\n  {'全部通過' if not bad else str(bad) + ' 項沒過'}")
    sys.exit(1 if bad else 0)


# ── main ─────────────────────────────────────────────────────────────────────
def build_replay(out: Out) -> Demo:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    out.banner(f"REPLAY：{log['time']} 的彩排（{len(log['store']['order'])} 句）", C.AMBER)
    return Demo(out, log["store"], AUDIO, tag=f"replay of {log['time'][:10]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "rehearse", "replay", "list", "record", "label", "check", "fake", "selftest", "export"])
    ap.add_argument("which", nargs="?", help="record／label 用：<id>｜all（不給＝接著做還沒做的）")
    ap.add_argument("--no-plot", action="store_true", help="不開視窗，鍵在終端機按")
    ap.add_argument("--no-audio", action="store_true", help="check：跳過音訊裝置")
    args = ap.parse_args()
    if args.cmd == "list": list_sentences(); return
    if args.cmd == "record": record(args.which); return
    if args.cmd == "label": label(args.which); return
    if args.cmd == "check": check(args.no_audio); return
    if args.cmd == "selftest": selftest(); return
    if args.cmd == "export": export(); return

    if args.cmd == "rehearse" or args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
    out = Out()
    out.banner("W12 Demo 1: one threshold, one curve")
    if args.cmd == "replay":
        d = build_replay(out)
    elif args.cmd == "fake":
        FAKE.mkdir(parents=True, exist_ok=True)
        out(f"  {C.AMBER}FAKE：合成的句子與替身偵測器。數字沒有意義，只用來演練按鍵。{C.RESET}")
        d = Demo(out, analyse(fake_items(folder=FAKE), StandIn(), out), FAKE, tag="FAKE")
    else:
        items = load_items()
        missing = [s["id"] for s in status() if not (s["recorded"] and s["labelled"])]
        if not items:
            sys.exit("還沒有「錄好而且標好」的句子：./present.sh list 看清單，./present.sh record、./present.sh label；只想演練按鍵：./present.sh fake")
        if missing:
            out(f"  {C.AMBER}這幾句還沒錄或還沒標，這次不算進去：{' '.join(missing)}{C.RESET}")
        t0 = time.perf_counter()
        det = Silero()
        store = analyse(items, det, out)
        store["labels_unedited"] = [k for k in unedited_labels() if k in store["order"]]
        if store["labels_unedited"]:
            out(f"  {C.RED}{len(store['labels_unedited'])} / {len(store['order'])} 句的「手標」是沒改過的能量提案：{' '.join(store['labels_unedited'])}。"
                f"鍵 3 與表的第四列在這種情況下不是「手標」；./present.sh label all。{C.RESET}")
        out(f"  {len(store['order'])} 句、VAD 與掃門檻 {time.perf_counter() - t0:.1f} 秒。{store['how']}")
        d = Demo(out, store, AUDIO, tag="rehearsal" if args.cmd == "rehearse" else "")
    if args.cmd == "rehearse":
        d.run_all(REHEARSAL)
        d.save(REHEARSAL, "rehearsal")
        export()
        print("\n下一步：./present.sh 自己按一遍 1 1 ] w 1 2 2 3 x x 4 l t；runs/rehearsal/*.png 看過；數字回填 p27 的表。")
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
