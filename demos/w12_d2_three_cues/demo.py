# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W12 demo 2：同一批錄音，三種線索（投影片 p45–p47）。

Demo 1 的每一句（它的 audio/ 與 data/labels.json）交給三個「讀者」，各自隨時間給一個機率：
  a  Smart Turn v3.2   只聽聲音；沉默開始之後被叫起來問一次：這一輪完整了沒
  b  VAP（MaAI）        只聽聲音；每一格都輸出：接下來 0–600 ms（now）與 600–2000 ms（future）是系統在說的機率
  c  一個小的 chat LLM  只讀字；每多一個字問一次：下一個 token 是句末標點或結束符號的機率
     c 跑兩次：讀手打的逐字稿（字這條線索的上限），與讀辨識器（Whisper small 反覆重解越來越長的前綴）即時吐的字

  show       課堂：讀回 runs/rehearsal/ 的數字（a、b 與辨識器現場算不完 21 句），配 Demo 1 的錄音，視窗裡單鍵操作；鍵 g 把目前這一句現場重算一次
  rehearse   課前：全部算一遍（含壓平音高的兩個版本），表、圖、數字存 runs/rehearsal/（進版控），並匯出到投影片的 json
  replay     現場出狀況時：同 show，但不載任何模型（鍵 g 不能用）
  align      每一段語音對上它的字：align（接著做還沒做的）｜align all｜align <id>｜align --auto → data/ipu_text.json
  fetch      下載模型（要網路）：Smart Turn、VAP 與它的 encoder（在 ../.venv-turn）、文字 LLM、Whisper small；commit 寫進 model.lock
  check      課前體檢：兩個環境的版本、四個模型載不載得起來與各自的速度、Demo 1 的錄音／手標／對字齊不齊 → runs/check.json
  fake       沒有錄音、沒有模型也能演練按鍵：合成的句子與替身讀者（畫面標明；數字沒有意義）
  selftest   不需要模型、麥克風、錄音：字的時間、對齊、決策規則與 Demo 1 的規則互對、整條流程走一遍
  export     runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w12/w12-metrics.json（鍵 demo2）

視窗裡的鍵（順序照投影片 p47 講稿的【操作】）：
  1  一句話：播，畫波形與三條軌跡（c 用手打的逐字稿），終端機印每一個沉默起點上三個讀者各給多少
  2  同一句：c 多一條——辨識器即時吐的字；終端機印每一個 partial（什麼時候有、寫了什麼、逐字稿裡沒有的字）
  3  回到 Demo 1 的平面：每一個讀者掃過它的門檻 θ 得到一條線，疊在 Demo 1 掃沉默門檻的那條曲線上
  4  壓平音高：這一句的 a、b 在原音／只重合成／壓平三個版本上（再按一次：依語言的長條圖）
  5  台語那四句：跳到第一句（再按一次：四個讀者依語言的長條圖）
  ]  [  下一句／上一句    w  W1 Demo 2 的那一句    p  再播    f  播壓平音高的版本
  g  現場重算目前這一句（要模型；印每一步花多久、與彩排差多少）
  t  表（p47 的五列）    h  選單    q  離開

數字的定義（都在 policy.py；Demo 1 的在它的 endpoint.py）：
  沉默起點            Demo 1 用 Silero VAD 切出來的每一段語音的結束（句中停頓的起點，與最後一段的結束）
  問的時刻            沉默起點之後 T_short（[policy] short_ms，取整到 VAD 的格）。停頓比它短的不問——還沒問，話就接下去了
  a 在問的時刻的值     Smart Turn 讀「到那一刻為止」的聲音（只看最後 8 秒）
  b 在問的時刻的值     VAP 那一刻已經輸出的最新一格的 p_now（系統那一側）
  c 在問的時刻的值     逐字稿：手標時間不晚於那一刻的字；辨識器：那一刻已經算完的最新一個 partial
  規則                問的時刻機率 ≥ θ 就開口，否則等到 T_long（[policy] long_ms）
  平面上的一點         縱軸：句中停頓被開口的比例（分母同 Demo 1）；橫軸：句尾（手標）之後平均多等多久
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import tomllib
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy as P  # noqa: E402

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
D1DIR = Path(os.environ.get("W12_D2_D1DIR") or (HERE / CFG["demo1"]["dir"])).resolve()
_spec = importlib.util.spec_from_file_location("w12_d1_demo", D1DIR / "demo.py")
d1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d1)          # Demo 1 的程式：句子清單、錄音、手標、Silero、規則（它自己把 demos/ 與自己的資料夾放進 sys.path）
C, E = d1.C, d1.E

FS = d1.FS
HOP = d1.HOP["vad"]
HOP_MS = 1000 * HOP / FS
BAR = d1.BAR
LANG_EN, LANG_ZH = d1.LANG_EN, d1.LANG_ZH
DATA = HERE / "data"
IPU_TEXT = DATA / "ipu_text.json"
RUNS = HERE / "runs"
REHEARSAL = RUNS / "rehearsal"
FAKE = RUNS / "_fake"
MODEL_LOCK = HERE / "model.lock"
MEDIA = (HERE / CFG["flatten"]["dir"]).resolve()
METRICS = (HERE.parent.parent / "slides" / "assets" / "w12" / "w12-metrics.json").resolve()
TURN_PY = Path(os.environ.get("W12_D2_TURN_PY") or (HERE / CFG["worker"]["python"]))

N_SHORT = P.frames_for(float(CFG["policy"]["short_ms"]), HOP, FS)
N_LONG = P.frames_for(float(CFG["policy"]["long_ms"]), HOP, FS)
READERS = ["smart", "vap", "text", "asr"]
THETA = {r: float(CFG["policy"]["theta"][r]) for r in READERS}
NAME = {"smart": "(a) Smart Turn — hears each pause", "vap": "(b) VAP — hears every frame",
        "text": "(c) LLM on the hand transcript", "asr": "(c) LLM on the recogniser's partials"}
SHORT = {"smart": "a Smart Turn", "vap": "b VAP", "text": "c LLM·transcript", "asr": "c LLM·partials"}
ZH = {"smart": "a Smart Turn", "vap": "b VAP p_now", "text": "c 逐字稿", "asr": "c 辨識器"}
COL = {"smart": "#1f7a4d", "vap": "#1f4e9c", "text": "#6c3483", "asr": "#d35400", "flat": "#c0392b", "resynth": "#999999", "d1": "#555555"}
VERSIONS = ["orig", "resynth", "flat"]
VER_EN = {"orig": "original", "resynth": "resynthesised, pitch kept", "flat": "pitch flattened"}
DIG = 2


def f(v, d: int = DIG) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def quiet() -> None:
    warnings.filterwarnings("ignore")
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:
        pass


def read_lock() -> dict:
    if not MODEL_LOCK.exists():
        return {}
    return dict(line.split() for line in MODEL_LOCK.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#"))


def write_lock(lock: dict) -> None:
    MODEL_LOCK.write_text("".join(f"{k} {v}\n" for k, v in sorted(lock.items())), encoding="utf-8")


def model_dir(repo: str, offline: bool = True, patterns=("*.json", "*.txt", "*.safetensors")) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=read_lock().get(repo), local_files_only=offline, allow_patterns=list(patterns))


# ── 每一段語音的字 ───────────────────────────────────────────────────────────
def seg_key(segs) -> str:
    return hashlib.sha1(json.dumps([[round(float(s), 3), round(float(e), 3)] for s, e in segs]).encode()).hexdigest()[:12]


def load_ipu_text() -> dict:
    return json.loads(IPU_TEXT.read_text(encoding="utf-8")) if IPU_TEXT.exists() else {}


def save_ipu_text(d: dict) -> None:
    DATA.mkdir(exist_ok=True)
    IPU_TEXT.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def align_state() -> list[dict]:
    """Demo 1 的每一句：錄了沒、標了沒、字對上了沒（手標改過之後舊的對字作廢）。"""
    lab, ipu = d1.load_labels(), load_ipu_text()
    out = []
    for s in d1.SENT:
        segs = lab.get(s["id"], {}).get("segments")
        e = ipu.get(s["id"])
        ok = bool(segs and e and e.get("segments_key") == seg_key(segs) and len(e["text"]) == len(segs) and all(P.to_units(t) for t in e["text"]))
        out.append({**s, "recorded": (d1.AUDIO / f"{s['id']}.wav").exists(), "segments": segs, "aligned": ok,
                    "stale": bool(segs and e and not ok), "chunks": [c.strip() for c in s["text"].split(BAR)]})
    return out


def load_items() -> list[dict]:
    ipu = load_ipu_text()
    items = []
    for s in align_state():
        if s["recorded"] and s["segments"] and s["aligned"]:
            segs = sorted([float(a), float(b)] for a, b in s["segments"])
            items.append({"id": s["id"], "lang": s["lang"], "text": s["text"], "x": C.load_wav(d1.AUDIO / f"{s['id']}.wav", FS),
                          "hand": segs, "ipu_text": ipu[s["id"]]["text"], "wav": str(d1.AUDIO / f"{s['id']}.wav")})
    return items


def align(which: str | None, auto: bool) -> None:
    st = align_state()
    ipu = load_ipu_text()
    todo = [s for s in st if s["recorded"] and s["segments"] and (which == "all" or s["id"] == which or (which in (None, "next") and not s["aligned"]))]
    if not todo:
        print("  沒有要對的（都對好了，或 Demo 1 還沒有錄音與手標；重對某一句：./present.sh align <id>）")
        return
    C.banner(f"每一段語音對上它的字：{len(todo)} 句 → data/ipu_text.json", C.AMBER)
    print("  一段語音 = Demo 1 手標的一段。寫的是那一段裡實際說出口的字——「嗯」「那個」也要寫；標點可寫可不寫（程式會拿掉）。")
    print("  每一段：Enter 接受方括號裡的提案、打字換掉、p 再聽一次、q 先停。段數與清單上的 ｜ 對不上的句子沒有提案，要自己打。")
    tmp = Path(tempfile.mkdtemp(prefix="w12d2_"))
    for s in todo:
        segs = s["segments"]
        prop = s["chunks"] if len(s["chunks"]) == len(segs) else [None] * len(segs)
        if auto and prop[0] is None:
            print(f"  {C.AMBER}{s['id']}：手標 {len(segs)} 段、清單上 {len(s['chunks'])} 段，--auto 不處理，請 ./present.sh align {s['id']}{C.RESET}")
            continue
        texts = []
        if auto:
            texts = list(prop)
        else:
            x = C.load_wav(d1.AUDIO / f"{s['id']}.wav", FS)
            print(f"\n{C.BOLD}{s['id']}（{LANG_ZH[s['lang']]}）{C.RESET} {d1.plain(s['text'])}   手標 {len(segs)} 段")
            for k, (a, b) in enumerate(segs):
                clip = tmp / f"{s['id']}_{k}.wav"
                C.save_wav(clip, x[max(0, int((a - 0.05) * FS)):int((b + 0.05) * FS)], FS)
                C.play(clip)
                while True:
                    try:
                        ans = input(f"    第 {k + 1} 段 {a:.2f}–{b:.2f} s（{1000 * (b - a):.0f} ms）" + (f" [{prop[k]}]" if prop[k] else "") + "：").strip()
                    except EOFError:
                        ans = "q"
                    if ans == "p":
                        C.play(clip)
                        continue
                    if ans == "q":
                        print("  停在這裡。./present.sh align 會接著做。")
                        return
                    if not ans and prop[k]:
                        ans = prop[k]
                    if P.to_units(ans):
                        texts.append(ans)
                        break
                    print("      （這一段要有字）")
        ipu[s["id"]] = {"text": texts, "segments_key": seg_key(segs), "time": C.now()}
        save_ipu_text(ipu)
        print(f"  {s['id']}：" + " ‖ ".join(texts))
    print("\n下一步：./present.sh check → ./present.sh rehearse")


# ── 讀者 ─────────────────────────────────────────────────────────────────────
class Worker:
    """../.venv-turn 裡的子程序（turn_worker.py）：Smart Turn、VAP、壓平音高。"""
    standin = False

    def __init__(self):
        if not TURN_PY.exists():
            sys.exit(f"沒有 {TURN_PY}：先跑 ./setup.sh")
        self.job = {"smart_turn": CFG["smart_turn"], "vap": {**{k: v for k, v in CFG["vap"].items() if k != "lang"}, "langs": sorted(set(CFG["vap"]["lang"].values()))},
                    "flatten": {k: v for k, v in CFG["flatten"].items() if k != "dir"}}
        self.versions: dict = {}

    def call(self, cmd: str, extra: dict | None = None, timeout: float | None = None) -> dict:
        with tempfile.TemporaryDirectory(prefix="w12d2_") as td:
            jp, op = Path(td) / "job.json", Path(td) / "out.json"
            jp.write_text(json.dumps({**self.job, **(extra or {})}, ensure_ascii=False), encoding="utf-8")
            r = subprocess.run([str(TURN_PY), str(HERE / "turn_worker.py"), cmd, "--job", str(jp), "--out", str(op)], capture_output=True, text=True, timeout=timeout)
            if r.returncode != 0 or not op.exists():
                raise RuntimeError(f"turn_worker.py {cmd} 失敗：\n{r.stderr[-1500:]}")
            res = json.loads(op.read_text(encoding="utf-8"))
        self.versions = res.get("versions", self.versions)
        return res

    def run(self, items: list[dict], do=("smart", "vap")) -> dict:
        return self.call("run", {"items": items, "do": list(do)})

    def flatten(self, items: list[dict]) -> dict:
        return self.call("flatten", {"items": items})["items"]

    def how(self) -> dict:
        v, st, vp = self.versions, CFG["smart_turn"], CFG["vap"]
        return {"smart": f"Smart Turn {st['file']} (onnxruntime {v.get('onnxruntime')}), last {st['seconds']} s of audio",
                "vap": f"MaAI {v.get('maai')} VAP (Mimi encoder, 12.5 Hz, CPU), system channel = zeros"}


class TextLM:
    """一個小的 chat LLM 讀使用者這一輪到目前為止的字（放在 chat template 的 user 那一格、不加結尾），看下一個 token。
    p_end = 下一個 token 是句末標點或 <|im_end|> 的機率總和；p_eot = 只算 <|im_end|> 的。"""
    standin = False

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        quiet()
        self.torch = torch
        t = CFG["text"]
        path = model_dir(t["repo"])
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        self.eot = int(self.tok.convert_tokens_to_ids(t["end_token"]))
        final = set(t["final_punct"])
        ids = [i for i, s in enumerate(self.tok.batch_decode([[i] for i in range(len(self.tok))])) if s.strip() and all(c in final for c in s.strip())]
        self.term = torch.tensor(sorted(set(ids) | {self.eot}))
        self.cache: dict = {}
        self.how = f"{t['repo']} (transformers, CPU, float32): P(next token is {t['end_token']} or sentence-final punctuation; {len(self.term)} tokens)"

    def __call__(self, text: str) -> dict | None:
        if not text:
            return None
        if text not in self.cache:
            s = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=False)
            s = s[:s.rindex(CFG["text"]["end_token"])]
            ids = self.tok(s, return_tensors="pt")
            with self.torch.no_grad():
                pr = self.torch.softmax(self.model(**ids).logits[0, -1].double(), -1)
            self.cache[text] = {"p_end": round(float(pr[self.term].sum()), 5), "p_eot": float(pr[self.eot]), "top": self.tok.decode([int(pr.argmax())])}
        return self.cache[text]


class Asr:
    """Whisper small（W7 Demo 1 的同一份權重）反覆重解越來越長的前綴——不是真的串流辨識器，是把整句辨識器當串流用的那種做法。"""
    standin = False

    def __init__(self):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        quiet()
        self.torch = torch
        a = CFG["asr"]
        path = model_dir(a["repo"])
        self.proc = WhisperProcessor.from_pretrained(path)
        self.model = WhisperForConditionalGeneration.from_pretrained(path).eval()
        self.how = f"{a['repo']} (transformers, CPU, greedy) re-decoding a growing prefix every {a['step_ms']} ms"

    def decode(self, x: np.ndarray, lang: str) -> tuple[str, float]:
        a = CFG["asr"]
        inp = self.proc(x.astype(np.float32), sampling_rate=FS, return_tensors="pt", return_attention_mask=True)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(inp.input_features, attention_mask=inp.attention_mask, language=a["lang"][lang], task="transcribe",
                                      return_timestamps=False, max_new_tokens=int(a["max_new_tokens"]), do_sample=False, num_beams=1)
        return self.proc.tokenizer.decode(out[0], skip_special_tokens=True).strip(), time.perf_counter() - t0

    def partials(self, it: dict, times: list[float]) -> list[dict]:
        out = []
        for t in times:
            txt, dt = self.decode(it["x"][:int(round(t * FS))], it["lang"])
            out.append({"t_audio": round(t, 3), "compute_s": round(dt, 3), "text": txt})
        return out


# 替身（fake／selftest）：沒有模型。數字是照手標編出來的，沒有意義。
def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha1(repr(key).encode()).hexdigest()[:8], 16))


class StandInWorker:
    standin = True
    versions = {"maai": "STAND-IN", "onnxruntime": "STAND-IN"}

    def __init__(self, items: list[dict]):
        self.by_wav = {it["wav"]: it for it in items}

    def _src(self, wav: str) -> tuple[dict, str]:
        for ver in ("flat", "resynth"):
            for it in self.by_wav.values():
                if it.get(ver) == wav:
                    return it, ver
        return self.by_wav[wav], "orig"

    def _p(self, it: dict, ver: str, who: str, t: float) -> float:
        end, r = it["hand"][-1][1], _rng(it["id"], who)
        base = 0.08 + 0.25 * r.random() if t < end + 0.05 else 0.9 - 0.3 * np.exp(-(t - end) / (0.15 if who == "smart" else 0.6))
        in_pause = [k for k, (a, b) in enumerate(zip(it["hand"][:-1], it["hand"][1:])) if a[1] <= t < b[0]]
        if in_pause and _rng(it["id"], who, in_pause[0]).random() < 0.3:
            base = 0.75
        return float(np.clip(base + (0.12 if ver == "flat" and t < end else 0.0), 0, 1))

    def run(self, items: list[dict], do=("smart", "vap")) -> dict:
        res: dict = {"items": {}, "versions": self.versions, "load_s": {}, "vap_frame_rate": 12.5}
        for j in items:
            it, ver = self._src(j["wav"])
            n = int(len(it["x"]) / FS * 12.5)
            tv = [round(0.16 + 0.08 * k, 3) for k in range(max(0, n - 1))]
            res["items"][j["key"]] = {
                "smart": {"t": j["smart_times"], "p": [round(self._p(it, ver, "smart", t), 4) for t in j["smart_times"]], "ms_per_call": 0.0},
                "vap": {"model": j["vap_lang"], "t": tv, "now": [round(self._p(it, ver, "vap", t), 4) for t in tv],
                        "future": [round(min(1.0, self._p(it, ver, "vap", t) + 0.05), 4) for t in tv], "vad_user": [0.0] * len(tv), "compute_s": 0.0}}
        return res

    def flatten(self, items: list[dict]) -> dict:
        out = {}
        for j in items:
            it = self.by_wav[j["wav"]]
            it["flat"], it["resynth"] = j["flat"], j["resynth"]
            for name in ("flat", "resynth"):
                C.save_wav(Path(j[name]), it["x"], FS)
            out[j["key"]] = {"points": 1, "f0_median": 120.0, "f0_sd_semitones": 2.0, "flat_f0_sd_semitones": 0.0}
        return out

    def how(self) -> dict:
        return {"smart": "STAND-IN for Smart Turn (made-up numbers)", "vap": "STAND-IN for VAP (made-up numbers)"}


class StandInLM:
    standin = True
    how = "STAND-IN for the language model (made-up numbers)"

    def __init__(self, items: list[dict]):
        self.full = {P.join_units(P.to_units(" ".join(it["ipu_text"]))) for it in items}

    def __call__(self, text: str) -> dict | None:
        if not text:
            return None
        p = 0.7 if text in self.full else 0.02 + 0.1 * _rng("lm", text).random()
        return {"p_end": round(p, 5), "p_eot": 1e-9, "top": "?"}


class StandInAsr:
    standin = True
    how = "STAND-IN for the recogniser (the hand transcript, 0.6 s late)"

    def partials(self, it: dict, times: list[float]) -> list[dict]:
        us = P.unit_times(it["ipu_text"], it["hand"])
        return [{"t_audio": round(t, 3), "compute_s": 0.3, "text": P.join_units(P.prefix_at(us, t - 0.6))} for t in times]


# ── 計算 ─────────────────────────────────────────────────────────────────────
def events_of(v: dict, dur: float) -> list[dict]:
    """Demo 1 的 VAD 切分 → 每一個沉默起點：句中停頓各一個，最後一段的結束一個。"""
    ev = []
    for (a, b), ms in zip(v["pauses_s"], v["pauses_ms"]):
        L = int(round(ms / HOP_MS))
        ev.append({"kind": "pause", "t_sil": a, "frames": L, "len_ms": ms, "asked": L >= N_SHORT, "t_query": round(a + N_SHORT * HOP_MS / 1000, 3)})
    ev.append({"kind": "end", "t_sil": v["end_s"], "frames": None, "len_ms": None, "asked": True, "t_query": round(v["end_s"] + N_SHORT * HOP_MS / 1000, 3)})
    for e in ev:
        e["t_query"] = min(e["t_query"], round(dur, 3))
    return ev


def compute(items: list[dict], det, worker, lm, asr, out=print, do_flat: bool = True, media: Path | None = None) -> dict:
    """items：[{id, lang, text, x, hand, ipu_text, wav}]。回傳的 store 可以直接存成 json；show 與 replay 都只讀它。"""
    t_all = time.perf_counter()
    media = MEDIA if media is None else media
    base = d1.analyse(items, det, out)
    items = [it for it in items if it["id"] in base["sentences"]]
    timing: dict = {}
    sents: dict = {}
    jobs = []
    for it in items:
        v = base["sentences"][it["id"]]["src"]["vad"]
        dur = len(it["x"]) / FS
        ev = events_of(v, dur)
        units = P.unit_times(it["ipu_text"], it["hand"])
        step = float(CFG["smart_turn"]["dense_ms"]) / 1000
        dense = [round(t, 3) for t in np.arange(it["hand"][0][0] + float(CFG["smart_turn"]["dense_from_s"]), dur + 1e-9, step)]
        sents[it["id"]] = {"lang": it["lang"], "text": it["text"], "dur_s": dur, "hand": it["hand"], "ipu_text": it["ipu_text"], "units": units,
                           "vad": {"ipu_s": v["ipu_s"], "pauses_s": v["pauses_s"], "pauses_ms": v["pauses_ms"], "end_s": v["end_s"]},
                           "end_offset_ms": round(1000 * (v["end_s"] - it["hand"][-1][1]), 1), "events": ev, "n_dense": len(dense)}
        jobs.append({"key": it["id"], "wav": it["wav"], "vap_lang": CFG["vap"]["lang"][it["lang"]], "smart_times": dense + [e["t_query"] for e in ev],
                     "flat": str(media / "flat" / f"{it['id']}.wav"), "resynth": str(media / "resynth" / f"{it['id']}.wav")})

    # a、b：只聽聲音的兩個（子程序）
    vers = {"orig": {j["key"]: j for j in jobs}}
    if do_flat:
        t0 = time.perf_counter()
        fl = worker.flatten(jobs)
        timing["flatten_s"] = time.perf_counter() - t0
        for j in jobs:
            sents[j["key"]]["f0"] = fl.get(j["key"], {})
        ok = [j for j in jobs if fl.get(j["key"], {}).get("points")]
        for ver in ("resynth", "flat"):
            vers[ver] = {j["key"]: {**j, "wav": j[ver]} for j in ok}
    for ver, js in vers.items():
        t0 = time.perf_counter()
        res = worker.run(list(js.values()))
        timing[f"audio_readers_{ver}_s"] = time.perf_counter() - t0
        if ver == "orig":
            timing["load_s"] = res.get("load_s", {})
        for sid, r in res["items"].items():
            s = sents[sid]
            n, ev = s["n_dense"], s["events"]
            sm = {"t": r["smart"]["t"][:n], "p": r["smart"]["p"][:n], "q": r["smart"]["p"][n:], "ms_per_call": r["smart"]["ms_per_call"]}
            vp = {**r["vap"], "q": [P.at_or_before(r["vap"]["t"], r["vap"]["now"], e["t_query"]) for e in ev],
                  "q_future": [P.at_or_before(r["vap"]["t"], r["vap"]["future"], e["t_query"]) for e in ev]}
            if ver == "orig":
                s["smart"], s["vap"] = sm, vp
            else:
                s.setdefault(ver, {})["smart"], s[ver]["vap"] = sm, vp

    # c：讀字的
    t0 = time.perf_counter()
    for it in items:
        s = sents[it["id"]]
        us, ref = s["units"], [u["u"] for u in s["units"]]
        tr = [lm(P.join_units(ref[:k + 1])) for k in range(len(ref))]
        qs = [lm(P.join_units(P.prefix_at(us, e["t_query"]))) for e in s["events"]]
        s["text"] = {"t": [u["t"] for u in us], "p": [r["p_end"] for r in tr], "p_eot": [r["p_eot"] for r in tr],
                     "q": [r["p_end"] if r else None for r in qs], "q_prefix": [P.join_units(P.prefix_at(us, e["t_query"])) for e in s["events"]]}
    timing["text_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    a = CFG["asr"]
    for it in items:
        s = sents[it["id"]]
        ref = [u["u"] for u in s["units"]]
        first, last = it["hand"][0][0], min(s["dur_s"], it["hand"][-1][1] + float(a["tail_s"]))
        times = [round(t, 3) for t in np.arange(first + a["step_ms"] / 1000, last + 1e-9, a["step_ms"] / 1000)]
        ps = asr.partials(it, times)
        for p in ps:
            hyp = P.to_units(p["text"])
            al = P.align(hyp, P.prefix_at(s["units"], p["t_audio"] + float(a["said_tol_s"])))
            r = lm(P.join_units(hyp))
            p.update(avail=round(p["t_audio"] + (p["compute_s"] if a["count_compute"] else 0.0), 3), units=len(hyp), ins=al["ins"],
                     sub=[list(x) for x in al["sub"]], ref_used=al["ref_used"], p=r["p_end"] if r else None)
        avail = [p["avail"] for p in ps]
        qi = [P.at_or_before(avail, list(range(len(ps))), e["t_query"]) for e in s["events"]]
        final = P.to_units(ps[-1]["text"]) if ps else []
        k = len(ps) - 1
        while k > 0 and P.to_units(ps[k - 1]["text"]) == final:
            k -= 1
        s["asr"] = {"partials": ps, "q": [ps[i]["p"] if i is not None else None for i in qi], "q_text": [ps[i]["text"] if i is not None else None for i in qi],
                    "final": ps[-1]["text"] if ps else "", "final_dist": P.align(final, ref)["dist"] + len(ref) - P.align(final, ref)["ref_used"],
                    "stable_avail": ps[k]["avail"] if ps else None, "lag_ms": round(1000 * (ps[k]["avail"] - it["hand"][-1][1]), 1) if ps else None,
                    "n_with_ins": sum(1 for p in ps if p["ins"]), "max_ins": max((len(p["ins"]) for p in ps), default=0),
                    "compute_s_mean": float(np.mean([p["compute_s"] for p in ps])) if ps else None}
    timing["asr_s"] = time.perf_counter() - t0
    timing["total_s"] = time.perf_counter() - t_all

    how = {**worker.how(), "text": lm.how, "asr": asr.how, "vad": base["how"]}
    store = {"how": how, "standin": bool(worker.standin or lm.standin or asr.standin or base["how"].startswith("STAND-IN")), "fs": FS, "hop_ms": HOP_MS,
             "policy": {"short_ms": N_SHORT * HOP_MS, "long_ms": N_LONG * HOP_MS, "n_short": N_SHORT, "n_long": N_LONG, "theta": THETA},
             "order": [it["id"] for it in items], "sentences": sents, "timing": timing, "flat": bool(do_flat),
             "d1": {"how": base["how"], "sweep": [{k: r[k] for k in ("T_ms", "n_frames", "P_cut", "wait_ms_mean", "pauses", "cut_pauses")} for r in base["sweep"]["vad"]]}}
    store["plane"] = plane(store)
    store["summary"] = summarise(store)
    return store


def rows_for(sents: dict, reader: str, ver: str = "orig", lang: str | None = None) -> list[dict]:
    rows = []
    for s in sents.values():
        if lang not in (None, s["lang"]):
            continue
        src = s if ver == "orig" else s.get(ver)
        if src is None or reader not in src:
            continue
        ev = s["events"]
        q = [src[reader]["q"][k] if e["asked"] else None for k, e in enumerate(ev)]
        rows.append({"pause_frames": [e["frames"] for e in ev[:-1]], "q": q, "end_offset_ms": s["end_offset_ms"]})
    return rows


def plane(store: dict) -> dict:
    """每一個讀者掃 θ → Demo 1 平面上的一條線；另外三個參考點。"""
    sents, out = store["sentences"], {"readers": {}}
    for r in READERS:
        rows = rows_for(sents, r)
        out["readers"][r] = {"sweep": [P.operating_point(rows, th, N_SHORT, N_LONG, HOP_MS) for th in P.theta_grid(rows)],
                             "nominal": P.operating_point(rows, THETA[r], N_SHORT, N_LONG, HOP_MS)}
    rows = rows_for(sents, "smart")
    oracle = [{**x, "q": [0.0] * len(x["pause_frames"]) + [1.0]} for x in rows]
    out["always_short"] = P.operating_point(rows, 0.0, N_SHORT, N_LONG, HOP_MS)
    out["always_long"] = P.operating_point(rows, 2.0, N_SHORT, N_LONG, HOP_MS)
    out["oracle"] = P.operating_point(oracle, 0.5, N_SHORT, N_LONG, HOP_MS)
    return out


def stats(sents: dict, reader: str, ver: str = "orig", lang: str | None = None) -> dict:
    """問得到的沉默起點上，這個讀者給的機率：句中停頓一堆、句尾一堆。"""
    pause, end = [], []
    for s in sents.values():
        if lang not in (None, s["lang"]):
            continue
        src = s if ver == "orig" else s.get(ver)
        if src is None or reader not in src:
            continue
        for k, e in enumerate(s["events"]):
            if e["asked"]:
                (end if e["kind"] == "end" else pause).append(src[reader]["q"][k])
    th = THETA[reader]
    val = lambda xs: [x for x in xs if x is not None]
    return {"pause_n": len(pause), "pause_none": sum(x is None for x in pause), "pause_mean": float(np.mean(val(pause))) if val(pause) else None,
            "pause_yes": sum(1 for x in val(pause) if x >= th),
            "end_n": len(end), "end_none": sum(x is None for x in end), "end_mean": float(np.mean(val(end))) if val(end) else None,
            "end_yes": sum(1 for x in val(end) if x >= th)}


def summarise(store: dict) -> dict:
    sents = store["sentences"]
    sm: dict = {"sentences": len(sents), "by_lang_sentences": {lg: sum(1 for s in sents.values() if s["lang"] == lg) for lg in LANG_EN},
                "pauses": sum(len(s["events"]) - 1 for s in sents.values()), "pauses_asked": sum(1 for s in sents.values() for e in s["events"][:-1] if e["asked"])}
    one = next((k for k in (CFG["display"]["sentence"], *store["order"]) if k in sents), None)
    if one:
        s = sents[one]
        sm["one"] = {"id": one, "text": s["text"], "ipu_text": s["ipu_text"],
                     "events": [{"kind": e["kind"], "t_sil": e["t_sil"], "len_ms": e["len_ms"], "asked": e["asked"],
                                 **{r: s[r]["q"][k] for r in READERS}, "vap_future": s["vap"]["q_future"][k],
                                 "text_prefix": s["text"]["q_prefix"][k], "asr_text": s["asr"]["q_text"][k]} for k, e in enumerate(s["events"])]}
    sm["by_lang"] = {lg: {r: stats(sents, r, "orig", lg) for r in READERS} for lg in LANG_EN}
    sm["all"] = {r: stats(sents, r) for r in READERS}
    if store.get("flat"):
        sm["flat"] = {lg: {r: {ver: stats(sents, r, ver, lg) for ver in VERSIONS} for r in ("smart", "vap")} for lg in LANG_EN}
        sd = [s["f0"] for s in sents.values() if s.get("f0", {}).get("points")]
        sm["f0"] = {"sentences": len(sd), "sd_semitones_before": float(np.mean([x["f0_sd_semitones"] for x in sd])) if sd else None,
                    "sd_semitones_after": float(np.mean([x["flat_f0_sd_semitones"] for x in sd if x.get("flat_f0_sd_semitones") is not None])) if sd else None}
    lags = [s["asr"]["lag_ms"] for s in sents.values() if s["asr"]["lag_ms"] is not None]
    ex = []
    for sid, s in sents.items():
        for p in s["asr"]["partials"]:
            if p["ins"]:
                ex.append({"id": sid, "t_audio": p["t_audio"], "text": p["text"], "ins": p["ins"]})
    sm["asr"] = {"lag_ms_median": float(np.median(lags)) if lags else None, "lag_ms_min": min(lags) if lags else None, "lag_ms_max": max(lags) if lags else None,
                 "compute_s_mean": float(np.mean([s["asr"]["compute_s_mean"] for s in sents.values() if s["asr"]["compute_s_mean"] is not None])) if sents else None,
                 "partials": sum(len(s["asr"]["partials"]) for s in sents.values()), "partials_with_ins": sum(s["asr"]["n_with_ins"] for s in sents.values()),
                 "sentences_with_ins": sum(1 for s in sents.values() if s["asr"]["n_with_ins"]), "final_exact": sum(1 for s in sents.values() if s["asr"]["final_dist"] == 0),
                 "examples": ex[:int(CFG["display"]["ins_examples"])]}
    sm["plane"] = {r: {k: store["plane"]["readers"][r]["nominal"][k] for k in ("theta", "P_cut", "wait_ms_mean", "cut_pauses", "pauses", "asked", "yes_at_pause", "yes_at_end", "sentences")} for r in READERS}
    for k in ("always_short", "always_long", "oracle"):
        sm["plane"][k] = {j: store["plane"][k][j] for j in ("P_cut", "wait_ms_mean", "cut_pauses", "pauses")}
    sm["p_eot_max"] = max((v for s in sents.values() for v in s["text"]["p_eot"]), default=None)
    return sm


# ── Demo ─────────────────────────────────────────────────────────────────────
class Demo:
    def __init__(self, out, store: dict, wavdir: Path, tag: str = "", media: Path | None = None, live=None):
        self.out, self.store, self.wavdir, self.tag, self.media, self.live = out, store, wavdir, tag, MEDIA if media is None else media, live
        self.order = store["order"]
        one = CFG["display"]["sentence"]
        self.i = self.order.index(one) if one in self.order else 0
        self.mode, self.asr_on, self.flat_on, self.stage = "idle", False, False, 0
        self.fig = self.plt = self.font = None
        self._x: dict = {}

    @property
    def sid(self) -> str:
        return self.order[self.i]

    @property
    def s(self) -> dict:
        return self.store["sentences"][self.sid]

    def wave(self, sid: str):
        if sid not in self._x:
            p = self.wavdir / f"{sid}.wav"
            self._x[sid] = C.load_wav(p, FS) if p.exists() else None
        return self._x[sid]

    def play(self, flat: bool = False) -> None:
        p = (self.media / "flat" if flat else self.wavdir) / f"{self.sid}.wav"
        if p.exists():
            C.play(p)
        else:
            self.out(f"  （沒有 {p.name}{'：壓平的版本在 rehearse 時產生' if flat else ''}）")

    # 面板
    def head(self, key: str) -> None:
        s = self.s
        self.out.banner(f"{key}  {self.sid} ({LANG_EN[s['lang']]})  " + " ‖ ".join(s["ipu_text"]))

    def event_lines(self, readers: list[str]) -> None:
        o, s = self.out, self.s
        o(f"  每一個沉默起點（VAD 的切分），沉默滿 {self.store['policy']['short_ms']:.0f} ms 時各讀者給的機率（{C.RED}紅{C.RESET} = 過了它的門檻 θ）")
        o("  " + f"{'':>6} {'起點 (s)':>8} {'長度 (ms)':>9}  " + "  ".join(f"{ZH[r]:>14}" for r in readers) + ("  VAP p_future" if "vap" in readers else ""))
        for k, e in enumerate(s["events"]):
            cells = []
            for r in readers:
                v = s[r]["q"][k] if e["asked"] else None
                c = f"{f(v, 3):>14}"
                cells.append(f"{C.RED}{c}{C.RESET}" if v is not None and v >= THETA[r] else c)
            o("  " + f"{'句尾' if e['kind'] == 'end' else '停頓':>4} {e['t_sil']:>10.2f} {(f(e['len_ms'], 0) if e['len_ms'] is not None else ''):>10}  " + "  ".join(cells)
              + (f"  {f(s['vap']['q_future'][k], 3):>12}" if "vap" in readers and e["asked"] else "") + ("" if e["asked"] else "   （比 T_short 短，沒問）"))
        o("  門檻 θ：" + "、".join(f"{ZH[r]} {THETA[r]:g}" for r in readers) + "。句尾那一列要高、停頓那幾列要低才對。")

    def panel_one(self, play: bool = True) -> None:
        self.mode, self.asr_on, self.flat_on = "one", False, False
        self.head("1")
        s = self.s
        o = self.out
        o(f"  長度 {s['dur_s']:.2f} s；手標句尾 {s['hand'][-1][1]:.2f} s；VAD 的句中停頓 {' '.join(f'{d:.0f}' for d in s['vad']['pauses_ms']) or '（無）'} ms")
        self.event_lines(["smart", "vap", "text"])
        o(f"  c 在每個起點讀到的字：" + " ｜ ".join(f"「{p}」" for p in s["text"]["q_prefix"]))
        self.redraw()
        if play:
            self.play()

    def panel_asr(self) -> None:
        if self.mode != "one":
            self.panel_one(play=False)
        self.asr_on = True
        o, s = self.out, self.s
        a = s["asr"]
        self.head("2")
        o(f"  辨識器的 partial：聲音到哪裡、什麼時候算完、寫了什麼（{C.RED}紅{C.RESET} = 逐字稿裡沒有的字；{C.AMBER}黃{C.RESET} = 對不上的字）、LLM 讀它給的機率")
        prev = None
        for p in a["partials"]:
            if p["text"] == prev:
                continue
            prev = p["text"]
            flag = (f"  {C.RED}多：{' '.join(p['ins'])}{C.RESET}" if p["ins"] else "") + (f"  {C.AMBER}換：{' '.join(x[0] + '→' + x[1] for x in p['sub'])}{C.RESET}" if p["sub"] else "")
            o(f"    {p['t_audio']:>6.2f} s → {p['avail']:>6.2f} s   {f(p['p'], 3):>6}   {p['text'] or '（空）'}{flag}")
        o(f"  最後的字在 {f(a['stable_avail'])} s 定下來，比手標的句尾晚 {f(a['lag_ms'], 0)} ms（每次重解平均 {f(a['compute_s_mean'])} s，每 {CFG['asr']['step_ms']} ms 重解一次）；"
          f"{len(a['partials'])} 個 partial 裡 {a['n_with_ins']} 個有逐字稿裡沒有的字")
        self.event_lines(["text", "asr"])
        o(f"  辨識器那一列在每個起點讀到的字：" + " ｜ ".join(f"「{p if p is not None else '（還沒有）'}」" for p in a["q_text"]))
        self.redraw()

    def move(self, d: int | None = None, sid: str | None = None) -> None:
        if sid is not None:
            if sid not in self.order:
                self.out(f"  （這一份裡沒有 {sid}）")
                return
            self.i = self.order.index(sid)
        else:
            self.i = (self.i + d) % len(self.order)
        self.stage = 0
        self.panel_one(play=False)

    def panel_plane(self) -> None:
        o, pl, pol = self.out, self.store["plane"], self.store["policy"]
        self.mode = "plane"
        o.banner("3  back on Demo 1's plane: ask each reader once the silence has lasted T_short")
        o(f"  規則：沉默滿 {pol['short_ms']:.0f} ms 時問一次，機率 ≥ θ 就開口，否則等到 {pol['long_ms']:.0f} ms。{self.store['summary']['sentences']} 句、"
          f"{self.store['summary']['pauses']} 個句中停頓（其中 {self.store['summary']['pauses_asked']} 個不短於 T_short、問得到）")
        o(f"  {'':>18} {'θ':>6}  {'被開口的停頓':>12}  {'P_cut':>6}  {'句尾後多等 (ms)':>14}  {'停頓上說「完整」':>14}  {'句尾說「完整」':>12}")

        def line(name: str, pt: dict, th: str = "") -> None:
            o(f"  {name:>18} {th:>6}  {pt['cut_pauses']:>5} / {pt['pauses']:<5}  {f(pt['P_cut']):>6}  {f(pt['wait_ms_mean'], 0):>14}  "
              + (f"{pt['yes_at_pause']:>6} / {pt['asked']:<6}  {pt['yes_at_end']:>5} / {pt['sentences']:<5}" if "asked" in pt and th else ""))
        line(f"一律等 {pol['short_ms']:.0f} ms", pl["always_short"])
        line(f"一律等 {pol['long_ms']:.0f} ms", pl["always_long"])
        for r in READERS:
            line(ZH[r], pl["readers"][r]["nominal"], f"{THETA[r]:g}")
        line("全知（句尾才說完整）", pl["oracle"])
        o("  每個讀者的 θ 是事先寫在 demo_config.toml 的一個值；圖上的線是它掃過所有 θ 的結果。Demo 1 的曲線是只掃沉默門檻的那一條。")
        self.redraw()

    def lang_table(self, readers: list[str], vers: list[str]) -> None:
        o, sm = self.out, self.store["summary"]
        o(f"  問得到的沉默起點上的平均機率：句中停頓 → 句尾（括號：過門檻的個數 / 個數）")
        for lg in LANG_EN:
            if not sm["by_lang_sentences"][lg]:
                continue
            o(f"  {C.BOLD}{LANG_EN[lg]}{C.RESET}（{sm['by_lang_sentences'][lg]} 句）")
            for r in readers:
                for ver in vers:
                    e = sm["flat"][lg][r][ver] if (len(vers) > 1 or ver != "orig") else sm["by_lang"][lg][r]
                    o(f"    {ZH[r]:>14} {VER_EN[ver] if len(vers) > 1 else '':<26} 停頓 {f(e['pause_mean'], 3):>6}（{e['pause_yes']} / {e['pause_n']}）   句尾 {f(e['end_mean'], 3):>6}（{e['end_yes']} / {e['end_n']}）")

    def panel_flat(self) -> None:
        o = self.out
        if not self.store.get("flat"):
            o("  （這一份沒有壓平音高的版本）")
            return
        if self.mode == "one" and self.flat_on:
            self.mode = "flatbars"
            o.banner("4  pitch flattened, by language: mean probability at pauses and at the end")
            f0 = self.store["summary"].get("f0", {})
            o(f"  音高的起伏（有聲段 F0 的標準差）：原音 {f(f0.get('sd_semitones_before'))} 個半音 → 壓平之後 {f(f0.get('sd_semitones_after'))} 個半音（{f0.get('sentences')} 句的平均）")
            self.lang_table(["smart", "vap"], VERSIONS)
            o("  對照組是「只重合成、音高不動」那一列：它與原音的差是重合成本身造成的，壓平那一列要跟它比。")
            self.redraw()
            return
        if self.mode != "one":
            self.panel_one(play=False)
        self.flat_on = True
        s = self.s
        self.head("4")
        if "flat" not in s:
            o("  （這一句沒有抽到音高，沒有壓平的版本）")
        else:
            o(f"  這一句：F0 中位數 {f(s['f0'].get('f0_median'), 0)} Hz、起伏 {f(s['f0'].get('f0_sd_semitones'))} 個半音 → 壓平後 {f(s['f0'].get('flat_f0_sd_semitones'))}")
            o("  " + f"{'':>6} {'起點 (s)':>8}  " + "  ".join(f"{ZH[r] + ' ' + v:>22}" for r in ("smart", "vap") for v in ("原音", "重合成", "壓平")))
            for k, e in enumerate(s["events"]):
                if e["asked"]:
                    o("  " + f"{'句尾' if e['kind'] == 'end' else '停頓':>4} {e['t_sil']:>10.2f}  "
                      + "  ".join(f"{f((s if v == 'orig' else s[v])[r]['q'][k], 3):>22}" for r in ("smart", "vap") for v in VERSIONS))
        self.redraw()
        self.play(flat=True)

    def panel_nan(self) -> None:
        o = self.out
        nan = [k for k in self.order if self.store["sentences"][k]["lang"] == "nan"]
        if self.mode == "one" and self.stage == 5 or not nan:
            self.mode, self.stage = "langbars", 0
            o.banner("5  by language: mean probability at pauses and at the end (observation; Taiwanese n = "
                     f"{self.store['summary']['by_lang_sentences']['nan']})")
            self.lang_table(READERS, ["orig"])
            o("  沒有任何一個模型宣稱支援台語：VAP 用的是華語那一份，辨識器被指定成華語，LLM 讀的是漢字寫的台語。")
            self.redraw()
            return
        self.i = self.order.index(nan[0]) if self.s["lang"] != "nan" else self.i
        self.panel_one(play=False)
        self.asr_on = True
        self.stage = 5
        a = self.s["asr"]
        self.out(f"  辨識器（被指定成華語）最後寫的：「{a['final']}」")
        self.event_lines(["asr"])
        self.redraw()
        self.play()

    def table(self) -> None:
        o, sm, pol = self.out, self.store["summary"], self.store["policy"]
        o.banner("t  the table on p47", C.AMBER)
        if "one" in sm:
            for e in sm["one"]["events"]:
                if e["asked"]:
                    o(f"  {sm['one']['id']} · {'end of turn' if e['kind'] == 'end' else 'pause of ' + f(e['len_ms'], 0) + ' ms'} at {e['t_sil']:.2f} s:  "
                      f"(a) {f(e['smart'], 2)} · (b) p_now {f(e['vap'], 2)}, p_future {f(e['vap_future'], 2)} · (c, hand transcript) {f(e['text'], 3)} · (c, partials) {f(e['asr'], 3)}")
        a = sm["asr"]
        o(f"  (c) on the recogniser's partials:  the final text settles {f(a['lag_ms_median'], 0)} ms after the hand-marked end (median; {f(a['lag_ms_min'], 0)}–{f(a['lag_ms_max'], 0)}), "
          f"{f(a['compute_s_mean'])} s per decode;  {a['partials_with_ins']} of {a['partials']} partials, in {a['sentences_with_ins']} of {sm['sentences']} sentences, contain words that are not in the transcript;  "
          f"final text exact in {a['final_exact']} of {sm['sentences']}")
        for x in a["examples"]:
            o(f"      {x['id']} at {x['t_audio']:.2f} s: {x['text']!r}  (not said: {' '.join(x['ins'])})")
        o(f"  operating points (ask at {pol['short_ms']:.0f} ms, otherwise wait {pol['long_ms']:.0f} ms):  "
          + " · ".join(f"{SHORT[r]} θ={THETA[r]:g}: P_cut {f(sm['plane'][r]['P_cut'])}, wait {f(sm['plane'][r]['wait_ms_mean'], 0)} ms" for r in READERS))
        o(f"      always {pol['short_ms']:.0f} ms: P_cut {f(sm['plane']['always_short']['P_cut'])}, wait {f(sm['plane']['always_short']['wait_ms_mean'], 0)} ms · "
          f"always {pol['long_ms']:.0f} ms: P_cut {f(sm['plane']['always_long']['P_cut'])}, wait {f(sm['plane']['always_long']['wait_ms_mean'], 0)} ms")
        if "flat" in sm:
            for lg in ("zh", "en"):
                if sm["by_lang_sentences"][lg]:
                    o(f"  pitch flattened, {LANG_EN[lg]} (pause → end; resynthesised / flattened):  "
                      + " · ".join(f"{SHORT[r]} {f(sm['flat'][lg][r]['resynth']['pause_mean'])} → {f(sm['flat'][lg][r]['resynth']['end_mean'])} / "
                                   f"{f(sm['flat'][lg][r]['flat']['pause_mean'])} → {f(sm['flat'][lg][r]['flat']['end_mean'])}" for r in ("smart", "vap")))
        if sm["by_lang_sentences"]["nan"]:
            o(f"  Taiwanese (observation, n = {sm['by_lang_sentences']['nan']}; pause → end), with Mandarin in brackets:  "
              + " · ".join(f"{SHORT[r]} {f(sm['by_lang']['nan'][r]['pause_mean'])} → {f(sm['by_lang']['nan'][r]['end_mean'])} "
                           f"[{f(sm['by_lang']['zh'][r]['pause_mean'])} → {f(sm['by_lang']['zh'][r]['end_mean'])}]" for r in READERS))
        o(f"  the raw P(<|im_end|>) of the language model never exceeds {sm['p_eot_max']:.1e} on unpunctuated text; the (c) rows add the sentence-final punctuation tokens")
        o(f"  [{self._note()}]")

    def regen(self) -> None:
        o = self.out
        if self.live is None:
            o("  （這個模式沒有載模型，g 不能用；./present.sh 才行）")
            return
        it = next((x for x in self.live["items"]() if x["id"] == self.sid), None)
        if it is None:
            o("  （這一句沒有錄音或沒有對字）")
            return
        o.banner(f"g  recomputing {self.sid} now")
        t0 = time.perf_counter()
        m = self.live["models"]()
        o(f"  模型就緒 {time.perf_counter() - t0:.1f} s")
        st = compute([it], m["det"], m["worker"], m["lm"], m["asr"], out=lambda *_: None, do_flat=False)
        new, old = st["sentences"][self.sid], self.s
        tm = st["timing"]
        o(f"  a＋b（子程序，含載入）{tm['audio_readers_orig_s']:.1f} s；c 逐字稿 {tm['text_s']:.1f} s；辨識器的 {len(new['asr']['partials'])} 個 partial {tm['asr_s']:.1f} s")
        for r in READERS:
            dq = [abs(a - b) for a, b in zip(new[r]["q"], old[r]["q"]) if a is not None and b is not None]
            o(f"    {ZH[r]:>14}：與彩排在沉默起點上的最大差 {f(max(dq), 4) if dq else '—'}")
        for k in ("smart", "vap", "text", "asr", "events", "vad", "units"):
            old[k] = new[k]
        self.panel_one(play=False)

    # 圖
    def _note(self) -> str:
        h = self.store["how"]
        return f"{h['smart']} · {h['vap']} · {h['text']} · {h['asr']}" + (f"; {self.tag}" if self.tag else "")

    def make_fig(self):
        import matplotlib.pyplot as plt
        for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[k] = []
        warnings.filterwarnings("ignore", message="Glyph .* missing from font")
        self.plt = plt
        self.font = d1.cjk_font_for("".join(t for s in self.store["sentences"].values() for t in s["ipu_text"]))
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

    def draw(self) -> None:
        fig = self.fig
        fig.clear()
        if self.mode == "one":
            self._draw_one()
        elif self.mode == "plane":
            self._draw_plane()
        elif self.mode == "flatbars":
            self._draw_bars(["smart", "vap"], VERSIONS)
        elif self.mode == "langbars":
            self._draw_bars(READERS, ["orig"])
        else:
            fig.text(0.5, 0.56, "W12 Demo 2 — the same recordings, three kinds of evidence", ha="center", fontsize=24, weight="bold")
            fig.text(0.5, 0.46, "1  one sentence, three traces     2  the recogniser's partials     3  Demo 1's plane     4  pitch flattened     5  Taiwanese     t  table",
                     ha="center", fontsize=13, color="#555555")
        note = self._note()
        fig.text(0.995, 0.004, "[" + (note if len(note) < 230 else note[:227] + "…") + "]", ha="right", va="bottom", fontsize=7, color="#888888")

    def _draw_one(self) -> None:
        s, sid = self.s, self.sid
        kw = {"fontproperties": self.font} if self.font is not None else {}
        gs = self.fig.add_gridspec(4, 1, height_ratios=[2.2, 1.5, 1.5, 1.7], hspace=0.14, left=0.075, right=0.985, top=0.92, bottom=0.075)
        axs = [self.fig.add_subplot(gs[k]) for k in range(4)]
        ax, sx, vx, tx = axs
        dur = s["dur_s"]
        x = self.wave(sid)
        if x is not None:
            ax.plot(np.arange(len(x)) / FS, x / (np.max(np.abs(x)) + 1e-9), color="#555555", lw=0.6)
        for k, (a, b) in enumerate(s["hand"]):
            ax.axvspan(a, b, color="#1f7a4d", alpha=0.13, lw=0)
            ax.text((a + b) / 2, 1.12, s["ipu_text"][k], ha="center", va="bottom", fontsize=13, color="#1f4d33", **kw)
        end = s["hand"][-1][1]
        ax.axvline(end, color="#1f7a4d", ls="--", lw=1.6)
        ax.text(end, -1.2, " hand-marked end", color="#1f7a4d", fontsize=11, va="bottom", ha="left")
        ax.set_ylim(-1.25, 1.6)
        ax.set_yticks([])
        ax.set_title(f"{sid} · {LANG_EN[s['lang']]}" + ("   — dashed red: pitch flattened; grey: resynthesised, pitch kept" if self.flat_on else ""), fontsize=15, loc="left")
        first = s["hand"][0][0]
        for e in s["events"]:
            for a_ in axs:
                a_.axvline(e["t_sil"], color="#999999", lw=0.9, ls=":")
                if e["asked"]:
                    a_.axvline(e["t_query"], color="#444444", lw=0.9, ls="-", alpha=0.35)

        def marks(a_, r: str, src: dict, col: str, label: bool = True, dy: float = 0.06) -> None:
            for k, e in enumerate(s["events"]):
                v = src[r]["q"][k]
                if e["asked"] and v is not None:
                    a_.plot([e["t_query"]], [v], "o", ms=9, color=col, mec="white", mew=1.2, zorder=5)
                    if label:
                        a_.text(e["t_query"] + 0.04, min(v + dy, 0.9), f"{v:.2f}", fontsize=12, color=col, va="bottom", weight="bold")

        # a
        if self.flat_on and "flat" in s:
            sx.step(s["resynth"]["smart"]["t"], s["resynth"]["smart"]["p"], where="post", color=COL["resynth"], lw=1.2)
            sx.step(s["flat"]["smart"]["t"], s["flat"]["smart"]["p"], where="post", color=COL["flat"], lw=1.6, ls="--")
            marks(sx, "smart", s["flat"], COL["flat"], label=False)
        sx.step(s["smart"]["t"], s["smart"]["p"], where="post", color=COL["smart"], lw=1.0, alpha=0.45)
        marks(sx, "smart", s, COL["smart"])
        sx.axhline(THETA["smart"], color="#999999", lw=0.8, ls="--")
        sx.set_ylabel("(a) Smart Turn\nP(complete)", fontsize=11)
        # b
        if self.flat_on and "flat" in s:
            vx.step(s["resynth"]["vap"]["t"], s["resynth"]["vap"]["now"], where="post", color=COL["resynth"], lw=1.2)
            vx.step(s["flat"]["vap"]["t"], s["flat"]["vap"]["now"], where="post", color=COL["flat"], lw=1.6, ls="--")
            marks(vx, "vap", s["flat"], COL["flat"], label=False)
        vx.step(s["vap"]["t"], s["vap"]["now"], where="post", color=COL["vap"], lw=1.8, label="p_now: system speaks in the next 0–600 ms")
        vx.step(s["vap"]["t"], s["vap"]["future"], where="post", color=COL["vap"], lw=1.2, ls=":", label="p_future: 600–2000 ms")
        marks(vx, "vap", s, COL["vap"])
        vx.axhline(THETA["vap"], color="#999999", lw=0.8, ls="--")
        vx.set_ylabel(f"(b) VAP ({s['vap']['model']})\nP(system next)", fontsize=11)
        vx.legend(fontsize=9, loc="upper left", ncol=2, frameon=False)
        # c
        t, p = s["text"]["t"], s["text"]["p"]
        tx.step([first] + t + [dur], [0.0] + p + [p[-1] if p else 0.0], where="post", color=COL["text"], lw=1.8, label="hand transcript (each character or word when it has been said)")
        marks(tx, "text", s, COL["text"], dy=0.04)
        if self.asr_on:
            ps = s["asr"]["partials"]
            ta, pa = [q["avail"] for q in ps], [q["p"] if q["p"] is not None else 0.0 for q in ps]
            tx.step([first] + ta + [max(dur, ta[-1] if ta else dur)], [0.0] + pa + [pa[-1] if pa else 0.0], where="post", color=COL["asr"], lw=1.8,
                    label="the recogniser's partials (when each one is ready)")
            marks(tx, "asr", s, COL["asr"], dy=-0.14)
            for q in ps:
                if q["ins"]:
                    tx.plot([q["avail"]], [0.93], "v", ms=8, color=COL["flat"])
        tx.axhline(THETA["text"], color="#999999", lw=0.8, ls="--")
        tx.set_ylabel("(c) LLM reads the words\nP(end next)", fontsize=11)
        tx.legend(fontsize=9, loc="upper left", frameon=False)
        tx.set_xlabel("time (s)   ·   dotted: silence begins (VAD)   ·   solid grey: the moment each reader is asked", fontsize=11)
        for a_ in axs:
            a_.set_xlim(0, max(dur, 0.1))
            a_.tick_params(labelsize=10)
        for a_ in axs[:3]:
            a_.tick_params(labelbottom=False)
        for a_ in (sx, vx, tx):
            a_.set_ylim(-0.04, 1.06)

    def _draw_plane(self) -> None:
        ax = self.fig.add_axes([0.08, 0.11, 0.88, 0.8])
        pl, pol, sw = self.store["plane"], self.store["policy"], self.store["d1"]["sweep"]
        ax.plot([r["wait_ms_mean"] for r in sw], [r["P_cut"] for r in sw], "o-", color=COL["d1"], lw=1.4, ms=6, label="Demo 1: silence threshold only, 100–2000 ms")
        for r in sw:
            if r["T_ms"] in (300, 700, 1500):
                ax.annotate(f"{r['T_ms']} ms", (r["wait_ms_mean"], r["P_cut"]), textcoords="offset points", xytext=(8, 6), fontsize=11, color=COL["d1"])
        for r in READERS:
            e = pl["readers"][r]
            pts = sorted(e["sweep"], key=lambda q: q["theta"])
            ax.plot([q["wait_ms_mean"] for q in pts], [q["P_cut"] for q in pts], "-", color=COL[r], lw=1.6, alpha=0.75)
            n = e["nominal"]
            mk, ms = {"smart": ("o", 17), "vap": ("s", 13), "text": ("D", 11), "asr": ("^", 9)}[r]      # 大的畫在下面：重疊時每一個都看得到
            ax.plot([n["wait_ms_mean"]], [n["P_cut"]], mk, ms=ms, color=COL[r], mec="white", mew=1.2, label=f"{NAME[r]}, θ = {THETA[r]:g}", zorder=6 + READERS.index(r))
        o_ = pl["oracle"]
        ax.plot([o_["wait_ms_mean"]], [o_["P_cut"]], "*", ms=24, color="#b9770e", mfc="none", mew=1.8, label="a reader that is never wrong", zorder=5)
        xs = [r["wait_ms_mean"] for r in sw] + [pl["always_long"]["wait_ms_mean"]]
        ax.set_xlim(min(0, min(xs) - 50), max(xs) + 150)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("extra wait after the hand-marked end, mean over sentences (ms)", fontsize=14)
        ax.set_ylabel("share of mid-turn pauses spoken into", fontsize=14)
        ax.set_title(f"ask once the silence has lasted {pol['short_ms']:.0f} ms; speak if P ≥ θ, otherwise wait {pol['long_ms']:.0f} ms"
                     f" · {self.store['summary']['sentences']} sentences, one speaker · each line: one reader, all θ", fontsize=13, loc="left")
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=12)
        ax.legend(fontsize=11, loc="upper right")

    def _draw_bars(self, readers: list[str], vers: list[str]) -> None:
        sm = self.store["summary"]
        langs = [lg for lg in LANG_EN if sm["by_lang_sentences"][lg]]
        gs = self.fig.add_gridspec(1, max(1, len(langs)), left=0.07, right=0.985, top=0.86, bottom=0.2, wspace=0.12)
        hatch = {"orig": "", "resynth": "..", "flat": "//"}
        for j, lg in enumerate(langs):
            ax = self.fig.add_subplot(gs[j])
            ticks, labels, k = [], [], 0
            for r in readers:
                for ver in vers:
                    e = sm["flat"][lg][r][ver] if len(vers) > 1 else sm["by_lang"][lg][r]
                    pm, em = e["pause_mean"] or 0.0, e["end_mean"] or 0.0
                    ax.bar(k - 0.19, pm, 0.36, color=COL[r], alpha=0.35, hatch=hatch[ver], edgecolor=COL[r])
                    ax.bar(k + 0.19, em, 0.36, color=COL[r], hatch=hatch[ver], edgecolor="white")
                    ax.text(k - 0.19, pm + 0.015, f(e["pause_mean"]), ha="center", fontsize=9)
                    ax.text(k + 0.19, em + 0.015, f(e["end_mean"]), ha="center", fontsize=9)
                    ticks.append(k)
                    labels.append({"orig": "original", "resynth": "resynth.", "flat": "flat"}[ver] if len(vers) > 1 else SHORT[r])
                    k += 1
                if len(vers) > 1:
                    ax.text(k - 2, -0.115, SHORT[r], ha="center", va="top", fontsize=11, color=COL[r], weight="bold")
                k += 0.4
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, fontsize=9, rotation=0 if len(vers) > 1 else 15)
            ax.set_ylim(0, 1.08)
            n = sm["by_lang"][lg][readers[0]]
            ax.set_title(f"{LANG_EN[lg]}: sentences {sm['by_lang_sentences'][lg]}, pauses asked {n['pause_n']}", fontsize=13, loc="left")
            ax.grid(axis="y", alpha=0.25)
            if j:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("mean probability when asked", fontsize=13)
        self.fig.text(0.07, 0.93, ("Pitch flattened" if len(vers) > 1 else "By language") + " — pale bar: at mid-turn pauses (should be low); solid bar: at the end of the turn (should be high)",
                      fontsize=14, weight="bold")
        if len(vers) > 1:
            self.fig.text(0.07, 0.075, "resynth. = through the same resynthesis with the pitch untouched (the control); flat = pitch replaced by its median.", fontsize=10.5, color="#555555")
        self.fig.text(0.07, 0.045, "One speaker, scripted sentences; no model here claims Taiwanese. Means over a handful of pauses: read the direction, not the digits.", fontsize=10.5, color="#555555")

    # 鍵
    def menu(self) -> None:
        o = self.out
        o(f"\n  {len(self.order)} 句：{' '.join(self.order)}")
        o("  1 一句話、三條軌跡   2 加上辨識器的 partial   3 Demo 1 的平面   4 壓平音高（再按：依語言）   5 台語（再按：依語言）")
        o("  ] [ 下一句／上一句   w W1 那一句   p 再播   f 播壓平的   g 現場重算這一句   t 表   h 選單   q 離開")

    def dispatch(self, k: str | None) -> bool:
        if k != "5" and self.stage == 5:
            self.stage = 0
        if k == "1": self.panel_one()
        elif k == "2": self.panel_asr()
        elif k == "3": self.panel_plane()
        elif k == "4": self.panel_flat()
        elif k == "5": self.panel_nan()
        elif k in ("]", "n"): self.move(+1)
        elif k in ("[", "b"): self.move(-1)
        elif k == "w": self.move(sid="w1")
        elif k == "p": self.play()
        elif k == "f": self.play(flat=True)
        elif k == "g": self.regen()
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
        self.font = d1.cjk_font_for("".join(t for s in self.store["sentences"].values() for t in s["ipu_text"]))
        d = CFG["display"]
        folder.mkdir(parents=True, exist_ok=True)

        def shot(name: str) -> None:
            self.fig = plt.figure(figsize=(d["fig_w"], d["fig_h"]))
            self.draw()
            self.fig.savefig(folder / f"{name}.png", dpi=100)
            plt.close(self.fig)
            self.fig = None

        self.dispatch("1"); shot(f"one_{self.sid}_1")
        self.dispatch("2"); shot(f"one_{self.sid}_2_asr")
        self.dispatch("3"); shot("plane")
        if self.store.get("flat"):
            self.dispatch("4"); shot(f"one_{self.sid}_4_flat")
            self.dispatch("4"); shot("flat_by_language")
        if any(self.store["sentences"][k]["lang"] == "nan" for k in self.order):
            self.dispatch("5"); shot(f"one_{self.sid}_5")
            self.dispatch("5"); shot("by_language")
        self.table()

    def versions(self) -> dict:
        v = C.versions()
        from importlib import metadata
        for pkg in ("torch", "transformers", "silero-vad"):
            try:
                v[pkg] = metadata.version(pkg)
            except Exception:
                v[pkg] = None
        return v

    def save(self, folder: Path, stem: str, worker_versions: dict | None = None) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        log = {"time": C.now(), "tag": self.tag, "versions": self.versions(), "worker_versions": worker_versions or {}, "model_lock": read_lock(),
               "config": CFG, "store": self.store}
        (folder / f"{stem}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
        (folder / f"{stem}.txt").write_text(self.out.text(), encoding="utf-8")
        C.note(f"  存在 {folder}/（{stem}.json、{stem}.txt）")


# ── fetch／check／export ─────────────────────────────────────────────────────
def fetch() -> None:
    from huggingface_hub import HfApi, snapshot_download
    C.banner("下載模型", C.AMBER)
    w = Worker()
    res = w.call("fetch")
    for repo, sha in res["lock"].items():
        print(f"  {repo} @ {sha[:12]}（../.venv-turn）")
    lock = read_lock()
    w7 = HERE.parent / "w07_d1_hallucination" / "model.lock"
    if w7.exists():
        for line in w7.read_text(encoding="utf-8").splitlines():
            if line.startswith(CFG["asr"]["repo"] + " "):
                lock.setdefault(CFG["asr"]["repo"], line.split()[1])
    for repo in (CFG["text"]["repo"], CFG["asr"]["repo"]):
        if repo not in lock:
            lock[repo] = HfApi().model_info(repo).sha
        path = snapshot_download(repo, revision=lock[repo], allow_patterns=["*.json", "*.txt", "*.safetensors"])
        print(f"  {repo} @ {lock[repo][:12]} → {path}")
    write_lock(lock)
    print("  commit 寫進 model.lock（進版控）。Whisper small 與 W7 Demo 1 同一個 commit。")
    print("\n下一步：./present.sh align → ./present.sh check → ./present.sh rehearse")


def check(no_audio: bool = False) -> None:
    C.banner("課前體檢", C.AMBER)
    res: dict = {"time": C.now(), "versions": Demo(d1.Out(), {"order": [], "sentences": {}}, RUNS).versions(), "model_lock": read_lock()}
    print("  共用環境：" + "、".join(f"{k} {v}" for k, v in res["versions"].items() if k != "platform"))
    rng = np.random.default_rng(0)
    probe = HERE.parent / "w03_d3_blank_heatmap" / "audio" / "utterance.wav"
    x = C.load_wav(probe, FS) if probe.exists() else 0.01 * rng.standard_normal(6 * FS)
    what = "W3 那一句（英語，5.9 s）" if probe.exists() else "6 秒白噪音"
    try:
        w = Worker()
        res["worker_versions"] = w.call("versions")
        print("  ../.venv-turn：" + "、".join(f"{k} {v}" for k, v in res["worker_versions"].items()))
        with tempfile.TemporaryDirectory(prefix="w12d2_") as td:
            wav = Path(td) / "probe.wav"
            C.save_wav(wav, x, FS)
            job = [{"key": "probe", "wav": str(wav), "vap_lang": g, "smart_times": [round(t, 2) for t in np.arange(1.0, len(x) / FS, 0.5)] + [len(x) / FS],
                    "flat": str(Path(td) / "flat.wav"), "resynth": str(Path(td) / "resynth.wav")} for g in sorted(set(CFG["vap"]["lang"].values()))]
            t0 = time.perf_counter()
            fl = w.flatten(job[:1])["probe"]
            res["flatten"] = {**fl, "seconds": time.perf_counter() - t0}
            print(f"  壓平音高（Praat）：{what}，F0 起伏 {f(fl.get('f0_sd_semitones'))} → {f(fl.get('flat_f0_sd_semitones'))} 個半音，{res['flatten']['seconds']:.1f} s")
            res["audio_readers"] = {}
            for j in job:
                t0 = time.perf_counter()
                r = w.run([j])
                e = r["items"]["probe"]
                res["audio_readers"][j["vap_lang"]] = {"seconds_with_load": time.perf_counter() - t0, "load_s": r["load_s"], "smart_ms_per_call": e["smart"]["ms_per_call"],
                                                       "smart_last": e["smart"]["p"][-1], "smart_mid": e["smart"]["p"][len(e["smart"]["p"]) // 2],
                                                       "vap_compute_s": e["vap"]["compute_s"], "vap_frames": len(e["vap"]["t"]), "vap_now_last": e["vap"]["now"][-1]}
                print(f"  Smart Turn：一次 {e['smart']['ms_per_call']:.0f} ms；句子中間 {e['smart']['p'][len(e['smart']['p']) // 2]:.2f}、最後 {e['smart']['p'][-1]:.2f}"
                      f"   VAP（{j['vap_lang']}）：{len(e['vap']['t'])} 格、{e['vap']['compute_s']:.2f} s，最後一格 p_now {e['vap']['now'][-1]:.2f}   （含載入 {res['audio_readers'][j['vap_lang']]['seconds_with_load']:.1f} s）")
    except Exception as e:
        res["worker_error"] = repr(e)
        print(f"  {C.RED}../.venv-turn 那一半不通：{e}{C.RESET}")
    try:
        t0 = time.perf_counter()
        lm = TextLM()
        tl = time.perf_counter() - t0
        t0 = time.perf_counter()
        ex = {s: lm(s) for s in CFG["text"]["probe"]}
        res["text"] = {"how": lm.how, "load_s": tl, "seconds_per_call": (time.perf_counter() - t0) / len(ex), "probe": ex}
        print(f"  文字 LLM：載入 {tl:.1f} s、一次 {1000 * res['text']['seconds_per_call']:.0f} ms。{lm.how}")
        for s, r in ex.items():
            print(f"      P(end) {r['p_end']:.3f}   只算結束符號 {r['p_eot']:.1e}   「{s}」")
    except Exception as e:
        res["text"] = {"error": repr(e)}
        print(f"  {C.RED}文字 LLM 載不起來：{e!r}（./present.sh fetch）{C.RESET}")
    try:
        t0 = time.perf_counter()
        asr = Asr()
        tl = time.perf_counter() - t0
        txt, dt = asr.decode(x, "en")
        res["asr"] = {"how": asr.how, "load_s": tl, "seconds_per_decode": dt, "text": txt}
        print(f"  辨識器：載入 {tl:.1f} s、解一次 {dt:.2f} s：「{txt}」")
    except Exception as e:
        res["asr"] = {"error": repr(e)}
        print(f"  {C.RED}Whisper 載不起來：{e!r}（./present.sh fetch）{C.RESET}")
    st = align_state()
    res["recorded"], res["labelled"], res["aligned"] = ([s["id"] for s in st if s[k]] for k in ("recorded", "segments", "aligned"))
    print(f"  Demo 1 的錄音 {len(res['recorded'])} / {len(st)}、手標 {len(res['labelled'])} / {len(st)}、對字 {len(res['aligned'])} / {len(st)}"
          + ("" if len(res["aligned"]) == len(st) else f"   還沒對字：{' '.join(s['id'] for s in st if s['segments'] and not s['aligned'])}"))
    stale = [s["id"] for s in st if s["stale"]]
    if stale:
        print(f"  {C.AMBER}手標改過、對字作廢的：{' '.join(stale)}（./present.sh align）{C.RESET}")
    for s in st:
        if s["segments"] and len(s["chunks"]) != len(s["segments"]):
            print(f"    {s['id']}：手標 {len(s['segments'])} 段語音、清單上 {len(s['chunks'])} 段字（「嗯」自成一段時就會這樣；對字時照聽到的打）")
    if not no_audio:
        try:
            import sounddevice as sd
            do = sd.query_devices(kind="output")
            res["devices"] = {"output": do["name"]}
            print(f"  輸出：{do['name']}")
        except Exception as e:
            res["devices"] = {"error": repr(e)}
            print(f"  {C.RED}音訊裝置查不到：{e!r}{C.RESET}")
    RUNS.mkdir(exist_ok=True)
    (RUNS / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print("  → runs/check.json")


def export() -> None:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    st = log["store"]
    if st.get("standin"):
        sys.exit("runs/rehearsal/ 是替身讀者跑的，不匯出")
    data = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    pts = ("theta", "P_cut", "wait_ms_mean", "cut_pauses", "pauses", "asked", "yes_at_pause", "yes_at_end", "sentences")
    data["demo2"] = {
        "source": "demos/w12_d2_three_cues/runs/rehearsal/rehearsal.json", "time": log["time"], "how": st["how"], "policy": st["policy"],
        "versions": {**{k: log["versions"].get(k) for k in ("python", "numpy", "torch", "transformers", "silero-vad")},
                     **{"worker_" + k: v for k, v in log.get("worker_versions", {}).items()}},
        "model_lock": log.get("model_lock", {}), "order": st["order"], "summary": st["summary"],
        "plane": {"d1_sweep": st["d1"]["sweep"], "readers": {r: [{k: q[k] for k in pts} for q in st["plane"]["readers"][r]["sweep"]] for r in READERS}},
        "events": {sid: [{"kind": e["kind"], "t_sil": e["t_sil"], "len_ms": e["len_ms"], "asked": e["asked"], **{r: s[r]["q"][k] for r in READERS}}
                         for k, e in enumerate(s["events"])] for sid, s in st["sentences"].items()},
        "lang": {sid: s["lang"] for sid, s in st["sentences"].items()},
    }
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"→ {METRICS}（demo2：{len(st['order'])} 句）")


# ── fake／selftest ───────────────────────────────────────────────────────────
def fake_items(folder: Path, n: int | None = None) -> list[dict]:
    items = d1.fake_items(n=n, folder=folder)
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
    for it in items:
        it["wav"] = str(folder / f"{it['id']}.wav")
        it["ipu_text"] = [" ".join(words[(3 * k + j) % len(words)] for j in range(3)) for k in range(len(it["hand"]))]
    return items


def fake_store(folder: Path, n: int | None = None, out=print) -> dict:
    items = fake_items(folder, n)
    return compute(items, d1.StandIn(), StandInWorker(items), StandInLM(items), StandInAsr(), out, media=folder)


def selftest() -> None:
    C.banner("selftest（不需要模型、麥克風、錄音）", C.AMBER)
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")
    bad = 0

    def chk(name: str, cond: bool, extra: str = "") -> None:
        nonlocal bad
        bad += 0 if cond else 1
        print(f"  {C.GREEN + '✓' if cond else C.RED + '✗'}{C.RESET} {name}" + (f"   {extra}" if extra else ""))

    # 字與時間
    chk("to_units：漢字一字一個、拉丁字母成詞、標點丟掉", P.to_units("請幫我設鬧鐘，6:30。") == list("請幫我設鬧鐘") + ["6", "30"]
        and P.to_units("I'd like to — no, wait!") == ["i'd", "like", "to", "no", "wait"])
    chk("join_units：漢字不加空白、詞之間加", P.join_units(["播", "放", "jay", "chou", "的", "歌"]) == "播放 jay chou 的歌")
    us = P.unit_times(["我想訂", "嗯", "票"], [[1.0, 1.6], [2.0, 2.2], [3.0, 3.5]])
    chk("unit_times：每一段最後一個字落在手標的邊界上", [u["t"] for u in us if u["exact"]] == [1.6, 2.2, 3.5] and [u["t"] for u in us][:3] == [1.2, 1.4, 1.6])
    chk("prefix_at：只給已經說完的字", P.prefix_at(us, 1.45) == ["我", "想"] and P.prefix_at(us, 2.2) == ["我", "想", "訂", "嗯"] and P.prefix_at(us, 0.5) == [])
    try:
        P.unit_times(["a"], [[0, 1], [2, 3]])
        chk("unit_times：段數對不上要報錯", False)
    except ValueError:
        chk("unit_times：段數對不上要報錯", True)
    # 對齊
    al = P.align(list("我想定一張下"), list("我想訂一張下週三去台南的票"))
    chk("align：還沒說到的後半句不算錯", al["dist"] == 1 and al["sub"] == [("訂", "定")] and not al["ins"] and al["ref_used"] == 6)
    al = P.align(["謝", "謝", "收", "看"], list("我想訂一張"))
    chk("align：逐字稿裡沒有的字數得出來", len(al["ins"]) + len(al["sub"]) == 4, f"ins {al['ins']} sub {al['sub']}")
    chk("align：空的 partial", P.align([], ["a"])["dist"] == 0)
    al = P.align(list("我想定義"), list("我想訂一"))
    chk("align：一樣近時算「換」不算「多」", not al["ins"] and len(al["sub"]) == 2 and al["ref_used"] == 4)
    # 決策規則
    row = {"pause_frames": [3, 10, 60], "q": [None, 0.2, 0.9, 0.8], "end_offset_ms": 64.0}
    dd = P.decide(row["pause_frames"], row["q"], 64.0, 0.5, 7, 47, 32.0)
    chk("decide：短於 T_short 的停頓不問；說完整的與長過 T_long 的被開口", dd["cut"] == [2] and dd["asked"] == 2 and dd["yes_at_pause"] == 1 and dd["wait_ms"] == 7 * 32 + 64)
    dd = P.decide([10, 60], [0.2, 0.3, None], 0.0, 0.5, 7, 47, 32.0)
    chk("decide：長過 T_long 的停頓不管讀者怎麼說都被開口；句尾沒有讀數就等 T_long", dd["cut"] == [1] and dd["wait_ms"] == 47 * 32)
    chk("at_or_before", P.at_or_before([0.1, 0.2, 0.3], [1, 2, 3], 0.25) == 2 and P.at_or_before([0.1], [1], 0.05) is None)
    g = P.theta_grid([row])
    chk("theta_grid：從一律開口到一律等", g[0] == 0.0 and g[-1] > 1.0 and 0.9 in g)

    # 整條流程：合成的句子、替身讀者
    folder = RUNS / "_selftest"
    folder.mkdir(parents=True, exist_ok=True)
    out = d1.Out()
    st = fake_store(folder, n=8, out=lambda *_: None)
    sents = st["sentences"]
    chk("流程：每一句都有四個讀者在每一個沉默起點的值", all(len(s[r]["q"]) == len(s["events"]) for s in sents.values() for r in READERS))
    chk("流程：三個版本都有（原音／重合成／壓平）", all("flat" in s and "resynth" in s for s in sents.values()))
    # θ = 0 → 等於 Demo 1 的規則在 T_short；θ > 1 → 在 T_long：拿 Demo 1 的 endpoint.py 逐格跑一次來對
    items = fake_items(folder, n=8)
    det = d1.StandIn()
    for label, n, pt in (("一律開口 = Demo 1 的規則在 T_short", N_SHORT, st["plane"]["always_short"]), ("一律等 = Demo 1 的規則在 T_long", N_LONG, st["plane"]["always_long"])):
        cut = pauses = 0
        waits = []
        for it in items:
            a = det.probs(it["x"]) >= float(d1.CFG["vad"]["threshold"])
            tr = E.turn(a, HOP, FS, it["hand"][0][0], it["hand"][-1][1], d1.MIN_PAUSE, float(d1.CFG["sweep"]["lead_s"]))
            r = E.apply_rule(a, tr, n)
            cut += len(r["cut"])
            pauses += len(tr["pauses"])
            waits.append(1000 * (r["end_fire"] * HOP / FS - it["hand"][-1][1]))
        chk(f"平面：{label}", pt["cut_pauses"] == cut and pt["pauses"] == pauses and abs(pt["wait_ms_mean"] - float(np.mean(waits))) < 0.11,
            f"{pt['cut_pauses']} / {pt['pauses']} 對 {cut} / {pauses}；{pt['wait_ms_mean']:.1f} 對 {np.mean(waits):.1f} ms")
    for r in READERS:
        sw = sorted(st["plane"]["readers"][r]["sweep"], key=lambda q: q["theta"])
        chk(f"平面：{r} 的 θ 越高，被開口的停頓不會變多、等的時間不會變短",
            all(a["cut_pauses"] >= b["cut_pauses"] and a["wait_ms_mean"] <= b["wait_ms_mean"] + 1e-9 for a, b in zip(sw[:-1], sw[1:])))
        none = any(v is None and e["asked"] for s in sents.values() for v, e in zip(s[r]["q"], s["events"]))
        lo, a_s, a_l = sw[0], st["plane"]["always_short"], st["plane"]["always_long"]
        chk(f"平面：{r} 的兩端落在 Demo 1 的曲線上" + ("（θ = 0 那一端：還沒有字可讀的起點照樣等，所以只會更少）" if none else ""),
            sw[-1]["cut_pauses"] == a_l["cut_pauses"] and abs(sw[-1]["wait_ms_mean"] - a_l["wait_ms_mean"]) < 1e-9
            and (lo["cut_pauses"] <= a_s["cut_pauses"] if none else lo["cut_pauses"] == a_s["cut_pauses"] and abs(lo["wait_ms_mean"] - a_s["wait_ms_mean"]) < 1e-9))
    chk("平面：永遠不錯的讀者不會開口在 T_long 以下的停頓", st["plane"]["oracle"]["cut_pauses"] == st["plane"]["always_long"]["cut_pauses"]
        and abs(st["plane"]["oracle"]["wait_ms_mean"] - st["plane"]["always_short"]["wait_ms_mean"]) < 1e-9)
    chk("替身辨識器：最後的字與逐字稿相同、沒有多出來的字", all(s["asr"]["final_dist"] == 0 and s["asr"]["n_with_ins"] == 0 for s in sents.values()))
    chk("替身辨識器：字比聲音晚（延遲 > 0）", all(s["asr"]["lag_ms"] > 0 for s in sents.values()))
    json.dumps(st, default=float)
    chk("store 可以存成 json", True)
    import matplotlib
    matplotlib.use("Agg")
    d = Demo(out, st, folder, tag="SELFTEST", media=folder)
    _p = print
    try:
        import builtins
        builtins.print = lambda *a, **k: None
        d.run_all(folder)
        d.dispatch("]"); d.dispatch("w"); d.dispatch("g"); d.dispatch("h")
    finally:
        builtins.print = _p
    chk("每一個鍵都走得完、每一張圖都畫得出來", len(list(folder.glob("*.png"))) >= 5, f"{len(list(folder.glob('*.png')))} 張圖在 runs/_selftest/")
    print(f"\n{C.GREEN}selftest 全過{C.RESET}" if not bad else f"\n{C.RED}selftest 有 {bad} 項沒過{C.RESET}")
    sys.exit(1 if bad else 0)


# ── main ─────────────────────────────────────────────────────────────────────
def load_rehearsal(out, tag: str, live=None) -> Demo:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    out(f"  讀回 {log['time']} 的彩排（{len(log['store']['order'])} 句）。")
    return Demo(out, log["store"], d1.AUDIO, tag=f"{tag} {log['time'][:10]}", live=live)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "rehearse", "replay", "align", "fetch", "check", "fake", "selftest", "export"])
    ap.add_argument("which", nargs="?", help="align 用：<id>｜all（不給＝接著做還沒做的）")
    ap.add_argument("--auto", action="store_true", help="align：段數對得上的句子直接用清單上的字，不逐段聽")
    ap.add_argument("--no-plot", action="store_true", help="不開視窗，鍵在終端機按")
    ap.add_argument("--no-audio", action="store_true", help="check：跳過音訊裝置")
    ap.add_argument("--no-flat", action="store_true", help="rehearse：不做壓平音高的兩個版本（快三分之二）")
    ap.add_argument("--only", help="rehearse：只算這幾句（逗號分隔）；結果存 runs/preview/，不動 runs/rehearsal/")
    args = ap.parse_args()
    if args.cmd == "align": align(args.which, args.auto); return
    if args.cmd == "fetch": fetch(); return
    if args.cmd == "check": check(args.no_audio); return
    if args.cmd == "selftest": selftest(); return
    if args.cmd == "export": export(); return

    if args.cmd == "rehearse" or args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
    out = d1.Out()
    out.banner("W12 Demo 2: the same recordings, three kinds of evidence")
    wv: dict = {}
    if args.cmd == "fake":
        FAKE.mkdir(parents=True, exist_ok=True)
        out(f"  {C.AMBER}FAKE：合成的句子與替身讀者。數字沒有意義，只用來演練按鍵。{C.RESET}")
        d = Demo(out, fake_store(FAKE, out=out), FAKE, tag="FAKE", media=FAKE)
    elif args.cmd == "replay":
        d = load_rehearsal(out, "replay of")
    elif args.cmd == "show":
        cache: dict = {}

        def models() -> dict:
            if not cache:
                cache.update(det=d1.Silero(), worker=Worker(), lm=TextLM(), asr=Asr())
            return cache
        d = load_rehearsal(out, "rehearsal of", live={"items": load_items, "models": models})
    else:
        items = load_items()
        st = align_state()
        missing = [s["id"] for s in st if not (s["recorded"] and s["segments"] and s["aligned"])]
        if args.only:
            items = [it for it in items if it["id"] in args.only.split(",")]
        if not items:
            sys.exit("還沒有「錄好、標好、字也對好」的句子：先做 Demo 1 的 record 與 label，再 ./present.sh align；只想演練按鍵：./present.sh fake")
        if missing and not args.only:
            out(f"  {C.AMBER}這幾句還沒錄、沒標或沒對字，這次不算進去：{' '.join(missing)}{C.RESET}")
        t0 = time.perf_counter()
        worker = Worker()
        store = compute(items, d1.Silero(), worker, TextLM(), Asr(), out, do_flat=not args.no_flat)
        wv = worker.versions
        tm = store["timing"]
        out(f"  {len(store['order'])} 句，共 {time.perf_counter() - t0:.0f} 秒：" + "、".join(f"{k[:-2]} {v:.0f}" for k, v in tm.items() if k.endswith("_s") and isinstance(v, float) and k != "total_s"))
        d = Demo(out, store, d1.AUDIO, tag="preview" if args.only else "rehearsal")
    if args.cmd == "rehearse":
        folder = RUNS / "preview" if args.only else REHEARSAL
        d.run_all(folder)
        d.save(folder, "rehearsal", wv)
        if not args.only:
            export()
            print("\n下一步：./present.sh 自己按一遍 1 2 3 4 4 5 5 t；runs/rehearsal/*.png 看過；數字回填 p47 的表。")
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
