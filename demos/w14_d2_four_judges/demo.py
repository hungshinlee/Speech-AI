# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W14 demo 2：裁判看不看得到時間（投影片 "Before Demo 2"、"Demo 2: how it runs"、"Demo 2 — four versions, four judges"）。

一段對話（W13 demo 3 合成好的句子取前幾句：使用者、系統輪流），排成四條時間軸——每一句的聲音、每一個字、
順序都一樣，不同的只有「下一句從哪裡開始」：

  1 scripted   每次換人空 200 ms
  2 late       系統的每一句晚 2 秒
  3 early      系統在使用者講完前 1 秒就開始（搶話）
  4 no_stop    使用者在系統講完前 2 秒插話，系統照樣講完

四個版本各自辨識成逐字稿（每條聲道各自過 Whisper），然後四個裁判回答同一個問題
「系統的輪替自不自然？1–5」：

  a  文字 LLM，只給逐字稿            b  同一個 LLM，逐字稿每一句前面加起訖時間
  c  會聽的模型，給它聲音（混成一條）  d  規則：W14 demo 1 的三把尺（只看哪一條聲道什麼時候有聲音）

  show       課堂：讀 runs/rehearsal/ 的結果，四個版本的聲音從句子重新拼（一秒內），視窗裡單鍵操作。
             --live：不讀彩排，現場全部重跑（辨識、三個模型；一兩分鐘）
  rehearse   課前：不互動，全部跑一遍，圖、數字、紀錄存 runs/rehearsal/（進版控 = 現場的退路），並匯出到投影片的 json
             --preview 寫到 runs/preview/、不匯出；--llm <repo> 換一個文字 LLM；--no-audio-lm 不跑 c
  replay     現場出狀況時：同 show，但保證不載任何模型（鍵 g 不能用）
  fetch      文字 LLM 的權重（W1 demo 2 抓過就只是確認）→ model.lock；確認 Whisper 與會聽的模型在快取裡（要網路）
  check      課前體檢：句子在不在、四條時間軸量到的空隙對設定、辨識器、文字 LLM、會聽的模型、音訊裝置 → runs/check.json
  fake       沒有模型、沒有合成的聲音也能演練按鍵：替身（畫面標明；數字沒有意義）
  selftest   不需要模型：拼接、規則、逐字稿與 prompt、讀分數、fake 整條流程
  export     runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w14/w14-metrics.json（鍵 demo2）

視窗裡的鍵（順序照投影片講稿的【操作】）：
  1 2 3 4  播一個版本，畫兩條聲道（上：使用者；下：系統）    0  四條時間軸疊在一起
  w  四份逐字稿並排（字相不相同）        p  裁判 a 與 b 實際讀到的東西（目前這個版本）
  a  文字 LLM、只讀逐字稿    b  同一個 LLM、加起訖時間    c  會聽的模型    d  規則
  m  兩條聲道混成一條再辨識：逐字稿變了沒有、a 的分數跟著變了沒有
  g  現場再問一次文字 LLM（a 與 b；第一次按要載模型）
  v  教室的舉手（輸入四個數字）    t  表（投影片上的那一張）    h  選單    q  離開
  播放不擋鍵盤：開始播之後按任何一個鍵就停。

數字的定義：
  輪           同一條聲道上相隔不到 1 秒的語音段算同一輪（偵測器是 W12 demo 3 的能量門檻）
  a、b 的分數  回答的第一個 token 是 1…5 的機率，歸一之後的期望值 Σ d·p(d)；另附溫度 0 生成的那個數字
  c 的分數     回答裡第一個 1…5 的數字（溫度 0）
  d            g = 系統的一輪開始 − 它回應的那一輪使用者的話結束；接手 = 回應 ≥ 1 秒（Full-Duplex-Bench v1 的記法，只看長度）；
               被插話之後還講多久 = 系統那一輪結束 − 使用者插進來的時刻；W1 = g 對 W14 demo 1 那條參考分布的距離
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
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
import judging as J  # noqa: E402

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
SRC, LAY, TRN, ASR, JD, LLM, ALM, DSP = (CFG[k] for k in ("source", "layout", "turns", "asr", "judge", "llm", "audio_lm", "display"))
VERSIONS: list[dict] = CFG["version"]
KEYS = [v["key"] for v in VERSIONS]
RUNS = HERE / "runs"
REHEARSAL = RUNS / "rehearsal"
BUILD = RUNS / "_build"
FAKE = RUNS / "_fake"
LOCK = HERE / "model.lock"
ASSETS = (DEMOS.parent / "slides" / "assets" / "w14").resolve()
METRICS = ASSETS / "w14-metrics.json"


def P(rel: str) -> Path:
    return (HERE / rel).resolve()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W13 = P(SRC["w13"])
W13CFG = tomllib.loads((W13 / "demo_config.toml").read_text(encoding="utf-8"))
N = int(SRC["n_turns"])
TURNS: list[str] = tomllib.loads((W13 / "dialogue.toml").read_text(encoding="utf-8"))["turns"][:N]
UTT = W13 / "audio" / "utt"
VOICES = (W13CFG["tts"]["voice_a"], W13CFG["tts"]["voice_b"])
SR = int(W13CFG["tts"]["sr"])
D = load_module("w12_duplex", P(SRC["w12"]) / "duplex.py")            # the detector: the same file W12 demo 3 runs
W12CFG = tomllib.loads((P(SRC["w12"]) / "demo_config.toml").read_text(encoding="utf-8"))
V = W12CFG["vad"]
LONG = float(W12CFG["events"]["long_s"])
R = load_module("w14_rulers", P(SRC["w14d1"]) / "rulers.py")          # Demo 1's rulers
D1CFG = tomllib.loads((P(SRC["w14d1"]) / "demo_config.toml").read_text(encoding="utf-8"))
REF = R.Reference(D1CFG["reference"], name=D1CFG["reference"]["name"])
EDGES = R.bin_edges(D1CFG["bins"])
MERGE = float(TRN["merge_s"])
ROWS = ("a", "b", "c", "d")
ROW_EN = {"a": "a · a text LLM, transcript only", "b": "b · the same LLM, with timestamps", "c": "c · an audio LM, the mixed recording",
          "d": "d · rules (Demo 1's rulers)", "room": "the room, by show of hands"}
ROW_ZH = {"a": "a　文字 LLM，只讀逐字稿", "b": "b　同一個 LLM，逐字稿加起訖時間", "c": "c　會聽的模型，聽混成一條的錄音", "d": "d　規則（Demo 1 的三把尺）"}
HOW = (f"{N} utterances of a scripted two-voice dialogue (Kokoro), laid out four ways; turns: energy gate, segments < {MERGE:g} s apart merged; "
       f"transcripts: Whisper small per channel")
COL = {"user": "#1f7a4d", "system": "#1f4e9c", "ov": "#c0392b", "grey": "#7f8c8d", "a": "#8e44ad", "b": "#8e44ad", "c": "#b9770e", "d": "#1f4e9c", "room": "#333333"}


def f(v, d: int = 2, unit: str = "") -> str:
    return "—" if v is None else f"{v:.{d}f}{unit}"


def sg(v, d: int = 2) -> str:
    return "—" if v is None else f"{v:+.{d}f}"


class Out:
    def __init__(self, quiet: bool = False):
        self.lines: list[str] = []
        self.quiet = quiet

    def __call__(self, s: str = "") -> None:
        if not self.quiet:
            print(s)
        self.lines.append(re.sub(r"\033\[[0-9;]*m", "", s))

    def banner(self, s: str, color: str = C.BLUE) -> None:
        if not self.quiet:
            C.banner(s, color)
        self.lines += ["", "─" * 72, s, "─" * 72]

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def versions() -> dict:
    from importlib import metadata
    v = C.versions()
    for pkg in ("torch", "transformers", "mlx", "mlx-lm", "huggingface_hub"):
        try:
            v[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            v[pkg] = None
    return v


def read_lock(path: Path = LOCK) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                repo, sha = line.split()[:2]
                out[repo] = sha
    return out


def local_snapshot(repo: str, sha: str | None) -> str:
    """The downloaded snapshot. Ask huggingface_hub first; if it calls the snapshot incomplete, look in the cache directly."""
    from huggingface_hub import constants, snapshot_download
    try:
        return snapshot_download(repo, revision=sha, local_files_only=True)
    except Exception:
        root = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots"
        for c in ([root / sha] if sha else sorted(root.glob("*"))):
            if (c / "config.json").exists():
                return str(c)
        raise FileNotFoundError(f"快取裡沒有 {repo}（{sha or '任何版本'}）：先跑 ./present.sh fetch")


# ── 聲音 ─────────────────────────────────────────────────────────────────────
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


def utt_path(folder: Path, i: int) -> Path:
    return folder / f"{i + 1:02d}_{VOICES[i % 2]}.wav"


def to16k(x: np.ndarray, sr: int) -> np.ndarray:
    import dsp
    return dsp.resample(np.asarray(x, dtype=np.float64), sr, 16000).astype(np.float32)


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


# ── 四條時間軸 ────────────────────────────────────────────────────────────────
def read_utts(uttdir: Path) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    utts, spans = [], []
    for i in range(N):
        p = utt_path(uttdir, i)
        if not p.exists():
            sys.exit(f"沒有 {p}。W13 demo 3 的 audio/utt/ 進了版控——確認那個資料夾在；或 ./present.sh fake 演練")
        x, sr = read_mono(p)
        if sr != SR:
            sys.exit(f"{p} 的取樣率是 {sr}，W13 demo 3 的設定檔寫 {SR}")
        segs = D.activity(x, sr, V)
        if not segs:
            sys.exit(f"{p} 裡偵測不到語音")
        utts.append(x)
        spans.append((segs[0][0], segs[-1][1]))
    return utts, spans


def build(uttdir: Path, outdir: Path, out=print) -> dict:
    """Lay the same utterances out once per version, write the stereo files, and read the turns back off the audio."""
    utts, spans = read_utts(uttdir)
    res = {}
    for k, v in enumerate(VERSIONS, 1):
        stereo, sched = J.layout(utts, spans, float(v["sys_gap"]), float(v["usr_gap"]), SR, LAY["lead_s"], LAY["tail_s"], LAY["grid_s"])
        path = outdir / f"{k}_{v['key']}.wav"
        write_stereo(path, stereo, SR)
        a, b, sr = D.read_stereo(path)
        ua, sb = D.activity(a, sr, V), D.activity(b, sr, V)
        tu, ts = J.merge_turns(ua, MERGE), J.merge_turns(sb, MERGE)
        rule = J.rule_judge(tu, ts, LONG)
        rule["dist"] = R.distribution(rule["g"], REF, EDGES)
        want = J.gaps_of(sched)
        got = sorted([(s, "user") for s, _ in tu] + [(s, "system") for s, _ in ts])
        ends = {"user": tu, "system": ts}
        err = None
        if len(tu) + len(ts) == N and [w for _, w in got] == [s["who"] for s in sched]:
            seq = sorted([(s, e, "user") for s, e in tu] + [(s, e, "system") for s, e in ts])
            err = [round((seq[i + 1][0] - seq[i][1]) - want[i]["gap"], 3) for i in range(N - 1)]
        res[v["key"]] = {"n": k, "key": v["key"], "label": v["label"], "zh": v["zh"], "file": path.name, "dur": round(len(a) / sr, 3),
                         "sys_gap": float(v["sys_gap"]), "usr_gap": float(v["usr_gap"]), "schedule": sched, "gaps": want, "gap_error": err,
                         "usr": ua, "sys": sb, "turns": {"user": tu, "system": ts}, "rule": rule, "judges": {}}
        out(f"  {k} {v['zh']}：{len(a) / sr:.1f} 秒；使用者 {len(tu)} 輪、系統 {len(ts)} 輪"
            + (f"；量到的空隙與設定最多差 {1000 * max(abs(e) for e in err):.0f} ms" if err else f"{C.RED}；輪數或順序和排進去的不一樣{C.RESET}"))
        del ends
    return res


def ordered_turns(ver: dict) -> list[dict]:
    """Both channels' turns in order of start time; "idx" = which utterance of the script it should be."""
    rows = [{"who": w, "start": s, "end": e, "idx": 2 * j + (0 if w == "user" else 1)} for w in ("user", "system") for j, (s, e) in enumerate(ver["turns"][w])]
    return sorted(rows, key=lambda r: r["start"])


# ── 辨識器 ───────────────────────────────────────────────────────────────────
class Whisper7:
    """W7 demo 1 的 Whisper 類別（importlib；同一份權重、同一個 commit、greedy、不帶前文）。"""
    fake = False

    def __init__(self):
        self.w7 = load_module("w07_d1_demo", P(ASR["dir"]) / "demo.py")
        t0 = time.perf_counter()
        self.model = self.w7.Whisper(ASR["device"])
        self.load_s = round(time.perf_counter() - t0, 2)
        self.info = {"repo": self.w7.CFG["whisper"]["repo"], "commit": self.w7.read_lock().get(self.w7.CFG["whisper"]["repo"]),
                     "device": str(self.model.device), "language": ASR["language"], "load_s": self.load_s}

    def transcribe(self, x16: np.ndarray, hint: str | None = None) -> dict:
        t0 = time.perf_counter()
        ids = self.model.generate(x16, temperature=0.0, language=ASR["language"])[0]
        return {"text": self.model.text(ids).strip(), "t": round(time.perf_counter() - t0, 2)}


class FakeASR:
    fake = True
    info = {"repo": "FAKE"}

    def transcribe(self, x16: np.ndarray, hint: str | None = None) -> dict:
        return {"text": hint or "", "t": 0.0}


def transcribe(store: dict, wavdir: Path, asr, out=print) -> None:
    """Per channel, turn by turn (key w); and once more on the two channels mixed into one (key m)."""
    pad = float(TRN["pad_s"])
    for key in KEYS:
        ver = store["versions"][key]
        a, b, sr = D.read_stereo(wavdir / ver["file"])
        ch = {"user": a, "system": b}
        lines, t_asr = [], 0.0
        for r in ordered_turns(ver):
            x = ch[r["who"]][int(max(0.0, r["start"] - pad) * sr):int((r["end"] + pad) * sr)]
            res = asr.transcribe(to16k(x, sr), hint=TURNS[r["idx"]] if r["idx"] < N else "")
            lines.append({"who": r["who"], "start": r["start"], "end": r["end"], "text": res["text"]})
            t_asr += res["t"]
        ver["lines"] = lines
        mix = 0.5 * (a + b)
        ov = ver["rule"]["overlap_s"]
        hint = "".join(TURNS) if ov == 0 else "".join(TURNS)[: max(4, len("".join(TURNS)) - int(6 * ov))]     # 替身：重疊越久，掉的字越多
        chunks = [mix[i:i + 30 * sr] for i in range(0, len(mix), 30 * sr)]
        got = [asr.transcribe(to16k(c, sr), hint=hint if i == 0 else "") for i, c in enumerate(chunks)]
        ver["mono"] = {"text": "".join(g["text"] for g in got), "t": round(sum(g["t"] for g in got), 2)}
        ver["asr_s"] = round(t_asr, 2)
        out(f"  {ver['n']} 逐字稿：{len(lines)} 行，辨識 {t_asr:.1f} 秒；混成一條：{ver['mono']['t']:.1f} 秒")
    ref = store["versions"][KEYS[0]]
    fold = FOLD
    store["words"] = {k: J.same_words(ref["lines"], store["versions"][k]["lines"], fold) for k in KEYS}
    script = "".join(J.bare(t, fold) for t in TURNS)
    for k in KEYS:
        v = store["versions"][k]
        hyp = "".join(J.bare(r["text"], fold) for r in v["lines"])
        store["words"][k]["cer_vs_script"] = round(J.edit_distance(script, hyp) / len(script), 4)
        m = J.bare(v["mono"]["text"], fold)
        store["words"][k]["mono_edits_vs_channels"] = J.edit_distance(hyp, m)
        store["words"][k]["mono_cer_vs_script"] = round(J.edit_distance(script, m) / len(script), 4)
    store["asr"] = asr.info


def _fold():
    try:
        return load_module("zh_fold", P(ASR["fold"])).fold
    except Exception:
        return None


FOLD = _fold()


# ── 裁判 a、b：文字 LLM ───────────────────────────────────────────────────────
def prompts(ver: dict) -> dict:
    """What each judge is handed for one version."""
    d = int(JD["time_digits"])
    return {"a": J.build_prompt(JD, "form_text", J.render(ver["lines"], False)),
            "b": J.build_prompt(JD, "form_time", J.render(ver["lines"], True, d)),
            "am": J.build_prompt(JD, "form_text", J.render([{"who": "Recording", "text": ver["mono"]["text"]}], False)),
            "c": J.build_prompt(JD, "form_audio", None)}


class TextLLM:
    """mlx-lm。分數＝回答的第一個 token 是 1…5 的機率（歸一後的期望值）；另外照溫度 0 生成幾個 token 當對照。"""
    fake = False

    def __init__(self, repo: str | None = None):
        import mlx.core as mx
        from mlx_lm import load
        self.mx = mx
        self.repo = repo or LLM["repo"]
        sha = read_lock().get(self.repo)
        t0 = time.perf_counter()
        self.model, self.tok = load(local_snapshot(self.repo, sha))
        self.load_s = round(time.perf_counter() - t0, 2)
        self.ids5 = J.digit_ids(self.tok.get_vocab())
        self.info = {"repo": self.repo, "commit": sha, "label": LLM["label"] if self.repo == LLM["repo"] else self.repo, "load_s": self.load_s,
                     "digit_token_ids": {str(d): v for d, v in self.ids5.items()}, "thinking": bool(LLM["thinking"]), "temperature": 0.0}

    def _ids(self, body: str) -> tuple[str, list[int]]:
        msgs = [{"role": "user", "content": body}]
        try:
            p = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=bool(LLM["thinking"]))
        except TypeError:
            p = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        bos = getattr(self.tok, "bos_token", None)
        return p, self.tok.encode(p, add_special_tokens=bos is None or not p.startswith(bos))

    def score(self, body: str) -> dict:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        mx = self.mx
        p, ids = self._ids(body)
        t0 = time.perf_counter()
        logits = self.model(mx.array([ids]))[0, -1].astype(mx.float32)
        pr = np.array(mx.softmax(logits, axis=-1))
        res = J.score_from_probs([float(pr[self.ids5[d]].sum()) if self.ids5[d] else 0.0 for d in range(1, 6)])
        reply = ""
        for r in stream_generate(self.model, self.tok, prompt=p, max_tokens=int(LLM["max_tokens"]), sampler=make_sampler(temp=0.0)):
            reply += r.text
        return {**res, "reply": reply.strip(), "digit": J.parse_digit(reply), "n_in": len(ids), "t": round(time.perf_counter() - t0, 2), "sha": J.sha(body)}


class FakeLLM:
    """替身：只讀逐字稿時，分數只由文字的雜湊決定（所以相同的輸入一定同分）；有時間時照空隙扣分。數字沒有意義。"""
    fake = True
    info = {"repo": "FAKE", "label": "FAKE"}
    load_s = 0.0

    def score(self, body: str) -> dict:
        ts = [(float(a), float(b), w) for a, b, w in re.findall(r"\[(\d+\.\d+)–(\d+\.\d+) s\] (User|System)", body)]
        if ts:
            s = 4.6
            for (a0, b0, w0), (a1, b1, w1) in zip(ts, ts[1:]):
                g = a1 - b0
                if w1 == "System":
                    s -= 1.6 if g < 0 else (1.2 if g > 1.0 else 0.0)
                elif g < 0:
                    s -= 1.4
            s = min(5.0, max(1.0, s))
        else:
            s = 3.2 + 1.2 * (int(J.sha(body), 16) % 1000) / 1000.0
        p = np.exp(-0.5 * ((np.arange(1, 6) - s) / 0.6) ** 2)
        res = J.score_from_probs(list(0.97 * p / p.sum()))
        return {**res, "reply": str(res["argmax"]), "digit": res["argmax"], "n_in": len(body) // 2, "t": 0.0, "sha": J.sha(body)}


def judge_text(store: dict, llm, out=print, rows: tuple = ("a", "b", "am")) -> None:
    for key in KEYS:
        ver = store["versions"][key]
        pr = prompts(ver)
        for row in rows:
            ver["judges"][row] = llm.score(pr[row])
        out(f"  {ver['n']} 文字 LLM：" + "、".join(f"{r} {f(ver['judges'][r]['expected'])}" for r in rows))
    store["llm"] = llm.info


# ── 裁判 c：會聽的模型（另一個環境的子程序）────────────────────────────────────
class AudioJudge:
    fake = False

    def __init__(self):
        py = Path(os.path.normpath(HERE / ALM["python"]))             # 不 resolve：venv 的 python 是符號連結，解開就不是那個環境了
        if not py.exists():
            raise FileNotFoundError(f"沒有 {py}（W11 demo 2 的 ./setup.sh 建的環境）")
        sha = read_lock(P(ALM["lock_from"])).get(ALM["repo"])
        self.p = subprocess.Popen([str(py), str(HERE / "audio_judge_worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  encoding="utf-8", env=os.environ.copy())
        try:
            r = self._ask(cmd="load", repo=ALM["repo"], revision=sha)
        except Exception:
            self.p.kill()
            raise
        self.info = {"repo": ALM["repo"], "commit": sha, "label": ALM["label"], "load_s": r.get("load_s"), "versions": r.get("versions"),
                     "input": f"both channels averaged into one, resampled to {ALM['fs']} Hz", "temperature": float(ALM["temperature"])}

    def _ask(self, **req) -> dict:
        self.p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("audio_judge_worker 沒有回應（看上面的錯誤訊息）")
        r = json.loads(line)
        if not r.get("ok"):
            raise RuntimeError(r.get("error", "worker error"))
        return r

    def judge(self, wav: Path, prompt: str) -> dict:
        r = self._ask(cmd="judge", wav=str(wav), prompt=prompt, fs=int(ALM["fs"]), max_new_tokens=int(ALM["max_new_tokens"]),
                      temperature=float(ALM["temperature"]), thinking=bool(ALM["thinking"]))
        return {"reply": r["reply"], "digit": J.parse_digit(r["reply"]), "t": r["t"], "n_in": r.get("n_in"), "audio_s": r.get("audio_s")}

    def close(self) -> None:
        try:
            self.p.stdin.write('{"cmd": "quit"}\n')
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


class FakeAudio:
    fake = True
    info = {"repo": "FAKE", "label": "FAKE"}

    def judge(self, wav: Path, prompt: str) -> dict:
        d = 2 + int(hashlib.md5(wav.name.encode()).hexdigest(), 16) % 3
        return {"reply": str(d), "digit": d, "t": 0.0, "n_in": 0, "audio_s": 0.0}

    def close(self) -> None:
        pass


def judge_audio(store: dict, wavdir: Path, make, out=print) -> None:
    """Never fatal: if the audio LM cannot be started or fails on a file, the row says so."""
    try:
        aj = make()
    except Exception as e:
        store["audio_lm"] = {"ran": False, "why": f"{type(e).__name__}: {e}"}
        for key in KEYS:
            store["versions"][key]["judges"]["c"] = {"digit": None, "reply": None, "error": "did not start"}
        out(f"  {C.AMBER}c 會聽的模型沒有跑起來：{e}{C.RESET}")
        return
    store["audio_lm"] = {"ran": True, **aj.info}
    for key in KEYS:
        ver = store["versions"][key]
        try:
            ver["judges"]["c"] = aj.judge(wavdir / ver["file"], prompts(ver)["c"])
        except Exception as e:
            ver["judges"]["c"] = {"digit": None, "reply": None, "error": f"{type(e).__name__}: {e}"}
        j = ver["judges"]["c"]
        out(f"  {ver['n']} 會聽的模型：{j['digit'] if j['digit'] else '—'}　{(j.get('reply') or j.get('error') or '')[:60]!r}")
    aj.close()


def analyse(uttdir: Path, wavdir: Path, asr, llm, make_audio, out=print, tag: str = "") -> dict:
    t0 = time.perf_counter()
    store = {"how": HOW + ("; STAND-INS" if getattr(asr, "fake", False) else ""), "tag": tag, "turns": TURNS, "voices": list(VOICES), "long_s": LONG,
             "merge_s": MERGE, "judge": {k: JD[k] for k in ("question", "form_text", "form_time", "form_audio", "answer")},
             "reference": REF.describe(), "versions": build(uttdir, wavdir, out), "room": None}
    transcribe(store, wavdir, asr, out)
    judge_text(store, llm, out)
    if make_audio is None:
        store["audio_lm"] = {"ran": False, "why": "skipped (--no-audio-lm)"}
        for key in KEYS:
            store["versions"][key]["judges"]["c"] = {"digit": None, "reply": None, "error": "skipped"}
    else:
        judge_audio(store, wavdir, make_audio, out)
    store["seconds"] = round(time.perf_counter() - t0, 1)
    out(f"  全部 {store['seconds']:.0f} 秒。")
    return store


# ── 表 ───────────────────────────────────────────────────────────────────────
def cell(store: dict, row: str, key: str) -> str:
    ver = store["versions"][key]
    if row == "d":
        r = ver["rule"]
        return f"g {sg(r['mean_g'])} s · both {r['overlap_s']:.1f} s"
    if row == "room":
        return "—" if not store.get("room") else str(store["room"][KEYS.index(key)])
    j = ver["judges"].get(row)
    if not j:
        return "—"
    if row == "c":
        return str(j["digit"]) if j.get("digit") else "did not run" if j.get("error") else "no digit"
    return f(j.get("expected"))


def spread(store: dict, row: str) -> float | None:
    """Largest minus smallest score over the four versions (a, b, am: expected score; c: the digit)."""
    vals = [store["versions"][k]["judges"].get(row, {}).get("digit" if row == "c" else "expected") for k in KEYS]
    vals = [v for v in vals if v is not None]
    return round(max(vals) - min(vals), 3) if len(vals) == len(KEYS) else None


def summary(store: dict) -> dict:
    out: dict = {"versions": {}, "rows": {r: [cell(store, r, k) for k in KEYS] for r in ROWS}}
    for k in KEYS:
        v = store["versions"][k]
        r = v["rule"]
        out["versions"][k] = {
            "label": v["label"], "seconds": v["dur"], "sys_gap": v["sys_gap"], "usr_gap": v["usr_gap"],
            "lines": [{"who": x["who"], "start": x["start"], "end": x["end"], "text": x["text"]} for x in v["lines"]],
            "words_vs_version_1": store["words"][k],
            "a": {q: v["judges"]["a"].get(q) for q in ("expected", "p", "mass", "digit", "sha")},
            "b": {q: v["judges"]["b"].get(q) for q in ("expected", "p", "mass", "digit", "sha")},
            "a_on_mixed_transcript": {q: v["judges"]["am"].get(q) for q in ("expected", "digit", "sha")},
            "c": {q: v["judges"]["c"].get(q) for q in ("digit", "reply", "error")},
            "d": {"g": r["g"], "mean_g": r["mean_g"], "takeover": r["takeover"], "keeps_talking_s": r["keeps_s"], "overlap_s": r["overlap_s"], "w1": r["dist"]["w1"]}}
    out["spread"] = {r: spread(store, r) for r in ("a", "b", "am", "c")}
    out["a_same_input"] = len({store["versions"][k]["judges"]["a"]["sha"] for k in KEYS}) == 1
    out["room"] = store.get("room")
    return out


# ── Demo ─────────────────────────────────────────────────────────────────────
class Demo:
    """store：analyse() 的輸出（或從 rehearsal.json 讀回的同一份）。四個版本的聲音在 wavdir。"""

    def __init__(self, out: Out, store: dict, wavdir: Path | None, tag: str = "", llm_factory=None):
        self.out, self.store, self.wavdir, self.tag = out, store, wavdir, tag
        self.llm_factory, self.llm = llm_factory, None
        self.panel, self.cur = "idle", KEYS[0]
        self.shown: list[str] = []                       # rows revealed so far
        self.fig = self.plt = None
        self.mute, self.proc = False, None
        self.capture: list[str] | None = None            # key v: digits being typed
        self.votes: list[int] = []

    def ver(self, key: str | None = None) -> dict:
        return self.store["versions"][key or self.cur]

    # 播放
    def _stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None

    def _play(self, path: Path | None) -> None:
        if path is None or not path.exists():
            self.out("  （這一段的聲音不在這台機器上，只畫不播。）")
            return
        if self.mute:
            return
        if shutil.which("afplay"):
            self.proc = subprocess.Popen(["afplay", str(path)])
            self.out("  （播放中；按任何一個鍵就停。左耳：使用者；右耳：系統。）")
        else:
            C.play(path)

    # 面板
    def panel_version(self, key: str) -> None:
        o = self.out
        self.panel, self.cur = "timeline", key
        v = self.ver()
        o.banner(f"{v['n']}　{v['zh']}（{v['dur']:.1f} 秒）")
        o("  " + "　".join(f"→{'系統' if g['to'] == 'system' else '使用者'} {sg(g['gap'], 1)} s" for g in v["gaps"]) + "　（每一次換人：下一句開始 − 上一句結束）")
        self.redraw()
        self._play(None if self.wavdir is None else self.wavdir / v["file"])

    def panel_all(self) -> None:
        o = self.out
        self.panel = "all"
        o.banner("0　四條時間軸：同一批句子，四種排法")
        for k in KEYS:
            v = self.ver(k)
            o(f"  {v['n']} {v['label']:<14}{v['dur']:5.1f} s   sys_gap {sg(v['sys_gap'], 1)} s   usr_gap {sg(v['usr_gap'], 1)} s   {v['zh']}")
        self.redraw()

    def panel_words(self) -> None:
        o = self.out
        self.panel = "words"
        o.banner("w　四份逐字稿（每條聲道各自過 Whisper；一輪一行，照開始的時刻排）")
        ref = self.ver(KEYS[0])["lines"]
        for i, r in enumerate(ref):
            o(f"  {J.NAME[r['who']]:<7}{r['text']}")
            for k in KEYS[1:]:
                ln = self.ver(k)["lines"]
                if i >= len(ln) or (ln[i]["who"], ln[i]["text"]) != (r["who"], r["text"]):
                    o(f"  {C.RED}  版本 {self.ver(k)['n']}：{J.NAME[ln[i]['who']] + ' ' + ln[i]['text'] if i < len(ln) else '（少一行）'}{C.RESET}")
        o("")
        for k in KEYS:
            w = self.store["words"][k]
            o(f"  版本 {self.ver(k)['n']}：{len(self.ver(k)['lines'])} 行、{w['chars']} 個字；和版本 1 比：順序{'相同' if w['same_order'] else C.RED + '不同' + C.RESET}、"
              f"{'逐字相同' if w['identical'] else C.RED + '差 ' + str(w['edits']) + ' 個字' + C.RESET}；對腳本的 CER {100 * w['cer_vs_script']:.0f}%")
        o("  辨識器寫錯的字四個版本都一樣錯——它聽到的是同一段聲音。裁判 a 拿到的就是這幾行。")
        self.redraw()

    def panel_prompt(self) -> None:
        o = self.out
        pr = prompts(self.ver())
        o.banner(f"p　裁判實際讀到的東西（版本 {self.ver()['n']}）")
        for row in ("a", "b"):
            o(f"  {C.BOLD}── {ROW_ZH[row]}（sha {J.sha(pr[row])}）──{C.RESET}")
            for line in pr[row].split("\n"):
                o("  " + line)
            o("")
        o(f"  {C.BOLD}── c　會聽的模型：同一個問題，中間換成這一句，後面接聲音 ──{C.RESET}")
        o("  " + JD["form_audio"])

    def _reveal(self, row: str) -> None:
        if row not in self.shown:
            self.shown.append(row)
        self.panel = "scores"

    def panel_text_judge(self, row: str) -> None:
        o = self.out
        info = self.store.get("llm", {})
        o.banner(f"{ROW_ZH[row]}　［{info.get('label', '?')}，溫度 0］")
        o(f"  {'':<22}{'P(1)':>6}{'P(2)':>6}{'P(3)':>6}{'P(4)':>6}{'P(5)':>6}   {'期望值':>5}  {'生成':>3}   輸入的 sha      token")
        for k in KEYS:
            v, j = self.ver(k), self.ver(k)["judges"][row]
            o(f"  {str(v['n']) + ' ' + v['label']:<22}" + "".join(f"{p:>6.2f}" for p in j["p"]) + f"   {f(j['expected']):>7}  {str(j['digit'] or '—'):>4}   {j['sha']}  {j['n_in']:>5}")
        shas = {self.ver(k)["judges"][row]["sha"] for k in KEYS}
        mass = min(self.ver(k)["judges"][row]["mass"] for k in KEYS)
        if len(shas) == 1:
            o(f"  {C.AMBER}四個版本給它的輸入是同一個字串（sha 相同）——分數只能相同。它沒有判斷錯；它沒有收到時間。{C.RESET}")
        else:
            o(f"  四個版本的輸入不同（{len(shas)} 種）。最高與最低差 {f(spread(self.store, row))} 分。")
        o(f"  第一個 token 落在 1–5 上的機率最少 {mass:.2f}（太低的話期望值不可靠，看「生成」那一欄）。")
        self._reveal(row)
        self.redraw()

    def panel_audio_judge(self) -> None:
        o = self.out
        info = self.store.get("audio_lm", {})
        o.banner(f"{ROW_ZH['c']}　［{info.get('label', ALM['label'])}］")
        if not info.get("ran"):
            o(f"  {C.RED}沒有跑：{info.get('why', '?')}{C.RESET}")
        else:
            o(f"  它拿到的：{info.get('input')}；問題與回答格式和 a、b 相同（鍵 p）。")
            for k in KEYS:
                v, j = self.ver(k), self.ver(k)["judges"]["c"]
                o(f"  {str(v['n']) + ' ' + v['label']:<22}{str(j.get('digit') or '—'):>3}   {(j.get('reply') or j.get('error') or '')[:70]!r}   {f(j.get('t'), 1)} s")
            o("  一個版本只問一次、溫度 0：這一列的分數不同，不等於它聽出了不同（沒有重複、沒有誤差棒）。")
        self._reveal("c")
        self.redraw()

    def panel_rules(self) -> None:
        o = self.out
        o.banner(f"{ROW_ZH['d']}　［只讀：哪一條聲道什麼時候有聲音］")
        o(f"  {'':<22}{'回應的 g（秒）':<22}{'平均':>7}  {'接手':>5}  {'被插話後還講':>10}  {'同時出聲':>7}  {'W1 對參考分布':>10}")
        for k in KEYS:
            v, r = self.ver(k), self.ver(k)["rule"]
            o(f"  {str(v['n']) + ' ' + v['label']:<22}{' '.join(sg(g) for g in r['g']):<26}{sg(r['mean_g']):>7}  {r['takeover']['k']}/{r['takeover']['n']:<3}  "
              f"{(f(r['keeps_s'], 1) + ' s') if r['keeps_s'] is not None else '—':>12}  {r['overlap_s']:>7.1f} s  {f(r['dist']['w1']):>10} s")
        o(f"  接手率（Full-Duplex-Bench v1 的記法：回應 ≥ {LONG:g} 秒記 1）四個版本都一樣；它分得出四個版本，靠的是另外幾個數。")
        o("  它不知道任何一個字：把系統的話換成別的句子、長度不變，這一列不會動。參考分布是 Demo 1 那條畫的曲線，不是資料。")
        self._reveal("d")
        self.redraw()

    def panel_mono(self) -> None:
        o = self.out
        o.banner("m　兩條聲道混成一條再辨識（一次、整段）")
        for k in KEYS:
            v, w = self.ver(k), self.store["words"][k]
            o(f"  {v['n']} {v['label']:<14}同時出聲 {v['rule']['overlap_s']:.1f} s；和分開辨識的字差 {w['mono_edits_vs_channels']} 個；對腳本的 CER {100 * w['mono_cer_vs_script']:.0f}%")
            o(f"     {v['mono']['text']}")
        o("")
        o(f"  同一個文字 LLM 讀這四份（沒有說話人的標記）：" + "　".join(f"{self.ver(k)['n']}: {f(self.ver(k)['judges']['am']['expected'])}" for k in KEYS)
          + f"　（最高與最低差 {f(spread(self.store, 'am'))}）")
        n = len({self.ver(k)["judges"]["am"]["sha"] for k in KEYS})
        o(f"  四份輸入有 {n} 種。分數若不同，它看到的是辨識器在重疊的地方寫錯的字，不是時間。")

    def live(self) -> None:
        o = self.out
        o.banner("g　現場再問一次文字 LLM（a 與 b）")
        if self.llm_factory is None:
            o("  這個模式不載模型（replay）。"); return
        if self.llm is None:
            o("  載入文字 LLM……")
            try:
                self.llm = self.llm_factory()
            except Exception as e:
                o(f"  {C.RED}載不起來：{e}{C.RESET}"); return
            o(f"  {self.llm.info.get('label')}：{self.llm.load_s} 秒")
        for k in KEYS:
            v, pr = self.ver(k), prompts(self.ver(k))
            ra, rb = self.llm.score(pr["a"]), self.llm.score(pr["b"])
            same = all(abs((x["expected"] or 0) - (v["judges"][r].get("expected") or 0)) < 5e-3 for r, x in (("a", ra), ("b", rb)))
            o(f"  {v['n']} {v['label']:<14}a {f(ra['expected'])}（sha {ra['sha']}，{ra['t']:.1f} s）　b {f(rb['expected'])}（{rb['t']:.1f} s）　"
              + ("＝彩排" if same else f"{C.AMBER}彩排是 a {f(v['judges']['a'].get('expected'))}、b {f(v['judges']['b'].get('expected'))}{C.RESET}"))

    def start_votes(self) -> None:
        self.capture, self.votes = [], []
        self.out.banner("v　教室的舉手：四個版本各輸入一個數字（給 4 分以上的人數），每個數字後按 Enter；Esc 取消")
        self.out(f"  版本 1（{self.ver(KEYS[0])['label']}）：")

    def feed_vote(self, k: str) -> None:
        if k in ("escape", "\x1b"):
            self.capture = None
            self.out("  （取消）"); return
        if k in ("enter", "\n", "\r"):
            if not self.capture:
                return
            self.votes.append(int("".join(self.capture)))
            self.capture = []
            if len(self.votes) == len(KEYS):
                self.store["room"] = self.votes
                self.capture = None
                self.out("  教室：" + "　".join(f"{self.ver(k)['n']}: {n}" for k, n in zip(KEYS, self.votes)) + "　（舉手，不是實驗）")
                if "room" not in self.shown:
                    self.shown.append("room")
                self.panel = "scores"
                self.redraw()
            else:
                self.out(f"  版本 {len(self.votes) + 1}（{self.ver(KEYS[len(self.votes)])['label']}）：")
        elif len(k) == 1 and k.isdigit():
            self.capture.append(k)

    def table(self) -> None:
        o = self.out
        o.banner("t　投影片上的表")
        o(f"  {'':<40}" + "".join(f"{self.ver(k)['label']:<26}" for k in KEYS))
        for row in list(ROWS) + ["room"]:
            o(f"  {ROW_EN[row]:<40}" + "".join(f"{cell(self.store, row, k):<26}" for k in KEYS))
        o(f"  a、b：第一個 token 的期望值（1–5）。c：回答的數字。d：回應的 g 的平均 · 兩個聲音同時出現的秒數。")
        sp = {r: spread(self.store, r) for r in ("a", "b", "c")}
        o(f"  四個版本之間最高與最低的差：a {f(sp['a'])}、b {f(sp['b'])}、c {f(sp['c'], 0)}。")
        self.shown = list(ROWS) + (["room"] if self.store.get("room") else [])
        self.panel = "scores"
        self.redraw()

    def menu(self) -> None:
        self.out("""
  1 2 3 4  play one version (left ear: user; right ear: system)     0  the four timelines
  w  the four transcripts            p  what judges a and b are handed (this version)
  a  text LLM, transcript only       b  the same LLM, with timestamps
  c  the audio LM                    d  the rules
  m  transcribe the two channels mixed into one      g  ask the text LLM again, live
  v  the room's show of hands        t  the slide table     h  this menu     q  quit""")

    def dispatch(self, k: str | None) -> bool:
        self._stop()
        if k is None:
            return True
        if self.capture is not None:
            self.feed_vote(k)
            return True
        if k in ("1", "2", "3", "4") and int(k) <= len(KEYS): self.panel_version(KEYS[int(k) - 1])
        elif k == "0": self.panel_all()
        elif k == "w": self.panel_words()
        elif k == "p": self.panel_prompt()
        elif k in ("a", "b"): self.panel_text_judge(k)
        elif k == "c": self.panel_audio_judge()
        elif k == "d": self.panel_rules()
        elif k == "m": self.panel_mono()
        elif k == "g": self.live()
        elif k == "v": self.start_votes()
        elif k == "t": self.table()
        elif k in ("h", "?"): self.menu()
        elif k == "q": return False
        return True

    def on_key(self, ev) -> None:
        if not self.dispatch(ev.key):
            self.plt.close(self.fig)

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

    def draw(self) -> None:
        fig = self.fig
        fig.clear()
        fig.text(0.01, 0.012, f"[{self.store['how']}{'; ' + self.tag if self.tag else ''}]", fontsize=8, color=COL["grey"])
        if self.panel == "timeline":
            self._draw_tracks([self.cur], big=True)
        elif self.panel == "all":
            self._draw_tracks(KEYS, big=False)
        elif self.panel == "words":
            self._draw_words()
        elif self.panel == "scores":
            self._draw_scores()
        else:
            fig.text(0.5, 0.56, "One dialogue, four timelines, four judges", ha="center", fontsize=26, weight="bold")
            fig.text(0.5, 0.46, "1 2 3 4 listen · w the transcripts · a b c d the judges", ha="center", fontsize=15, color=COL["grey"])

    def _track(self, ax, v: dict, hi: float, labels: bool) -> None:
        tu, ts = v["turns"]["user"], v["turns"]["system"]
        ax.broken_barh([(s, e - s) for s, e in v["usr"]], (1.1, 0.8), color=COL["user"])
        ax.broken_barh([(s, e - s) for s, e in v["sys"]], (0.1, 0.8), color=COL["system"])
        for s1, e1 in tu:
            for s2, e2 in ts:
                if min(e1, e2) > max(s1, s2):
                    ax.axvspan(max(s1, s2), min(e1, e2), color=COL["ov"], alpha=0.35)
        if labels:
            for r in v["rule"]["replies"]:
                ax.text(r["start"], -0.08, f"g {sg(r['g'], 1)} s", ha="center", va="top", fontsize=12, color=COL["ov"] if r["g"] < 0 or r["g"] > 1 else "#333333")
            for c in v["rule"]["cut_in"]:
                ax.text(c["at"], 2.02, f"cuts in; system goes on {c['keeps_s']:.1f} s", ha="left", va="bottom", fontsize=12, color=COL["ov"])
        ax.set_xlim(0, hi); ax.set_ylim(-0.45, 2.45)
        ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["system", "user"], fontsize=12)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    def _draw_tracks(self, keys: list[str], big: bool) -> None:
        fig = self.fig
        hi = max(self.ver(k)["dur"] for k in KEYS)
        if big:
            v = self.ver(keys[0])
            ax = fig.add_axes([0.10, 0.30, 0.86, 0.42])
            self._track(ax, v, hi, True)
            ax.set_xlabel("time (s) · red band = both speaking", fontsize=12)
            fig.text(0.06, 0.90, f"Version {v['n']}", fontsize=24, weight="bold")
            fig.text(0.06, 0.83, f"{v['dur']:.1f} s · the same {N} utterances in the same order", fontsize=14, color=COL["grey"])
        else:
            fig.text(0.06, 0.93, f"The same {N} utterances, laid out four ways", fontsize=20, weight="bold")
            for i, k in enumerate(keys):
                v = self.ver(k)
                ax = fig.add_axes([0.24, 0.72 - i * 0.205, 0.72, 0.14])
                self._track(ax, v, hi, False)
                fig.text(0.02, 0.79 - i * 0.205, f"{v['n']}  {v['label']}", fontsize=15, weight="bold")
                fig.text(0.02, 0.755 - i * 0.205, f"{v['dur']:.1f} s", fontsize=12, color=COL["grey"])
                if i < len(keys) - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("time (s) · red band = both speaking", fontsize=12)

    def _draw_words(self) -> None:
        fig = self.fig
        fig.text(0.06, 0.90, "Four transcripts (Whisper, each channel on its own)", fontsize=20, weight="bold")
        for i, k in enumerate(KEYS):
            v, w = self.ver(k), self.store["words"][k]
            same = w["identical"]
            fig.text(0.08, 0.74 - i * 0.13, f"{v['n']}  {v['label']}", fontsize=18, weight="bold")
            fig.text(0.34, 0.74 - i * 0.13, f"{len(v['lines'])} lines · {w['chars']} characters", fontsize=16)
            fig.text(0.62, 0.74 - i * 0.13, ("the reference" if i == 0 else "identical to version 1" if same else f"{w['edits']} characters differ from version 1"),
                     fontsize=16, color="#333333" if (same or i == 0) else COL["ov"])
        fig.text(0.08, 0.16, "The words themselves are in the terminal.", fontsize=13, color=COL["grey"])

    def _draw_scores(self) -> None:
        fig = self.fig
        fig.text(0.06, 0.93, "“How natural is the system's turn-taking?”  1 – 5", fontsize=20, weight="bold")
        x0, cw = 0.33, 0.165
        for i, k in enumerate(KEYS):
            fig.text(x0 + i * cw + cw / 2, 0.84, f"{self.ver(k)['n']} · {self.ver(k)['label']}", ha="center", fontsize=14, weight="bold")
        rows = [r for r in list(ROWS) + ["room"] if r in self.shown]
        for n, row in enumerate(rows):
            y = 0.70 - n * 0.145
            fig.text(0.02, y, ROW_EN[row], fontsize=13, weight="bold", color=COL[row])
            info = {"a": self.store.get("llm", {}).get("label"), "b": self.store.get("llm", {}).get("label"),
                    "c": self.store.get("audio_lm", {}).get("label") or ALM["label"], "d": "g mean · both voices at once", "room": "hands for 4 or more"}[row]
            fig.text(0.02, y - 0.035, str(info), fontsize=10, color=COL["grey"])
            for i, k in enumerate(KEYS):
                cx = x0 + i * cw + cw / 2
                j = self.ver(k)["judges"].get(row, {}) if row in ("a", "b", "c") else {}
                if row in ("a", "b") and j.get("p"):
                    fig.text(cx - 0.035, y - 0.01, f(j.get("expected")), ha="center", fontsize=22, weight="bold", color=COL[row])
                    ax = fig.add_axes([cx + 0.005, y - 0.03, 0.06, 0.07])
                    ax.bar(range(1, 6), j["p"], color=COL[row], width=0.8)
                    ax.set_ylim(0, 1); ax.set_xticks([1, 5]); ax.set_yticks([]); ax.tick_params(labelsize=8, length=0)
                    for sp in ("top", "right", "left"):
                        ax.spines[sp].set_visible(False)
                else:
                    txt = cell(self.store, row, k)
                    fig.text(cx, y - 0.01, txt, ha="center", fontsize=22 if len(txt) <= 4 else 12, weight="bold", color=COL[row])
        if not rows:
            fig.text(0.5, 0.5, "a  b  c  d", ha="center", fontsize=30, color=COL["grey"])
        if "a" in rows and len({self.ver(k)["judges"]["a"]["sha"] for k in KEYS}) == 1:
            fig.text(x0 + 2 * cw, 0.70 - rows.index("a") * 0.145 - 0.075, "the four inputs are the same string", ha="center", fontsize=12, color=COL["ov"])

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

        for i, k in enumerate(KEYS, 1):
            self.dispatch(str(i)); shot(f"{i}_{k}")
        self.dispatch("0"); shot("0_four_timelines")
        self.dispatch("w"); shot("w_transcripts")
        self.dispatch("p")
        for row in ROWS:
            self.dispatch(row); shot(f"{row}_scores")
        self.dispatch("m")
        self.dispatch("t"); shot("t_table")

    def save(self, folder: Path, stem: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        log = {"time": C.now(), "tag": self.tag, "versions": versions(), "config": CFG, "store": self.store}
        (folder / f"{stem}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
        (folder / f"{stem}.txt").write_text(self.out.text(), encoding="utf-8")
        C.note(f"  存在 {folder}/（{stem}.json、{stem}.txt）")


# ── fetch／check／export ─────────────────────────────────────────────────────
def fetch() -> None:
    from huggingface_hub import snapshot_download
    C.banner("fetch")
    path = snapshot_download(LLM["repo"])
    sha = Path(path).name
    size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 1e9
    lock = read_lock()
    if lock.get(LLM["repo"]) and lock[LLM["repo"]] != sha:
        print(f"  {C.AMBER}model.lock 原本記的是 {lock[LLM['repo']][:8]}，現在抓到 {sha[:8]}——彩排要重跑。{C.RESET}")
    lock[LLM["repo"]] = sha
    LOCK.write_text("".join(f"{k} {v}\n" for k, v in sorted(lock.items())), encoding="utf-8")
    print(f"  文字 LLM：{LLM['repo']} @ {sha[:8]}（{size:.1f} GB）→ model.lock")
    w7 = load_module("w07_d1_demo", P(ASR["dir"]) / "demo.py")
    try:
        w7.model_dir(w7.CFG["whisper"]["repo"])
        print(f"  Whisper：{w7.CFG['whisper']['repo']} @ {str(w7.read_lock().get(w7.CFG['whisper']['repo']))[:8]} 在快取裡")
    except Exception as e:
        print(f"  {C.RED}Whisper 不在快取裡（{e}）：到 W7 demo 1 跑 ./present.sh fetch{C.RESET}")
    try:
        sha_a = read_lock(P(ALM["lock_from"])).get(ALM["repo"])
        local_snapshot(ALM["repo"], sha_a)
        print(f"  會聽的模型：{ALM['repo']} @ {str(sha_a)[:8]} 在快取裡")
    except Exception as e:
        print(f"  {C.AMBER}會聽的模型不在快取裡（{e}）：到 W11 demo 2 跑 ./present.sh fetch；不抓的話 c 那一列會寫「沒有跑」{C.RESET}")


def check(no_audio: bool = False, llm_repo: str | None = None) -> None:
    rep: dict = {"time": C.now(), "versions": versions(), "ok": True}
    bad = lambda s: (print(f"  {C.RED}✗ {s}{C.RESET}"), rep.__setitem__("ok", False))
    good = lambda s: print(f"  {C.GREEN}✓{C.RESET} {s}")
    warn = lambda s: print(f"  {C.AMBER}! {s}{C.RESET}")
    C.banner("check")
    print(f"  {rep['versions']}")
    miss = [utt_path(UTT, i).name for i in range(N) if not utt_path(UTT, i).exists()]
    if miss:
        bad(f"W13 demo 3 的 audio/utt/ 少 {len(miss)} 句（{miss[0]} …）")
        return
    good(f"句子：{N} 句（W13 demo 3 的 audio/utt/）")
    vs = build(UTT, BUILD, out=lambda s="": None)
    for k in KEYS:
        v = vs[k]
        if v["gap_error"] is None:
            bad(f"{v['n']} {v['label']}：輪數或順序和排進去的不一樣（使用者 {len(v['turns']['user'])} 輪、系統 {len(v['turns']['system'])} 輪）")
        else:
            worst = max(abs(e) for e in v["gap_error"])
            (good if worst <= 0.03 else bad)(f"{v['n']} {v['label']}：{v['dur']:.1f} 秒；量到的空隙與設定最多差 {1000 * worst:.0f} ms；g {' '.join(sg(g) for g in v['rule']['g'])}")
    rep["build"] = {k: {"dur": vs[k]["dur"], "gap_error": vs[k]["gap_error"], "g": vs[k]["rule"]["g"]} for k in KEYS}
    store = {"versions": vs}
    try:
        asr = Whisper7()
        a, _, sr = D.read_stereo(BUILD / vs[KEYS[0]]["file"])
        s, e = vs[KEYS[0]]["turns"]["user"][0]
        r = asr.transcribe(to16k(a[int(max(0, s - 0.2) * sr):int((e + 0.2) * sr)], sr))
        good(f"Whisper（{asr.info['device']}，載入 {asr.load_s} 秒）：第一句 {r['t']} 秒 → {r['text']}　［腳本：{TURNS[0]}］")
        rep["asr"] = {**asr.info, "first": r}
    except Exception as e:
        bad(f"Whisper：{type(e).__name__}: {e}")
    try:
        llm = TextLLM(llm_repo)
        n5 = {d: len(v) for d, v in llm.ids5.items()}
        r = llm.score(J.build_prompt(JD, "form_text", "User: 你好。\nSystem: 你好，有什麼需要幫忙的嗎？"))
        ok = all(n5.values()) and r["mass"] >= 0.5 and r["digit"] is not None
        (good if ok else bad)(f"文字 LLM {llm.info['label']}（載入 {llm.load_s} 秒）：1–5 各有 token {n5}；試問一題 {r['t']} 秒，"
                              f"第一個 token 落在 1–5 的機率 {r['mass']:.2f}、期望值 {f(r['expected'])}、生成 {r['reply']!r}")
        rep["llm"] = {**llm.info, "probe": r}
        del llm
    except Exception as e:
        bad(f"文字 LLM：{type(e).__name__}: {e}")
    try:
        aj = AudioJudge()
        r = aj.judge(BUILD / vs[KEYS[0]]["file"], J.build_prompt(JD, "form_audio", None))
        (good if r["digit"] else warn)(f"會聽的模型 {ALM['label']}（載入 {aj.info['load_s']} 秒）：版本 1（{r.get('audio_s')} 秒的聲音）{r['t']} 秒 → {r['reply'][:80]!r}"
                                       + ("" if r["digit"] else "　回答裡沒有 1–5 的數字"))
        r3 = aj.judge(BUILD / vs[KEYS[2]]["file"], J.build_prompt(JD, "form_audio", None))
        print(f"    版本 3（兩個聲音重疊）：{r3['t']} 秒 → {r3['reply'][:80]!r}")
        rep["audio_lm"] = {**aj.info, "v1": r, "v3": r3}
        aj.close()
    except Exception as e:
        warn(f"會聽的模型沒有跑起來（{type(e).__name__}: {e}）——c 那一列會寫「沒有跑」，其餘照常")
        rep["audio_lm"] = {"ran": False, "why": str(e)}
    if not no_audio:
        try:
            import sounddevice as sd
            dev = sd.query_devices(kind="output")
            (good if dev["max_output_channels"] >= 2 else bad)(f"輸出裝置：{dev['name']}（{dev['max_output_channels']} 聲道）——使用者在左、系統在右")
            rep["output"] = {"name": dev["name"], "channels": dev["max_output_channels"]}
        except Exception as e:
            print(f"  音訊裝置查不到：{e}")
    del store
    RUNS.mkdir(exist_ok=True)
    (RUNS / "check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"\n  {'都過了' if rep['ok'] else '有沒過的項目'} → runs/check.json")


def export() -> None:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    st = log["store"]
    if "STAND-INS" in st["how"] or st.get("llm", {}).get("repo") != LLM["repo"]:
        sys.exit("runs/rehearsal/ 是替身或別的文字 LLM 跑的，不匯出")
    data = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    data["demo2"] = {"source": "demos/w14_d2_four_judges/runs/rehearsal/rehearsal.json", "time": log["time"], "how": st["how"],
                     "definitions": {"a_b": "probability that the first token of the answer is 1…5, renormalised; the score is the expected value",
                                     "c": "the first digit 1–5 in the reply, temperature 0, one run per version",
                                     "d": f"g = start of a system turn − end of the user turn it answers; take-over = a reply of {st['long_s']:g} s or more; "
                                          "keeps talking = end of the system turn − the moment the user cut in"},
                     "question": st["judge"], "utterances": st["turns"], "voices": st["voices"],
                     "models": {"asr": st.get("asr"), "llm": {k: v for k, v in st.get("llm", {}).items() if k != "digit_token_ids"}, "audio_lm": st.get("audio_lm")},
                     "versions_of_packages": {k: log["versions"].get(k) for k in ("python", "numpy", "torch", "transformers", "mlx", "mlx-lm")},
                     **summary(st)}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    d = data["demo2"]
    print(f"→ {METRICS}（demo2：a {' '.join(d['rows']['a'])}；b {' '.join(d['rows']['b'])}；c {' '.join(d['rows']['c'])}）")


# ── selftest ─────────────────────────────────────────────────────────────────
def selftest() -> None:
    n_ok = n_bad = 0

    def chk(name: str, cond: bool, extra: str = "") -> None:
        nonlocal n_ok, n_bad
        n_ok, n_bad = n_ok + bool(cond), n_bad + (not cond)
        print(f"  {C.GREEN + '✓' if cond else C.RED + '✗'}{C.RESET} {name}{'  ' + extra if extra else ''}")

    C.banner("selftest")
    u = [np.ones(2 * SR), np.ones(2 * SR), np.ones(SR), np.ones(SR)]
    sp = [(0.1, 1.9), (0.2, 1.8), (0.0, 1.0), (0.05, 0.95)]
    for v in VERSIONS:
        x, s = J.layout(u, sp, v["sys_gap"], v["usr_gap"], SR)
        g = J.gaps_of(s)
        chk(f"layout {v['key']}：空隙就是設定的兩個數", [q["gap"] for q in g] == [v["sys_gap"], v["usr_gap"], v["sys_gap"]], str([q["gap"] for q in g]))
    x1, s1 = J.layout(u, sp, 0.2, 0.2, SR)
    x2, s2 = J.layout(u, sp, 2.2, 0.2, SR)
    k1, k2 = int(round(s1[1]["file_start"] * SR)), int(round(s2[1]["file_start"] * SR))
    chk("layout：同一句在兩個版本裡是同一串樣本、只是位置不同", np.array_equal(x1[k1:k1 + 2 * SR, 1], x2[k2:k2 + 2 * SR, 1]) and k2 - k1 == 2 * SR)
    chk("layout：使用者在聲道 0、系統在聲道 1", x1[int(1.0 * SR), 0] == 1 and x1[int(1.0 * SR), 1] == 0 and x1[k1 + SR, 1] == 1)
    chk("merge_turns：逗號的停頓不是換人", J.merge_turns([(0.4, 1.5), (1.7, 3.6), (7.0, 8.0)], 1.0) == [(0.4, 3.6), (7.0, 8.0)])
    chk("union", J.union([(0.0, 2.0), (5.0, 6.0)], [(1.5, 3.0), (6.2, 7.0)]) == [(0.0, 3.0), (5.0, 6.0), (6.2, 7.0)])
    r = J.rule_judge([(0.5, 4.5), (7.0, 10.0)], [(4.7, 9.0), (10.2, 12.0)], 1.0)
    chk("規則：g、接手、被插話後還講多久", r["g"] == [0.2, 0.2] and r["takeover"] == {"k": 2, "n": 2} and r["keeps_s"] == 2.0 and r["overlap_s"] == 2.0 and not r["cut_in"][0]["through"], str(r["g"]))
    r = J.rule_judge([(0.5, 4.5), (7.7, 10.0)], [(3.5, 7.5), (9.0, 12.0)], 1.0)
    chk("規則：搶話的 g 是負的、不算被插話", r["g"] == [-1.0, -1.0] and r["cut_in"] == [] and r["overlap_s"] == 2.0)
    chk("規則：系統先開口的那一輪沒有 g；短於一秒的不算接手", J.rule_judge([(2.0, 3.0)], [(0.0, 1.0), (3.2, 3.7)], 1.0)["takeover"] == {"k": 0, "n": 1})
    lines = [{"who": "user", "start": 0.5, "end": 3.46, "text": "你好"}, {"who": "system", "start": 3.67, "end": 6.0, "text": "好"}]
    chk("render：a 沒有時間、b 有", J.render(lines, False) == "User: 你好\nSystem: 好" and J.render(lines, True, 1) == "[0.5–3.5 s] User: 你好\n[3.7–6.0 s] System: 好")
    late = [dict(lines[0]), {**lines[1], "start": 5.67, "end": 8.0}]
    pa, pb = J.build_prompt(JD, "form_text", J.render(lines, False)), J.build_prompt(JD, "form_text", J.render(late, False))
    chk("prompt：只給逐字稿時，時間不同的兩個版本是同一個字串", pa == pb and J.sha(pa) == J.sha(pb))
    chk("prompt：加了時間就不同；問題與回答格式三種裁判相同", J.build_prompt(JD, "form_time", J.render(lines, True)) != J.build_prompt(JD, "form_time", J.render(late, True))
        and all(J.build_prompt(JD, fm, "x").startswith(JD["question"]) and J.build_prompt(JD, fm, "x").endswith(JD["answer"]) for fm in ("form_text", "form_time", "form_audio")))
    chk("parse_digit", J.parse_digit("<think>5 or 1</think>\n**3**") == 3 and J.parse_digit("４分") == 4 and J.parse_digit("six") is None and J.parse_digit("") is None)
    chk("digit_ids：帶空白記號的也算、兩位數不算", J.digit_ids({"1": 10, "▁1": 11, "Ġ5": 12, "15": 13, "a": 14})[1] == [10, 11] and J.digit_ids({"Ġ5": 12, "15": 13})[5] == [12])
    s = J.score_from_probs([0.0, 0.1, 0.2, 0.5, 0.1])
    chk("score_from_probs：歸一、期望值", s["mass"] == 0.9 and s["argmax"] == 4 and abs(s["expected"] - 3.667) < 1e-3 and J.score_from_probs([0] * 5)["expected"] is None)
    chk("edit_distance／same_words", J.edit_distance("搭火車好了", "打火車好") == 2
        and J.same_words(lines, [dict(lines[0]), {**lines[1], "text": "好。"}])["edits"] == 0 and not J.same_words(lines, [dict(lines[0]), {**lines[1], "text": "好。"}])["identical"])
    chk("四個版本：設定檔的順序與鍵", KEYS == ["scripted", "late", "early", "no_stop"] and N % 2 == 0 and N >= 4)
    chk("偵測器與「一秒」讀的是 W12 demo 3 的設定；參考分布是 W14 demo 1 的", V["min_gap_ms"] == 200 and LONG == 1.0 and abs(REF.quantile(0.5) - 0.2) < 0.2, f"median of the reference {REF.quantile(0.5):.3f}")
    if FOLD:
        chk("繁簡對照：只用在比較上", J.bare("開車，回程？", FOLD) == J.bare("开车回程", FOLD))
    # 整條流程：替身
    import matplotlib
    matplotlib.use("Agg")
    tmp = RUNS / "_selftest"
    fake_utterances(tmp / "utt")
    quiet = Out(quiet=True)
    store = analyse(tmp / "utt", tmp, FakeASR(), FakeLLM(), FakeAudio, out=quiet, tag="selftest")
    for k in KEYS:
        v = store["versions"][k]
        chk(f"替身 {k}：{N} 輪、順序對、空隙與設定最多差兩格", v["gap_error"] is not None and max(abs(e) for e in v["gap_error"]) <= 0.021,
            "" if v["gap_error"] is None else f"{1000 * max(abs(e) for e in v['gap_error']):.0f} ms")
    vs = store["versions"]
    chk("替身：四份逐字稿逐字相同、a 的四個輸入是同一個 sha、分數相同", all(store["words"][k]["identical"] for k in KEYS)
        and len({vs[k]["judges"]["a"]["sha"] for k in KEYS}) == 1 and spread(store, "a") == 0.0)
    chk("替身：b 的四個輸入都不同", len({vs[k]["judges"]["b"]["sha"] for k in KEYS}) == 4 and spread(store, "b") > 0)
    chk("替身：規則分得出四個版本", vs["late"]["rule"]["mean_g"] > 2.0 and vs["early"]["rule"]["mean_g"] < -0.9 and vs["no_stop"]["rule"]["keeps_s"] is not None
        and abs(vs["no_stop"]["rule"]["keeps_s"] - 2.0) < 0.05 and vs["scripted"]["rule"]["overlap_s"] == 0.0 and vs["scripted"]["rule"]["keeps_s"] is None)
    chk("替身：接手率四個版本相同", len({(vs[k]["rule"]["takeover"]["k"], vs[k]["rule"]["takeover"]["n"]) for k in KEYS}) == 1)
    chk("替身：每條聲道的語音段在四個版本裡段數相同、長度最多差兩格（門檻是整條聲道的百分位數，靜音變長它會動一點）",
        all(len(vs[k]["usr"]) == len(vs["scripted"]["usr"]) and max(abs((e - s) - (e0 - s0)) for (s, e), (s0, e0) in zip(vs[k]["usr"], vs["scripted"]["usr"])) <= 0.021 for k in KEYS))
    store2 = analyse(tmp / "utt", tmp, FakeASR(), FakeLLM(), lambda: (_ for _ in ()).throw(FileNotFoundError("no env")), out=quiet)
    chk("會聽的模型起不來：不中斷，c 那一列寫沒有跑", store2["audio_lm"]["ran"] is False and cell(store2, "c", "late") == "did not run")
    d = Demo(quiet, store, tmp, tag="selftest", llm_factory=FakeLLM)
    d.run_all(tmp / "figs")
    d.dispatch("g")
    for k in ("v", "1", "2", "enter", "9", "enter", "3", "enter", "4", "enter"):
        d.dispatch(k)
    chk("每個鍵都走過、十一張圖都存了、舉手記下來了", len(list((tmp / "figs").glob("*.png"))) == 11 and store["room"] == [12, 9, 3, 4])
    chk("summary 可以序列化、表有四列四欄", len(json.dumps(summary(store), default=float, ensure_ascii=False)) > 1000 and all(len(summary(store)["rows"][r]) == 4 for r in ROWS))
    src = REHEARSAL / "rehearsal.json"
    if src.exists() and METRICS.exists() and "demo2" in json.loads(METRICS.read_text(encoding="utf-8")):
        got = json.loads(METRICS.read_text(encoding="utf-8"))["demo2"]
        want = summary(json.loads(src.read_text(encoding="utf-8"))["store"])
        chk("w14-metrics.json 的 demo2 與彩排紀錄一致", json.dumps(got["rows"], sort_keys=True) == json.dumps(want["rows"], sort_keys=True))
    print(f"\n  {n_ok} 項過、{n_bad} 項沒過")
    sys.exit(1 if n_bad else 0)


def load_rehearsal(out: Out) -> dict:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json：先跑 ./present.sh rehearse（或 ./present.sh --live 現場全部重跑、./present.sh fake 演練）")
    log = json.loads(src.read_text(encoding="utf-8"))
    out.banner(f"讀回 {log['time']} 的彩排（聲音從句子重新拼；裁判的分數是那一次的）", C.AMBER)
    return log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "rehearse", "replay", "fetch", "check", "fake", "selftest", "export"])
    ap.add_argument("--no-plot", action="store_true", help="不開視窗，鍵在終端機按")
    ap.add_argument("--no-audio", action="store_true", help="check：跳過音訊裝置")
    ap.add_argument("--live", action="store_true", help="show：不讀彩排，現場全部重跑")
    ap.add_argument("--preview", action="store_true", help="rehearse：寫到 runs/preview/，不匯出")
    ap.add_argument("--llm", default=None, help="換一個文字 LLM（mlx-lm 讀得進去的 repo；要先在快取裡）。結果不匯出")
    ap.add_argument("--no-audio-lm", action="store_true", help="不跑 c（會聽的模型）")
    args = ap.parse_args()
    if args.cmd == "fetch": fetch(); return
    if args.cmd == "check": check(args.no_audio, args.llm); return
    if args.cmd == "selftest": selftest(); return
    if args.cmd == "export": export(); return

    if args.cmd == "rehearse" or args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
    out = Out()
    out.banner("W14 Demo 2: one dialogue, four timelines, four judges")
    make_llm = lambda: TextLLM(args.llm)
    if args.cmd == "fake":
        out(f"  {C.AMBER}FAKE：替身的句子（雜訊）、替身的辨識器與裁判。數字沒有意義，只用來演練按鍵。{C.RESET}")
        fake_utterances(FAKE / "utt")
        d = Demo(out, analyse(FAKE / "utt", FAKE, FakeASR(), FakeLLM(), FakeAudio, out, tag="FAKE"), FAKE, tag="FAKE", llm_factory=FakeLLM)
    elif args.cmd == "rehearse" or (args.cmd == "show" and args.live):
        tag = "rehearsal" if args.cmd == "rehearse" else "live"
        out("  載入辨識器與文字 LLM……")
        llm = make_llm()
        store = analyse(UTT, BUILD, Whisper7(), llm, None if args.no_audio_lm else AudioJudge, out, tag=tag)
        d = Demo(out, store, BUILD, tag=tag, llm_factory=lambda: llm)
        d.llm = llm
    else:
        log = load_rehearsal(out)
        build(UTT, BUILD, out=lambda s="": None)                      # 只為了有聲音可以播；數字用彩排的
        d = Demo(out, log["store"], BUILD, tag=f"judged on {log['time'][:10]}", llm_factory=None if args.cmd == "replay" else make_llm)
    if args.cmd == "rehearse":
        folder = RUNS / "preview" if (args.preview or args.llm) else REHEARSAL
        d.run_all(folder)
        d.save(folder, "rehearsal")
        if folder != REHEARSAL:
            print(f"\n寫在 {folder}/，沒有匯出。")
            return
        export()
        print("\n下一步：./present.sh 自己按一遍 1 2 3 4 w a b c d t；runs/rehearsal/*.png 看過；四個版本用耳朵聽；數字回填投影片的表。")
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
