# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W14 demo 3：同一個系統，延遲的五種報法（投影片 "Before Demo 3"、"Demo 3: how it runs"、"Demo 3 — the same system, five reports"）。

系統是 W1 demo 2 的 cascade（whisper.cpp → 文字 LLM → Kokoro），一輪是：

  喇叭播一句錄好的問題 → 等一段靜音（門檻）→ 辨識 → 語言模型寫到第一句的句末 → 合成那一句的第一段聲音 → 喇叭播出來

整段同時用麥克風錄著。同一批輪次，報五個數字：

  1  紙上的        這個系統自己的文件上寫的每一格，加起來
  2  自報的平均    程式裡的時間戳：辨識開始 → 合成交出第一段聲音
  3  自報的 p50、p95
  4  冷啟動的第一次  模型剛載入之後的第一輪（同一把時間戳）
  5  聽者端        錄音裡：問題的最後一個有聲取樣點 → 回答的第一個有聲取樣點

兩個對照：q 語言模型換成 8 bit 的權重；t 每十輪插一次固定睡一秒的假工具呼叫。

  show       課堂：讀 runs/rehearsal/ 的結果，單鍵操作（都在終端機）。鍵 l 才載模型、現場補跑幾輪
  rehearse   課前：三批都跑（4 bit 有播錄 60 輪、4 bit 加工具 60 輪、8 bit 30 輪），存 runs/rehearsal/（進版控 = 現場的退路），匯出到投影片的 json
             --preview 寫到 runs/preview/、不匯出；--rounds N 每批只跑 N 輪；--no-audio 不播錄；--only main,tool,q8
  replay     現場出狀況時：同 show，但保證不載任何模型（鍵 l 不能用）
  fetch      8 bit 的權重（要網路；二十幾 GB）→ model.lock；確認 4 bit 的、Kokoro 在快取裡
  check      課前體檢：輸入、辨識器、語言模型、合成器、播錄來回延遲（播三次噪音量）→ runs/check.json
  fake       沒有模型、沒有音訊裝置也能演練按鍵：替身（畫面標明；數字沒有意義）
  selftest   不需要模型：算術、在錄音裡找一段聲音、替身的整條流程
  export     runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w14/w14-metrics.json（鍵 demo3）

鍵（順序照投影片講稿的【操作】）：
  1 2 3 4 5  五種報法，一次一個          d  聽者端的等待拆成幾格、最大的一格
  q  4 bit 對 8 bit（再按一次：回答逐題並排）   t  加工具呼叫之後，五種報法各動多少
  l  現場補跑幾輪（第一次按要載模型——那一輪就是冷的）    p  圖（直方圖與拆解）
  s  投影片上的那張表    h  選單    x  離開

數字的定義：
  自報（self）   一輪裡 perf_counter 的差：辨識開始 → 合成的第一段聲音交到程式手上。不含等靜音、不含播放
  聽者端（lis）  同一輪的錄音裡，用已知的波形找出問題與回答各自的位置（GCC-PHAT），
                 問題的最後一個有聲取樣點 → 回答的第一個有聲取樣點。找不準時改用程式數的取樣點，那一輪會標出來
  p50、p95       numpy.percentile（線性內插），不含冷的那一輪
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMOS = HERE.parent
sys.path.insert(0, str(DEMOS))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import dsp  # noqa: E402
import latency as L  # noqa: E402

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
SYS, INP, RND, TOOL, AUD, LLMC, FK = (CFG[k] for k in ("system", "inputs", "rounds", "tool", "audio", "llm", "fake"))
THR = float(CFG["endpoint"]["threshold_ms"])
RUNS = HERE / "runs"
REHEARSAL = RUNS / "rehearsal"
LOCK = HERE / "model.lock"
ASSETS = (DEMOS.parent / "slides" / "assets" / "w14").resolve()
METRICS = ASSETS / "w14-metrics.json"
FS = 16000
DFS = int(AUD["device_fs"])


def P(rel: str) -> Path:
    return (HERE / rel).resolve()


W1 = P(SYS["w1"])
W1CFG = tomllib.loads((W1 / "demo_config.toml").read_text(encoding="utf-8"))
REPO4 = W1CFG["llm"]["mlx_lm_repo"]
PASS_EN = {"main": "4 bit, played and recorded", "tool": "4 bit, a tool call every tenth round", "q8": "8 bit"}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def ms(v, d: int = 0) -> str:
    return "—" if v is None else f"{v:,.{d}f}"


def sgn(v) -> str:
    return "—" if v is None else f"{v:+,.0f}"


class Out:
    def __init__(self, quiet: bool = False):
        self.lines: list[str] = []
        self.quiet = quiet

    def __call__(self, s: str = "") -> None:
        if not self.quiet:
            print(s, flush=True)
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
    for pkg in ("mlx", "mlx-lm", "mlx-audio", "pywhispercpp", "huggingface_hub"):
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


def q8_repo() -> str | None:
    lock = read_lock()
    return next((r for r in LLMC["q8_candidates"] if r in lock), None)


def local_snapshot(repo: str, sha: str | None) -> str:
    """快取裡的那一份。先問 huggingface_hub；它說不完整時直接到快取裡找。"""
    from huggingface_hub import constants, snapshot_download
    try:
        return snapshot_download(repo, revision=sha, local_files_only=True)
    except Exception:
        root = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots"
        for c in ([root / sha] if sha else sorted(root.glob("*"))):
            if (c / "config.json").exists():
                return str(c)
        raise FileNotFoundError(f"快取裡沒有 {repo}（{sha or '任何版本'}）：先跑 ./present.sh fetch")


def folder_gb(path: str) -> float:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 1e9


def mem_gb() -> tuple[float | None, float | None]:
    """MLX 佔用的記憶體（現在、尖峰），GB。這一版的 mlx 沒有這兩個函數就回 None。"""
    try:
        import mlx.core as mx
    except Exception:
        return None, None
    for mod in (mx, getattr(mx, "metal", None)):
        if mod is not None and hasattr(mod, "get_active_memory"):
            try:
                return mod.get_active_memory() / 2**30, mod.get_peak_memory() / 2**30
            except Exception:
                pass
    return None, None


# ── 輸入 ─────────────────────────────────────────────────────────────────────
class Inp:
    def __init__(self, name: str, text: str | None, x16: np.ndarray, x_dev: np.ndarray):
        self.name, self.text = name, text
        self.x16, self.x_dev = x16.astype(np.float32), x_dev.astype(np.float32)
        self.on_s, self.end_s = L.speech_bounds(self.x16, FS)
        self.dur = len(self.x16) / FS

    def info(self) -> dict:
        return {"name": self.name, "text": self.text, "dur_s": round(self.dur, 2), "speech_end_s": round(self.end_s, 2)}


def load_inputs(fake: bool = False) -> list[Inp]:
    if fake:
        rng, out = np.random.default_rng(FK["seed"]), []
        for i, d in enumerate((1.2, 1.6, 2.0, 1.4)):
            n = int(d * FS)
            x = rng.normal(0, 0.2, n) * (0.55 + 0.45 * np.sin(2 * np.pi * 3 * np.arange(n) / FS))
            x = np.concatenate([np.zeros(FS // 10), x, np.zeros(FS // 5)])
            out.append(Inp(f"fake{i + 1}", f"(stand-in question {i + 1})", x, dsp.resample(x, FS, DFS)))
        return out
    out = []
    w1wav = W1 / W1CFG["audio"]["default"]
    if INP["w1_utterance"] and w1wav.exists():
        out.append(Inp("w1", None, C.load_wav(w1wav, FS), C.load_wav(w1wav, DFS)))
    w13 = P(INP["w13"])
    w13cfg = tomllib.loads((w13 / "demo_config.toml").read_text(encoding="utf-8"))
    turns = tomllib.loads((w13 / "dialogue.toml").read_text(encoding="utf-8"))["turns"]
    for i in range(0, len(turns), int(INP["every_other"])):
        p = w13 / "audio" / "utt" / f"{i + 1:02d}_{w13cfg['tts']['voice_a']}.wav"
        if p.exists():
            out.append(Inp(f"w13_{i + 1:02d}", turns[i], C.load_wav(p, FS), C.load_wav(p, DFS)))
    if not out:
        sys.exit(f"沒有輸入：{w13}/audio/utt/ 是空的（W13 demo 3 的句子進了版控，應該在）")
    return out


def paper() -> dict:
    pc = CFG["paper"]
    cells, extra = dict(pc.get("cells", {})), dict(pc.get("extra", {}))
    src = pc.get("source", "")
    if pc.get("from") and not cells:
        p = P(pc["from"])
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))["cells"]
            cells = {"asr": float(c["asr_tail"]["p50"]), "llm_first": float(c["llm_first_token"]["p50"]), "tts": float(c["tts_first_packet"]["p50"])}
            extra = {"endpoint": float(c["endpoint"]["ms"]), "playout buffer": float(c["playout_buffer"]["ms"])}
    return {"cells": cells, "extra": extra, "source": src}


# ── 後端 ─────────────────────────────────────────────────────────────────────
class Piece:
    def __init__(self, text: str, prompt_tokens: int | None = None):
        self.text, self.prompt_tokens = text, prompt_tokens


class MLXLLM:
    """mlx-lm；用法照 W1 demo 2（同一個 chat template、溫度 0、不開 thinking）。"""
    fake = False

    def __init__(self, repo: str, label: str):
        import mlx.core as mx
        from mlx_lm import load
        self.repo, self.label = repo, label
        sha = read_lock().get(repo)
        path = local_snapshot(repo, sha)
        gc.collect()
        try:
            mx.clear_cache()
            mx.reset_peak_memory()
        except Exception:
            pass
        before = mem_gb()[0]
        t0 = time.perf_counter()
        self.model, self.tok = load(path)
        mx.eval(self.model.parameters())
        self.load_s = time.perf_counter() - t0
        after = mem_gb()[0]
        self.info = {"repo": repo, "commit": sha or Path(path).name, "label": label, "load_s": round(self.load_s, 2), "disk_gb": round(folder_gb(path), 2),
                     "mem_gb": None if after is None else round(after - (before or 0.0), 2), "temperature": 0.0, "max_tokens": int(SYS["max_tokens"])}

    def stream(self, user_text: str):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        msgs = [{"role": "system", "content": SYS["system_prompt"]}, {"role": "user", "content": user_text}]
        try:
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for r in stream_generate(self.model, self.tok, prompt, max_tokens=int(SYS["max_tokens"]), sampler=make_sampler(temp=0.0)):
            yield Piece(r.text, getattr(r, "prompt_tokens", None))

    def close(self) -> None:
        self.model = self.tok = None
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass


class Kokoro:
    """mlx-audio 的 Kokoro，設定是 W1 demo 2 的。傳 repo id 加 revision、明講 model_type（W8 demo 2 的作法）。"""
    fake = False

    def __init__(self):
        from mlx_audio.tts.utils import load_model
        c = W1CFG["tts"]
        self.repo, self.voice, self.lang = c["mlx_audio_repo"], c.get("voice", ""), c.get("lang_code", "")
        sha = read_lock(P(CFG["tts"]["lock_from"])).get(self.repo)
        t0 = time.perf_counter()
        try:
            self.model = load_model(self.repo, revision=sha, model_type="kokoro")
        except TypeError:
            self.model = load_model(self.repo)
        self.info = {"repo": self.repo, "commit": sha, "voice": self.voice, "load_s": round(time.perf_counter() - t0, 2)}

    def first_packet(self, text: str) -> tuple[np.ndarray, int]:
        for res in self.model.generate(text=text, voice=self.voice, lang_code=self.lang, verbose=False):
            return np.asarray(res.audio, dtype=np.float32).reshape(-1), int(res.sample_rate)
        return np.zeros(2400, dtype=np.float32), 24000


class FakeASR:
    name, fake = "fake", True

    def __init__(self, rng):
        self.rng = rng

    def transcribe(self, x, fs) -> str:
        time.sleep(FK["asr_ms"] / 1000 * float(self.rng.lognormal(0, 0.08)))
        return f"stand-in transcript ({len(x) / fs:.1f} s of audio)"


class FakeLLM:
    """替身：第一個 token 等一下，之後照固定的速度吐字。8 bit 的替身慢一點、有幾題的回答不同。數字沒有意義。"""
    fake = True
    REPLIES = ("Yes, Saturday works. Shall I look up the trains?", "The train is the safer choice. Which hour?", "Booked in a moment! Anything else?",
               "Most stalls open at dusk. Lunch elsewhere, then?")

    def __init__(self, rng, eight: bool = False):
        self.rng, self.eight = rng, eight
        self.label = LLMC["label_8"] if eight else LLMC["label_4"]
        time.sleep(0.25 if eight else 0.15)
        self.info = {"repo": "STAND-IN", "commit": None, "label": self.label, "load_s": 0.25 if eight else 0.15, "disk_gb": 28.0 if eight else 15.6,
                     "mem_gb": 27.1 if eight else 15.2, "temperature": 0.0, "max_tokens": int(SYS["max_tokens"])}
        self.calls = 0

    def stream(self, user_text: str):
        k = sum(map(ord, user_text)) % len(self.REPLIES)
        reply = self.REPLIES[k]
        if self.eight and k % 2:
            reply = reply.replace("?", " then?")
        slow = 1.6 if self.eight else 1.0
        cold = 6.0 if self.calls == 0 else 1.0
        self.calls += 1
        spike = 4.0 if self.rng.random() < 0.04 else 1.0
        time.sleep(FK["llm_first_ms"] / 1000 * slow * cold * spike * float(self.rng.lognormal(0, 0.1)))
        for w in re.findall(r"\S+\s*", reply):
            yield Piece(w, 30)
            time.sleep(slow / FK["tokens_per_s"])

    def close(self) -> None:
        pass


class FakeTTS:
    fake = True
    info = {"repo": "STAND-IN", "commit": None, "voice": "noise", "load_s": 0.0}

    def __init__(self, rng):
        self.rng = rng

    def first_packet(self, text: str) -> tuple[np.ndarray, int]:
        time.sleep(FK["tts_ms_per_char"] / 1000 * len(text) * float(self.rng.lognormal(0, 0.05)))
        sr, n = 24000, int(0.6 * 24000)
        y = self.rng.normal(0, 0.2, n) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * np.arange(n) / sr))
        return np.concatenate([np.zeros(int(0.02 * sr)), y]).astype(np.float32), sr


class Backends:
    def __init__(self, asr, llm, tts):
        self.asr, self.llm, self.tts = asr, llm, tts


def real_backends(repo: str, label: str, out, keep: Backends | None = None) -> Backends:
    """語言模型最先載（它佔的記憶體才量得乾淨）。keep：沿用已經載好的辨識器與合成器，只換語言模型。"""
    out(f"  載入語言模型 {label}（{repo}）……")
    llm = MLXLLM(repo, label)
    out(f"    {llm.info['load_s']} s；磁碟上 {llm.info['disk_gb']} GB；MLX 記憶體 +{llm.info['mem_gb']} GB")
    if keep is not None:
        return Backends(keep.asr, llm, keep.tts)
    w1 = load_module("w01_d2_demo", W1 / "demo.py")
    t0 = time.perf_counter()
    asr = w1.WhisperCppASR(W1CFG)
    asr.info = {"backend": "whisper.cpp", "model": W1CFG["asr"]["whispercpp_model"], "load_s": round(time.perf_counter() - t0, 2)}
    tts = Kokoro()
    out(f"    辨識器 whisper.cpp {asr.info['model']}（{asr.info['load_s']} s）；合成器 Kokoro {tts.voice}（{tts.info['load_s']} s）")
    return Backends(asr, llm, tts)


def fake_backends(rng, eight: bool = False, keep: Backends | None = None) -> Backends:
    llm = FakeLLM(rng, eight)
    if keep is not None:
        return Backends(keep.asr, llm, keep.tts)
    asr = FakeASR(rng)
    asr.info = {"backend": "STAND-IN", "model": None, "load_s": 0.0}
    return Backends(asr, llm, FakeTTS(rng))


# ── 播與錄 ───────────────────────────────────────────────────────────────────
class Loop:
    """一條同步的播錄串流。play(x) 排進下一個還沒交出去的取樣點，回傳它在輸出串流裡的編號；錄到的都留著。"""
    sim = False

    def __init__(self, delay_frames: int):
        self.delay = int(delay_frames)
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.out_count = self.in_count = self.next_free = 0
        self.sched: list[tuple[int, np.ndarray]] = []
        self.chunks: list[np.ndarray] = []
        self.underruns = 0

    def _fill(self, frames: int) -> np.ndarray:
        """回呼裡叫：這一塊要送出去的取樣點。"""
        out = np.zeros(frames, dtype=np.float32)
        with self.lock:
            a = self.out_count
            for s, x in self.sched:
                lo, hi = max(a, s), min(a + frames, s + len(x))
                if lo < hi:
                    out[lo - a:hi - a] = x[lo - s:hi - s]
            self.out_count = a + frames
        return out

    def _take(self, x: np.ndarray) -> None:
        with self.lock:
            self.chunks.append(np.array(x, dtype=np.float32))
            self.in_count += len(x)

    def play(self, x: np.ndarray) -> int:
        with self.lock:
            s = max(self.out_count, self.next_free)
            self.sched.append((s, np.asarray(x, dtype=np.float32)))
            self.next_free = s + len(x)
            return s

    def wait_in(self, frame: int, timeout_s: float = 60.0) -> None:
        t0 = time.perf_counter()
        while self.in_count < frame:
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError("麥克風的串流沒有在走")
            time.sleep(0.0005)

    def recording(self) -> np.ndarray:
        with self.lock:
            return np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype=np.float32)


class RealLoop(Loop):
    def __init__(self, delay_frames: int):
        super().__init__(delay_frames)
        import sounddevice as sd
        self.sd = sd
        dev_in, dev_out = sd.query_devices(kind="input"), sd.query_devices(kind="output")
        self.ch = 2 if int(dev_out["max_output_channels"]) >= 2 else 1
        self.info = {"input": dev_in["name"], "output": dev_out["name"], "fs": DFS, "block": int(AUD["block"])}
        self.stream = None

    def _cb(self, indata, outdata, frames, tinfo, status) -> None:
        if status and (status.output_underflow or status.input_overflow):
            self.underruns += 1
        self._take(indata[:, 0])
        outdata[:] = self._fill(frames)[:, None]

    def start(self) -> None:
        self.reset()
        self.stream = self.sd.Stream(samplerate=DFS, blocksize=int(AUD["block"]), channels=(1, self.ch), dtype="float32", callback=self._cb, latency="low")
        self.stream.start()
        self.info["stream_latency_ms"] = [round(1000 * v, 1) for v in self.stream.latency]

    def stop(self) -> np.ndarray:
        self.stream.stop()
        self.stream.close()
        self.stream = None
        return self.recording()


class SimLoop(Loop):
    """沒有音訊裝置時的替身：輸出晚 delay 個取樣點、乘一個增益、加一點殘響與噪音之後回到輸入。照真的時間走。"""
    sim = True

    def __init__(self, delay_frames: int, seed: int = 0, pace: bool = True):
        super().__init__(delay_frames)
        self.rng, self.pace = np.random.default_rng(seed), pace
        self.info = {"input": "SIMULATED", "output": "SIMULATED", "fs": DFS, "block": int(AUD["block"])}
        self.thread = None

    def _run(self) -> None:
        block = int(AUD["block"])
        echo = int(0.012 * DFS)
        hist = np.zeros(self.delay + echo + block, dtype=np.float32)
        t0, k = time.perf_counter(), 0
        while not self.halt.is_set():
            out = self._fill(block)
            hist = np.concatenate([hist[block:], out])
            n = len(hist)
            direct = hist[n - block - self.delay:n - self.delay]
            late = hist[n - block - self.delay - echo:n - self.delay - echo]
            self._take(0.3 * direct + 0.1 * late + self.rng.normal(0, 0.003, block).astype(np.float32))
            k += 1
            if self.pace:
                dt = t0 + k * block / DFS - time.perf_counter()
                if dt > 0:
                    time.sleep(dt)

    def start(self) -> None:
        self.reset()
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> np.ndarray:
        self.halt.set()
        self.thread.join()
        return self.recording()


def loop_delay_frames() -> tuple[int, str]:
    p = RUNS / "check.json"
    if p.exists():
        try:
            v = json.loads(p.read_text(encoding="utf-8")).get("loop_ms")
            if v:
                return int(round(v * DFS / 1000)), f"runs/check.json ({v:.1f} ms)"
        except Exception:
            pass
    v = float(AUD["loop_ms_default"])
    return int(round(v * DFS / 1000)), f"demo_config.toml ({v:.1f} ms; W10 Demo 1)"


def make_loop(fake: bool, no_audio: bool, out) -> Loop | None:
    if no_audio:
        return None
    if fake:
        return SimLoop(int(round(FK["loop_ms"] * DFS / 1000)), seed=FK["seed"])
    try:
        d, src = loop_delay_frames()
        lp = RealLoop(d)
        lp.info["loop_delay_from"] = src
        return lp
    except Exception as e:
        out(f"  {C.AMBER}沒有可用的音訊裝置（{type(e).__name__}: {e}）——這一批不播錄，聽者端那一列會是空的。{C.RESET}")
        return None


# ── 一輪 ─────────────────────────────────────────────────────────────────────
class Gen:
    """包住語言模型的串流：數 token、只累計真的在等下一個 token 的時間（中途去做別的事不算）。"""

    def __init__(self, it):
        self.it, self.n, self.active, self.first_dt, self.prompt_tokens = iter(it), 0, 0.0, None, None

    def __iter__(self):
        return self

    def __next__(self) -> Piece:
        t = time.perf_counter()
        r = next(self.it)
        dt = time.perf_counter() - t
        self.active += dt
        self.n += 1
        if self.n == 1:
            self.first_dt = dt
        if r.prompt_tokens is not None:
            self.prompt_tokens = r.prompt_tokens
        return r

    def tps(self) -> float | None:
        rest = self.active - (self.first_dt or 0.0)
        return (self.n - 1) / rest if self.n > 1 and rest > 0 else None


def run_round(i: int, inp: Inp, be: Backends, loop: Loop | None, tool_s: float = 0.0, cold: bool = False, keep_rec: Path | None = None) -> dict:
    t = time.perf_counter
    r: dict = {"i": i, "input": inp.name, "cold": cold, "tool": tool_s > 0}
    if loop is not None:
        loop.start()
        time.sleep(float(AUD["lead_s"]))
        q0 = loop.play(inp.x_dev)
        q_end = q0 + int(round(inp.end_s * DFS))
        loop.wait_in(q_end + loop.delay + int(round(THR * DFS / 1000)))          # 麥克風收到最後一個有聲取樣點之後，再等門檻那麼久
    t0 = t()
    text = be.asr.transcribe(inp.x16.astype(np.float64), FS)
    t_asr = t() - t0
    if tool_s > 0:
        time.sleep(tool_s)
    t_tool = t() - t0
    gen = Gen(be.llm.stream(text))
    buf, t_first, sent = "", None, None
    for piece in gen:
        if t_first is None:
            t_first = t() - t0
        buf += piece.text
        sent = L.first_sentence(buf)
        if sent:
            break
    t_sent = t() - t0
    if t_first is None:
        t_first = t_sent
    sent = sent or buf.strip() or "…"
    y, sr = be.tts.first_packet(sent)
    t_self = t() - t0
    if loop is not None:
        y = y[: int(float(AUD["max_reply_s"]) * sr)]
        y_dev = dsp.resample(y.astype(np.float64), sr, DFS).astype(np.float32)
        r0 = loop.play(y_dev)
    for piece in gen:                                                              # 把回答寫完（已經不在等待的時間裡）
        buf += piece.text
    r.update({"cells": {"asr": 1000 * t_asr, "tool": 1000 * (t_tool - t_asr), "llm_first": 1000 * (t_first - t_tool),
                        "llm_sentence": 1000 * (t_sent - t_first), "tts": 1000 * (t_self - t_sent)},
              "self": 1000 * t_self, "transcript": text, "first_sentence": sent, "reply": buf.strip(),
              "llm": {"gen_tokens": gen.n, "gen_tps": gen.tps(), "prompt_tokens": gen.prompt_tokens}, "mem_peak_gb": mem_gb()[1], "lis": None})
    if loop is not None:
        loop.wait_in(r0 + len(y_dev) + loop.delay + int(float(AUD["tail_s"]) * DFS))
        rec = loop.stop()
        rec16 = dsp.resample(rec.astype(np.float64), DFS, FS)
        y16 = dsp.resample(y.astype(np.float64), sr, FS)
        on_r, _ = L.speech_bounds(y16, FS)
        win = float(AUD["locate_window_s"])
        tq, psr_q = L.locate(rec16, inp.x16, FS, (q0 + loop.delay) / DFS, win)
        tr, psr_r = L.locate(rec16, y16, FS, (r0 + loop.delay) / DFS, win)
        counted = 1000 * ((r0 - q_end) / DFS + on_r)
        heard = 1000 * ((tr + on_r) - (tq + inp.end_s))
        ok = min(psr_q, psr_r) >= float(AUD["min_psr"])
        r.update({"lis": heard if ok else counted, "lis_how": "recording" if ok else "sample count", "lis_counted": counted, "lis_recording": heard,
                  "psr": [round(psr_q, 1), round(psr_r, 1)], "loop_seen_ms": [round(1000 * (tq - q0 / DFS), 1), round(1000 * (tr - r0 / DFS), 1)],
                  "reply_onset_ms": round(1000 * on_r, 1), "underruns": loop.underruns})
        if keep_rec is not None:
            keep_rec.parent.mkdir(parents=True, exist_ok=True)
            C.save_wav(keep_rec, rec16, FS)
    return r


def line(r: dict) -> str:
    c = r["cells"]
    lis = f"   listener {ms(r['lis']):>6}{'' if r.get('lis_how') == 'recording' else '*'}" if r.get("lis") is not None else ""
    tag = f" {C.AMBER}cold{C.RESET}" if r["cold"] else f" {C.AMBER}tool{C.RESET}" if r["tool"] else ""
    return (f"  {r['i'] + 1:>3} {r['input']:<7} ASR {ms(c['asr']):>5}  first token {ms(c['llm_first']):>5}  sentence {ms(c['llm_sentence']):>5}  "
            f"TTS {ms(c['tts']):>5}  = self {ms(r['self']):>6}{lis}{tag}")


def run_pass(name: str, be: Backends, inputs: list[Inp], n: int, loop: Loop | None, out, cold_first: bool, tool_every: int = 0) -> dict:
    out.banner(f"{name}: {PASS_EN[name]} — {n} rounds" + ("" if loop is not None else " (no audio)"))
    rounds = []
    for i in range(n):
        tool_s = float(TOOL["sleep_s"]) if tool_every and i % tool_every == tool_every - 1 else 0.0
        keep = RUNS / "_rec" / f"{name}_{i + 1:02d}.wav" if (loop is not None and i < 2) else None
        r = run_round(i, inputs[i % len(inputs)], be, loop, tool_s, cold=(cold_first and i == 0), keep_rec=keep)
        rounds.append(r)
        out(line(r))
    act, peak = mem_gb()
    return {"llm": be.llm.info, "audio": None if loop is None else dict(loop.info, loop_delay_ms=round(1000 * loop.delay / DFS, 1), simulated=loop.sim),
            "mem_gb_after": act, "mem_peak_gb": peak, "rounds": rounds}


def collect(fake: bool, out, n_override: int | None = None, no_audio: bool = False, only: tuple = ("main", "tool", "q8"), tag: str = "") -> dict:
    rng = np.random.default_rng(FK["seed"])
    inputs = load_inputs(fake)
    n = lambda k: min(int(RND[k]), n_override) if n_override else int(RND[k])
    store: dict = {"tag": tag, "threshold_ms": THR, "inputs": [x.info() for x in inputs], "paper": paper(), "passes": {},
                   "tool": {"sleep_s": float(TOOL["sleep_s"]), "every": int(TOOL["every"])}, "system_prompt": SYS["system_prompt"]}
    be = None
    if "main" in only or "tool" in only:
        be = fake_backends(rng) if fake else real_backends(REPO4, LLMC["label_4"], out)
        store["models"] = {"asr": be.asr.info, "tts": be.tts.info}
    if "main" in only:
        store["passes"]["main"] = run_pass("main", be, inputs, n("main"), make_loop(fake, no_audio, out), out, cold_first=True)
    if "tool" in only:
        store["passes"]["tool"] = run_pass("tool", be, inputs, n("tool"), None, out, cold_first="main" not in only, tool_every=int(TOOL["every"]))
    if "q8" in only:
        repo8 = "STAND-IN" if fake else q8_repo()
        if repo8 is None:
            out(f"  {C.AMBER}model.lock 裡沒有 8 bit 的權重（先跑 ./present.sh fetch）——q 那一列不跑。{C.RESET}")
        else:
            if be is not None:
                be.llm.close()
            be8 = fake_backends(rng, True, be) if fake else real_backends(repo8, LLMC["label_8"], out, be)
            store.setdefault("models", {"asr": be8.asr.info, "tts": be8.tts.info})
            store["passes"]["q8"] = run_pass("q8", be8, inputs, n("q"), None, out, cold_first=True)
    lp = store["passes"].get("main", {}).get("audio")
    store["how"] = (("STAND-INS, the numbers mean nothing; " if fake else "") + f"W1 Demo 2's cascade; {len(inputs)} recorded questions; "
                    f"waits {THR:g} ms of silence; " + ("no audio loop" if not lp else "simulated audio loop" if lp["simulated"] else f"{lp['output']} → {lp['input']}"))
    return store


# ── 從輪次到報法 ─────────────────────────────────────────────────────────────
def analyse(store: dict) -> dict:
    ps = store["passes"]
    rep: dict = {"reports": None, "breakdown": None, "tool": None, "q": None}
    thr = store["threshold_ms"]
    base = ps.get("main") or ps.get("tool")
    if ps.get("main"):
        rep["reports"] = L.five_reports(ps["main"]["rounds"], store["paper"], thr)
        rep["breakdown"] = L.breakdown(ps["main"]["rounds"], thr)
    if ps.get("tool"):
        # 同一批、同樣的六十輪，「沒有」＝每一輪減掉工具那一格。不拿 main 那一批當「沒有」：main 有播錄，
        # 每一輪前面多等一秒多，辨識與第一個 token 都比較慢（2026-12-01 彩排：第一個 token 225 對 95 ms），兩批相減會是負的。
        tr = L.warm(ps["tool"]["rounds"])
        called = [r for r in tr if r["tool"]]
        a = L.stats([r["self"] - r["cells"].get("tool", 0.0) for r in tr])
        b = L.stats([r["self"] for r in tr])
        d = {k: b[k] - a[k] for k in ("mean", "p50", "p95")}
        med = lambda rs: float(np.median([r["cells"]["llm_first"] for r in rs])) if rs else None
        rep["tool"] = {"without": a, "with": b, "delta": {"paper": 0.0, **d}, "n_tool_rounds": len(called),
                       "most_visible": max(d, key=lambda k: d[k]), "sleep_ms": 1000 * store["tool"]["sleep_s"], "every": store["tool"]["every"],
                       "inputs_called": sorted({r["input"] for r in called}),
                       "first_token_after_call_ms": med(called), "first_token_other_ms": med([r for r in tr if not r["tool"]])}
    if ps.get("q8") and base:
        # 時間只比沒有播錄的輪次（8 bit 那一批沒有播錄；4 bit 用 tool 那一批裡沒有呼叫工具的輪次）；回答是文字，與播錄無關，用 main 那一批。
        cold_of = lambda *pp: next((r for p in pp if p for r in p["rounds"] if r["cold"]), None)
        def side(p: dict, c: dict | None) -> dict:
            return {**L.llm_summary([r for r in p["rounds"] if not r["tool"]]), "llm": p["llm"], "mem_peak_gb": p.get("mem_peak_gb"),
                    "played": p.get("audio") is not None, "cold_first_token_ms": (c or {}).get("cells", {}).get("llm_first"), "cold_self_ms": (c or {}).get("self")}
        t4 = ps.get("tool") or base
        rep["q"] = {"4": side(t4, cold_of(ps.get("main"), ps.get("tool"))), "8": side(ps["q8"], cold_of(ps["q8"])),
                    "answers": L.compare_answers(base["rounds"], ps["q8"]["rounds"])}
    return rep


def summary(store: dict) -> dict:
    """投影片上那張表的每一格（字串），與幾個講述裡會念的數。"""
    rep = analyse(store)
    R, B, T, Q = rep["reports"], rep["breakdown"], rep["tool"], rep["q"]
    rows: dict = {}
    if R:
        pp = R["paper"]
        rows["1"] = f"{ms(pp['sum'])} ms" if pp["cells"] else "—"
        if R["self"]:
            rows["2"] = f"{ms(R['self']['mean'])} ms"
            rows["3"] = f"{ms(R['self']['p50'])} / {ms(R['self']['p95'])} ms — ×{R['self']['p95_over_mean']:.2f} the mean"
        rows["4"] = f"{ms(R['cold']['self'])} ms — ×{R['cold']['over_p50']:.1f} the median" if R["cold"] else "—"
        lis = R["listener"]
        if not lis:
            rows["5"] = "not measured"
        elif lis.get("onset"):
            rows["5"] = (f"{ms(lis['p50'])} ms — {ms(lis['extra_over_self']['p50'])} more: {ms(R['threshold_ms'])} of waiting + {ms(lis['onset']['p50'])} of silence "
                         f"at the head of the reply + {ms(lis['rest_after_onset']['p50'])}")
        else:
            rows["5"] = f"{ms(lis['p50'])} ms — {ms(lis['extra_over_self']['p50'])} more: {ms(R['threshold_ms'])} of waiting + {ms(lis['rest']['p50'])}"
    if Q:
        f4, f8 = Q["4"]["first_token_ms"], Q["8"]["first_token_ms"]
        t4, t8 = Q["4"]["tokens_per_s"], Q["8"]["tokens_per_s"]
        rows["q"] = (f"{ms(f4['p50'])} / {ms(f8['p50'])} ms; {ms(t4['p50'] if t4 else None)} / {ms(t8['p50'] if t8 else None)} tok/s; "
                     f"{Q['answers']['n_same']} of {Q['answers']['n']} answers identical")
    if T:
        d = T["delta"]
        rows["t"] = f"paper +0; mean {sgn(d['mean'])}; median {sgn(d['p50'])}; Q0.95 {sgn(d['p95'])} ms"
    return {"rows": rows, "reports": R, "breakdown": B, "tool": T, "q": Q}


# ── 畫面 ─────────────────────────────────────────────────────────────────────
def hist_lines(values: list[float], marks: dict[str, float], width: int = 44, bins: int = 12) -> list[str]:
    a = np.asarray(values, dtype=float)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-9:
        hi = lo + 1.0
    h, e = np.histogram(a, bins=bins, range=(lo, hi))
    out = []
    for k in range(bins):
        tags = " ".join(f"← {n}" for n, v in marks.items() if e[k] <= v < e[k + 1] or (k == bins - 1 and v == e[-1]))
        out.append(f"   {e[k]:>7,.0f}–{e[k + 1]:<7,.0f} {'█' * int(round(width * h[k] / max(h.max(), 1))):<{width}} {h[k]:>3}  {C.AMBER}{tags}{C.RESET}")
    return out


class Demo:
    def __init__(self, out: Out, store: dict, tag: str = "", backends_factory=None, loop_factory=None):
        self.out, self.store, self.tag = out, store, tag
        self.rep = analyse(store)
        self.factory, self.loop_factory, self.be = backends_factory, loop_factory, None
        self.q_pressed = False
        self.live_rounds: list[dict] = []

    # 五種報法
    def need(self) -> dict | None:
        if not self.rep["reports"]:
            self.out("  （這一份紀錄沒有 main 那一批。）")
        return self.rep["reports"]

    def panel_paper(self) -> None:
        R = self.need()
        if not R:
            return
        self.out.banner("1 · on paper — the documented figure for each cell, added")
        pp = R["paper"]
        if not pp["cells"]:
            self.out("  no documented figures found (see [paper] in demo_config.toml)")
            return
        self.out("  " + "  +  ".join(f"{L.CELL_EN[k]} {ms(v)}" for k, v in pp["cells"].items()) + f"  =  {C.BOLD}{ms(pp['sum'])} ms{C.RESET}")
        self.out(f"  {C.GREY}source: {pp['source']}{C.RESET}")
        if pp["extra"]:
            self.out(f"  {C.GREY}the same sheet also lists, as settings: " + ", ".join(f"{k} {ms(v)}" for k, v in pp["extra"].items()) + f" → {ms(pp['sum_with_extra'])} ms{C.RESET}")

    def panel_mean(self) -> None:
        R = self.need()
        if not R or not R["self"]:
            return
        s = R["self"]
        self.out.banner("2 · self-reported, the mean — the program's own timestamps")
        self.out(f"  from the start of recognition to the first packet of synthesised audio, {s['n']} rounds (the cold one left out)")
        self.out(f"  mean  {C.BOLD}{ms(s['mean'])} ms{C.RESET}" + (f"      (on paper: {ms(R['paper']['sum'])})" if R["paper"]["cells"] else ""))

    def panel_quantiles(self) -> None:
        R = self.need()
        if not R or not R["self"]:
            return
        s = R["self"]
        self.out.banner("3 · self-reported, Q0.5 and Q0.95 — the same timestamps")
        vals = [r["self"] for r in L.warm(self.store["passes"]["main"]["rounds"])]
        for ln in hist_lines(vals, {"mean": s["mean"], "Q0.5": s["p50"], "Q0.95": s["p95"]}):
            self.out(ln)
        self.out(f"  Q0.5  {C.BOLD}{ms(s['p50'])} ms{C.RESET}     Q0.95  {C.BOLD}{ms(s['p95'])} ms{C.RESET}     min {ms(s['min'])}, max {ms(s['max'])}")
        self.out(f"  Q0.95 is {C.BOLD}×{s['p95_over_mean']:.2f}{C.RESET} the mean (×{s['p95_over_p50']:.2f} the median)")

    def panel_cold(self) -> None:
        R = self.need()
        if not R:
            return
        self.out.banner("4 · the first call, cold — the model has just been loaded")
        if not R["cold"]:
            self.out("  no cold round in this record")
            return
        c, w = R["cold"], L.breakdown(self.store["passes"]["main"]["rounds"], 0.0)["cells"]
        self.out(f"  first round  {C.BOLD}{ms(c['self'])} ms{C.RESET}   = ×{c['over_p50']:.1f} the median of the rounds after it ({ms(R['self']['p50'])} ms);   n = {c['n']}")
        for k in L.CELLS:
            if k in w:
                self.out(f"    {L.CELL_EN[k]:<40} cold {ms(c['cells'].get(k)):>7}    warm median {ms(w[k]):>6}")

    def panel_listener(self) -> None:
        R = self.need()
        if not R:
            return
        self.out.banner("5 · at the listener — read off the recording")
        lis = R["listener"]
        if not lis:
            self.out("  not measured: these rounds were not played and recorded")
            return
        au = self.store["passes"]["main"]["audio"]
        self.out("  from the last voiced sample of the question to the first voiced sample of the answer, both located in the microphone's recording")
        self.out(f"  Q0.5  {C.BOLD}{ms(lis['p50'])} ms{C.RESET}     Q0.95  {C.BOLD}{ms(lis['p95'])} ms{C.RESET}     mean {ms(lis['mean'])};   {lis['n']} rounds"
                 + (f"  ({lis['n'] - lis['n_acoustic']} of them from the sample count*, not the recording)" if lis["n_acoustic"] < lis["n"] else ""))
        e, rest = lis["extra_over_self"], lis["rest"]
        self.out(f"  the same rounds, self-reported: Q0.5 {ms(lis['self_same_rounds']['p50'])} ms")
        self.out(f"  listener − self-report, round by round: median {C.BOLD}{ms(e['p50'])} ms{C.RESET}")
        self.out(f"     = {ms(R['threshold_ms'])} ms   the silence the program is configured to wait for before it starts")
        if lis.get("onset"):
            on, af = lis["onset"], lis["rest_after_onset"]
            self.out(f"     + {C.BOLD}{ms(on['p50'])} ms{C.RESET}   silence at the head of the reply: the synthesiser's first packet, in the program's hands, not yet audible   ({ms(on['min'])}–{ms(on['max'])})")
            self.out(f"     + {C.BOLD}{ms(af['p50'])} ms{C.RESET}   out through the loudspeaker, in through the microphone, scheduling   (Q0.95 {ms(af['p95'])})")
        else:
            self.out(f"     + {C.BOLD}{ms(rest['p50'])} ms{C.RESET}   everything else: in through the microphone, out through the loudspeaker, scheduling   (Q0.95 {ms(rest['p95'])})")
        seen = [r["loop_seen_ms"] for r in L.warm(self.store["passes"]["main"]["rounds"]) if r.get("loop_seen_ms")]
        seen_txt = f"; seen in the recording: {ms(float(np.median([s_[0] for s_ in seen])))} ms (question), {ms(float(np.median([s_[1] for s_ in seen])))} ms (reply)" if seen else ""
        self.out(f"  {C.GREY}{'SIMULATED loop' if au['simulated'] else au['output'] + ' → ' + au['input']}; play–record loop taken as {au['loop_delay_ms']} ms{seen_txt}{C.RESET}")

    def panel_breakdown(self) -> None:
        B = self.rep["breakdown"]
        if not B:
            self.out("  （這一份紀錄沒有 main 那一批。）")
            return
        self.out.banner("d · where the wait goes — the median of each cell")
        top = max(B["cells"].values())
        for k, v in B["cells"].items():
            mark = f"  {C.RED}◀ largest{C.RESET}" if k == B["largest"] else ""
            self.out(f"   {L.CELL_EN[k]:<56} {ms(v):>6} ms  {'█' * int(round(30 * max(v, 0) / top))}{mark}")
        self.out(f"   {'sum of the medians':<56} {ms(B['sum_of_medians']):>6} ms" + ("" if B["listener"] else f"   {C.GREY}(no audio: the program's cells only){C.RESET}"))
        big, tot = B["largest_ms"], B["sum_of_medians"]
        self.out(f"  make '{L.CELL_EN[B['largest']]}' twice as fast: {ms(L.amdahl(tot, big, 2))} ms.  Infinitely fast: {ms(tot - big)} ms — it can never save more than {ms(big)}.")
        others = {k: v for k, v in B["cells"].items() if k in ("asr", "llm_first", "llm_sentence", "tts")}
        k2 = max(others, key=lambda k: others[k])
        if B.get("second"):
            self.out(f"  the next largest: '{L.CELL_EN[B['second']]}': {ms(B['second_ms'])} ms")
        self.out(f"  among the three models, the largest is '{L.CELL_EN[k2]}': {ms(others[k2])} ms")

    def panel_q(self) -> None:
        Q = self.rep["q"]
        if not Q:
            self.out("  （這一份紀錄沒有 8 bit 的那一批：./present.sh fetch 之後重跑 rehearse。）")
            return
        if self.q_pressed:
            self.panel_answers()
            return
        self.q_pressed = True
        self.out.banner("q · the same language model, 4-bit weights against 8-bit weights")
        a, b = Q["4"], Q["8"]
        g = lambda s, k="p50": None if not s else s[k]
        rows = [("on disk (GB)", a["llm"]["disk_gb"], b["llm"]["disk_gb"], 1), ("memory after loading (GB, MLX)", a["llm"]["mem_gb"], b["llm"]["mem_gb"], 1),
                ("time to load (s)", a["llm"]["load_s"], b["llm"]["load_s"], 1), ("first token, first round (ms)", a["cold_first_token_ms"], b["cold_first_token_ms"], 0),
                ("first token, median (ms)", g(a["first_token_ms"]), g(b["first_token_ms"]), 0), ("first token, Q0.95 (ms)", g(a["first_token_ms"], "p95"), g(b["first_token_ms"], "p95"), 0),
                ("tokens per second, median", g(a["tokens_per_s"]), g(b["tokens_per_s"]), 0), ("self-reported, median (ms)", g(a["self_ms"]), g(b["self_ms"]), 0)]
        self.out(f"   {'':<34}{a['llm']['label']:>10}{b['llm']['label']:>10}")
        for name, x, y, d in rows:
            self.out(f"   {name:<34}{ms(x, d):>10}{ms(y, d):>10}")
        if not (a["played"] or b["played"]):
            self.out(f"  {C.GREY}times: rounds that were not played and recorded, both sides (4 bit: the tool batch, rounds without the call){C.RESET}")
        an = Q["answers"]
        self.out(f"  the answers, temperature 0, {an['n']} questions: {C.BOLD}{an['n_same']} identical{C.RESET}, {an['n'] - an['n_same']} differ"
                 f" ({an['n_same_first_sentence']} share the first sentence)   — press q again to read them")
        if not (an["deterministic_a"] and an["deterministic_b"]):
            self.out(f"  {C.AMBER}note: the same weights did not always give the same answer to the same question{C.RESET}")

    def panel_answers(self) -> None:
        Q = self.rep["q"]
        self.out.banner("q · the answers, side by side")
        texts = {x["name"]: x["text"] for x in self.store["inputs"]}
        for r in Q["answers"]["rows"]:
            self.out(f"  {C.GREY}{r['input']}  {texts.get(r['input']) or ''}{C.RESET}")
            self.out(f"     4 bit  {r['a']}")
            self.out(f"     8 bit  {r['b']}   {C.GREEN + '=' if r['same'] else C.RED + '≠'}{C.RESET}")
        self.q_pressed = False

    def panel_tool(self) -> None:
        T, R = self.rep["tool"], self.rep["reports"]
        if not T:
            self.out("  （這一份紀錄沒有 tool 那一批。）")
            return
        self.out.banner(f"t · one tool call of {T['sleep_ms'] / 1000:g} s, in one round out of {T['every']}")
        a, b, d = T["without"], T["with"], T["delta"]
        self.out(f"   {'the report':<30}{'without':>10}{'with':>10}{'moves by':>12}")
        psum = R["paper"]["sum"] if R and R["paper"]["cells"] else None
        self.out(f"   {'1 · on paper':<30}{ms(psum):>10}{ms(psum):>10}{'+0':>12}")
        for k, name in (("mean", "2 · self-reported mean"), ("p50", "3 · self-reported Q0.5"), ("p95", "3 · self-reported Q0.95")):
            mark = f"  {C.RED}◀{C.RESET}" if k == T["most_visible"] else ""
            self.out(f"   {name:<30}{ms(a[k]):>10}{ms(b[k]):>10}{sgn(d[k]):>12}{mark}")
        self.out(f"  {C.GREY}one batch, not played and recorded: {T['n_tool_rounds']} of {b['n']} rounds made the call ({', '.join(T['inputs_called'])}); 'without' is the same {b['n']} rounds, the call's own time taken out.")
        if T.get("first_token_after_call_ms") is not None:
            self.out(f"  after the call the first token came slower: median {ms(T['first_token_after_call_ms'])} ms, against {ms(T['first_token_other_ms'])} in the other rounds — that is in both columns.")
        self.out(f"  Arithmetic, not a measurement: a call in every round would add {ms(T['sleep_ms'])} ms to every measured report, and still nothing to the paper one.{C.RESET}")

    def table(self) -> None:
        self.out.banner("s · the slide table")
        rows = summary(self.store)["rows"]
        names = {"1": "1 · on paper: documented figures, added", "2": "2 · self-reported, the mean", "3": "3 · self-reported, Q0.5 and Q0.95", "4": "4 · the first call, cold",
                 "5": "5 · at the listener", "q": "q · 4 bit against 8 bit", "t": "t · with a 1-s tool call"}
        for k, name in names.items():
            self.out(f"   {name:<42} {rows.get(k, '—')}")

    def live(self) -> None:
        if self.factory is None:
            self.out("  （replay：不載模型，所以不能現場補跑。）")
            return
        R = self.rep["reports"]
        first = self.be is None
        if first:
            self.out.banner("l · live: loading the models now — the first round after this is a cold one", C.GREEN)
            self.be = self.factory(self.out)
        else:
            self.out.banner("l · live: a few more rounds", C.GREEN)
        inputs = load_inputs(self.store["how"].startswith("STAND-INS"))
        loop = self.loop_factory(self.out) if self.loop_factory else None
        for k in range(int(RND["live"])):
            i = len(self.live_rounds)
            r = run_round(i, inputs[i % len(inputs)], self.be, loop, cold=(first and k == 0))
            self.live_rounds.append(r)
            self.out(line(r))
        w = [r for r in self.live_rounds if not r["cold"]]
        if w and R and R["self"]:
            self.out(f"  live, warm: median {ms(float(np.median([r['self'] for r in w])))} ms self-reported"
                     + (f", {ms(float(np.median([r['lis'] for r in w if r['lis'] is not None])))} ms at the listener" if any(r["lis"] is not None for r in w) else "")
                     + f"      rehearsal: {ms(R['self']['p50'])}" + (f", {ms(R['listener']['p50'])}" if R["listener"] else ""))

    def picture(self, folder: Path | None = None, show: bool = True) -> None:
        folder = folder or (RUNS / "live")
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / "reports.png"
        plot(self.store, self.rep, p, self.tag)
        self.out(f"  圖 → {p}")
        if show and sys.platform == "darwin":
            subprocess.run(["open", str(p)], check=False)

    def menu(self) -> None:
        self.out("""
  1 2 3 4 5  the five reports, one at a time        d  where the wait goes; the largest cell
  q  4-bit against 8-bit weights (again: the answers)    t  with a tool call
  l  a few more rounds, live (the first press loads the models)    p  the picture
  s  the slide table     h  this menu     x  quit""")

    def dispatch(self, k: str | None) -> bool:
        if k is None:
            return True
        if k != "q":
            self.q_pressed = False
        if k == "1": self.panel_paper()
        elif k == "2": self.panel_mean()
        elif k == "3": self.panel_quantiles()
        elif k == "4": self.panel_cold()
        elif k == "5": self.panel_listener()
        elif k == "d": self.panel_breakdown()
        elif k == "q": self.panel_q()
        elif k == "t": self.panel_tool()
        elif k == "l": self.live()
        elif k == "p": self.picture()
        elif k == "s": self.table()
        elif k in ("h", "?"): self.menu()
        elif k in ("x", "\x1b", "\x03", "\x04", ""): return False
        return True

    def run_all(self, folder: Path) -> None:
        for k in ("1", "2", "3", "4", "5", "d", "q", "q", "t", "s"):
            self.dispatch(k)
        self.picture(folder, show=False)

    def save(self, folder: Path, stem: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        log = {"time": C.now(), "tag": self.tag, "versions": versions(), "config": CFG, "store": self.store, "live_rounds": self.live_rounds}
        (folder / f"{stem}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
        (folder / f"{stem}.txt").write_text(self.out.text(), encoding="utf-8")
        C.note(f"  存在 {folder}/（{stem}.json、{stem}.txt）")


def plot(store: dict, rep: dict, path: Path, tag: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R, B = rep["reports"], rep["breakdown"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(CFG["display"]["fig_w"], CFG["display"]["fig_h"]), dpi=100, gridspec_kw={"height_ratios": [3, 2]})
    if R and R["self"]:
        rounds = L.warm(store["passes"]["main"]["rounds"])
        vs = [r["self"] for r in rounds]
        vl = [r["lis"] for r in rounds if r.get("lis") is not None]
        hi = max(vs + vl + [R["paper"]["sum"]]) * 1.05
        bins = np.linspace(0, hi, 60)
        a1.hist(vs, bins=bins, color="#1f4e9c", alpha=0.85, label=f"self-reported ({len(vs)} rounds)")
        if vl:
            a1.hist(vl, bins=bins, color="#c0392b", alpha=0.85, label=f"at the listener ({len(vl)} rounds)")
        marks = [("mean", R["self"]["mean"], "#1f4e9c", "-"), ("Q0.5", R["self"]["p50"], "#1f4e9c", "--"), ("Q0.95", R["self"]["p95"], "#1f4e9c", ":")]
        if R["paper"]["cells"]:
            marks.append(("on paper", R["paper"]["sum"], "#333333", "-"))
        if R["cold"] and R["cold"]["self"] <= hi:
            marks.append(("cold", R["cold"]["self"], "#b9770e", "-"))
        for k, (name, v, col, ls) in enumerate(marks):
            a1.axvline(v, color=col, ls=ls, lw=1.4)
            a1.text(v, a1.get_ylim()[1] * (0.95 - 0.08 * (k % 4)), f" {name} {v:,.0f}", color=col, fontsize=10)
        if R["cold"] and R["cold"]["self"] > hi:
            a1.text(0.99, 0.5, f"cold first round: {R['cold']['self']:,.0f} ms →", transform=a1.transAxes, ha="right", color="#b9770e", fontsize=10)
        a1.set_xlabel("ms")
        a1.set_ylabel("rounds")
        a1.legend(loc="upper center", frameon=False)
    if B:
        cols = {"endpoint": "#7f8c8d", "asr": "#1f4e9c", "llm_first": "#8e44ad", "llm_sentence": "#b085c9", "tool": "#b9770e", "tts": "#1f7a4d", "onset": "#e67e22", "rest": "#c0392b"}
        left = 0.0
        for k, v in B["cells"].items():
            v = max(v, 0.0)
            a2.barh(0, v, left=left, color=cols[k], edgecolor="white")
            if v > 0.04 * B["sum_of_medians"]:
                a2.text(left + v / 2, 0, f"{L.CELL_SHORT[k]}\n{v:,.0f}", ha="center", va="center", color="white", fontsize=9)
            left += v
        a2.set_yticks([])
        a2.set_xlabel("ms after the last voiced sample of the question (median of each cell)" if B["listener"] else "ms from the start of recognition (median of each cell)")
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("One system, five reports of its latency", x=0.01, ha="left", fontsize=13, weight="bold")
    fig.text(0.01, 0.005, f"[{store['how']}{'; ' + tag if tag else ''}]", fontsize=8, color="#7f8c8d")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


# ── fetch／check／export ─────────────────────────────────────────────────────
def fetch() -> None:
    from huggingface_hub import snapshot_download
    C.banner("fetch")
    lock = read_lock()
    path = snapshot_download(REPO4)
    lock[REPO4] = Path(path).name
    print(f"  4 bit：{REPO4} @ {lock[REPO4][:8]}（{folder_gb(path):.1f} GB）")
    got = None
    for repo in LLMC["q8_candidates"]:
        try:
            print(f"  8 bit：試 {repo} ……（第一次要下載，二十幾 GB）")
            p8 = snapshot_download(repo)
            lock = {k: v for k, v in lock.items() if k not in LLMC["q8_candidates"]}
            lock[repo] = Path(p8).name
            got = repo
            print(f"  8 bit：{repo} @ {lock[repo][:8]}（{folder_gb(p8):.1f} GB）")
            break
        except Exception as e:
            print(f"  {C.AMBER}{repo} 抓不到（{type(e).__name__}）{C.RESET}")
    if got is None:
        print(f"  {C.RED}候選的 8 bit 權重都抓不到：在 demo_config.toml 的 [llm] q8_candidates 換一個 mlx-lm 讀得進去的 repo。q 那一列先不會有。{C.RESET}")
    LOCK.write_text("".join(f"{k} {v}\n" for k, v in sorted(lock.items())), encoding="utf-8")
    print("  → model.lock")
    try:
        c = W1CFG["tts"]["mlx_audio_repo"]
        local_snapshot(c, read_lock(P(CFG["tts"]["lock_from"])).get(c))
        print(f"  Kokoro：{c} 在快取裡")
    except Exception as e:
        print(f"  {C.RED}Kokoro 不在快取裡（{e}）：到 W8 demo 2 跑 ./present.sh fetch{C.RESET}")


def measure_loop(loop: Loop, n: int = 3) -> list[dict]:
    """播 n 次半秒的噪音，在錄音裡找它：來回延遲。loop.delay 先設 0。"""
    rng, out = np.random.default_rng(1), []
    burst16 = (rng.normal(0, 0.15, FS // 2) * np.hanning(FS // 2)).astype(np.float64)
    burst = dsp.resample(burst16, FS, DFS).astype(np.float32)
    for _ in range(n):
        loop.start()
        time.sleep(0.3)
        s = loop.play(burst)
        loop.wait_in(s + len(burst) + int(0.6 * DFS))
        rec16 = dsp.resample(loop.stop().astype(np.float64), DFS, FS)
        t, psr = L.locate(rec16, burst16, FS, s / DFS + 0.25, 0.25)
        out.append({"loop_ms": round(1000 * (t - s / DFS), 2), "psr": round(psr, 1), "underruns": loop.underruns})
    return out


def check(no_audio: bool = False, fake: bool = False) -> None:
    rep: dict = {"time": C.now(), "versions": versions(), "ok": True}
    bad = lambda s: (print(f"  {C.RED}✗ {s}{C.RESET}"), rep.__setitem__("ok", False))
    good = lambda s: print(f"  {C.GREEN}✓{C.RESET} {s}")
    warn = lambda s: print(f"  {C.AMBER}! {s}{C.RESET}")
    C.banner("check")
    print(f"  {rep['versions']}")
    inputs = load_inputs(fake)
    good(f"輸入：{len(inputs)} 句（{'、'.join(x.name for x in inputs[:3])} …），{min(x.dur for x in inputs):.1f}–{max(x.dur for x in inputs):.1f} 秒"
         + ("" if any(x.name == "w1" for x in inputs) or fake else "；W1 那一句不在這台機器上，只用合成的九句"))
    pp = paper()
    (good if pp["cells"] else warn)(f"紙上的數字：{pp['cells'] or '沒有（W1 demo 2 的彩排紀錄讀不到）'}")
    if not no_audio:
        try:
            loop = SimLoop(int(round(FK["loop_ms"] * DFS / 1000))) if fake else RealLoop(0)
            trials = measure_loop(loop)
            vals = [t["loop_ms"] for t in trials]
            ok = min(t["psr"] for t in trials) >= float(AUD["min_psr"]) and max(vals) - min(vals) < 3.0
            (good if ok else bad)(f"播錄來回延遲（{loop.info['output']} → {loop.info['input']}）：{' / '.join(f'{v:.1f}' for v in vals)} ms；尖峰比 {[t['psr'] for t in trials]}"
                                  + ("" if ok else "——三次不一致或太小聲：音量開大、確認輸入是內建麥克風"))
            rep["loop_trials"], rep["audio"] = trials, loop.info
            if ok and not fake:
                rep["loop_ms"] = float(np.median(vals))
        except Exception as e:
            bad(f"音訊裝置：{type(e).__name__}: {e}")
    try:
        lock = read_lock()
        if fake:
            be = fake_backends(np.random.default_rng(0))
        else:
            be = real_backends(REPO4, LLMC["label_4"], print)
        r1 = run_round(0, inputs[0], be, None, cold=True)
        r2 = run_round(1, inputs[0], be, None)
        print(line(r1)); print(line(r2))
        good(f"cascade：「{r2['transcript'][:30]}」→「{r2['reply'][:40]}」；第一句「{r2['first_sentence'][:30]}」")
        (good if r2["llm"]["gen_tps"] else warn)(f"每秒 token 數（自己數的）：{ms(r2['llm']['gen_tps'])}；prompt {r2['llm']['prompt_tokens']} 個 token")
        (good if mem_gb()[0] is not None or fake else warn)(f"MLX 記憶體讀得到：現在 {mem_gb()[0]}、尖峰 {mem_gb()[1]} GB")
        rep["cascade"] = {"cold": r1, "warm": r2, "llm": be.llm.info}
        if not fake:
            r8 = q8_repo()
            (good if r8 else warn)(f"8 bit 的權重：{r8 + ' @ ' + lock[r8][:8] if r8 else 'model.lock 裡沒有——./present.sh fetch'}")
            if r8:
                be.llm.close()
                be8 = real_backends(r8, LLMC["label_8"], print, be)
                r = run_round(0, inputs[0], be8, None, cold=True)
                print(line(r))
                good(f"8 bit 載得起來、答得出來：「{r['reply'][:40]}」")
                rep["q8"] = {"llm": be8.llm.info, "cold": r}
    except Exception as e:
        bad(f"cascade：{type(e).__name__}: {e}")
    RUNS.mkdir(exist_ok=True)
    (RUNS / ("check_fake.json" if fake else "check.json")).write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"\n  {'都過了' if rep['ok'] else '有沒過的項目'} → runs/check.json")


def export() -> None:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    st = log["store"]
    if st["how"].startswith("STAND-INS"):
        sys.exit("runs/rehearsal/ 是替身跑的，不匯出")
    sm = summary(st)
    data = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    data["demo3"] = {"source": "demos/w14_d3_five_reports/runs/rehearsal/rehearsal.json", "time": log["time"], "how": st["how"],
                     "definitions": {"self": "perf_counter: start of recognition → first packet of synthesised audio in hand; excludes the wait for silence and playback",
                                     "listener": "in the microphone's recording: last voiced sample of the question → first voiced sample of the answer (both located by GCC-PHAT)",
                                     "quantiles": "numpy.percentile, linear interpolation; the cold round is left out",
                                     "paper": st["paper"].get("source")},
                     "inputs": st["inputs"], "models": {**st.get("models", {}), **{k: v["llm"] for k, v in st["passes"].items()}},
                     "audio": st["passes"].get("main", {}).get("audio"),
                     "versions_of_packages": {k: log["versions"].get(k) for k in ("python", "numpy", "mlx", "mlx-lm", "mlx-audio", "pywhispercpp", "sounddevice")},
                     **sm}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"→ {METRICS}（demo3）")
    for k, v in sm["rows"].items():
        print(f"   {k}  {v}")


# ── selftest ─────────────────────────────────────────────────────────────────
def selftest() -> None:
    C.banner("selftest（不需要模型、不需要音訊裝置）")
    n_bad = 0

    def chk(name: str, cond: bool, extra: str = "") -> None:
        nonlocal n_bad
        n_bad += not cond
        print(f"  {C.GREEN + '✓' if cond else C.RED + '✗'}{C.RESET} {name}{'　' + extra if extra else ''}")

    # 算術
    s = L.stats(list(range(1, 101)))
    chk("stats：1…100 的平均 50.5、p50 50.5、p95 95.05", abs(s["mean"] - 50.5) < 1e-9 and abs(s["p50"] - 50.5) < 1e-9 and abs(s["p95"] - 95.05) < 1e-9)
    chk("first_sentence：到第一個句末標點；沒有就 None", L.first_sentence("好的。請問幾點？") == "好的。" and L.first_sentence("好的，請問") is None and L.first_sentence("。好") is None)
    mk = lambda i, self_, lis=None, cold=False, tool=0.0: {"i": i, "input": f"q{i % 3}", "cold": cold, "tool": tool > 0, "self": self_ + tool, "lis": lis, "lis_how": "recording",
                                                             "cells": {"asr": 70.0, "tool": tool, "llm_first": 90.0, "llm_sentence": self_ - 280.0, "tts": 120.0}, "reply": f"a{i % 3}",
                                                             "llm": {"gen_tps": 100.0, "prompt_tokens": 30}}
    rounds = [mk(0, 3000.0, 4140.0, cold=True)] + [mk(i, 300.0 + i, 300.0 + i + 1000.0 + 140.0) for i in range(1, 21)]
    pp = {"cells": {"asr": 70.0, "llm_first": 94.0, "tts": 124.0}, "extra": {"endpoint": 1000.0}, "source": "test"}
    R = L.five_reports(rounds, pp, 1000.0)
    chk("五種報法：紙上的是三格相加", R["paper"]["sum"] == 288.0 and R["paper"]["sum_with_extra"] == 1288.0)
    chk("自報的平均與分位數不含冷的那一輪", R["self"]["n"] == 20 and abs(R["self"]["mean"] - 310.5) < 1e-9 and abs(R["self"]["p95"] - 319.05) < 1e-9)
    chk("冷啟動＝第一輪，倍數對中位數", R["cold"]["self"] == 3000.0 and abs(R["cold"]["over_p50"] - 3000 / 310.5) < 1e-9)
    chk("聽者端減自報是同一輪成對相減；扣掉門檻剩 140", abs(R["listener"]["extra_over_self"]["p50"] - 1140.0) < 1e-9 and abs(R["listener"]["rest"]["p50"] - 140.0) < 1e-9)
    B = L.breakdown(rounds, 1000.0)
    chk("拆解：最大的一格是等靜音；各格相加＝中位數的和", B["largest"] == "endpoint" and abs(B["sum_of_medians"] - (1000 + 70 + 90 + 30.5 + 120 + 140)) < 1e-9, f"{B['cells']}")
    chk("Amdahl：加速無限倍最多省那一格", abs(L.amdahl(1450.5, 1000.0, 1e12) - 450.5) < 1e-6 and abs(L.amdahl(1450.5, 1000.0, 2) - 950.5) < 1e-9)
    tool_rounds = [mk(i, 300.0 + i, tool=1000.0 if i % 10 == 9 else 0.0) for i in range(60)]
    base = L.stats([300.0 + i for i in range(60)])
    tl = L.stats([r["self"] for r in tool_rounds])
    chk("工具呼叫每十輪一次：平均 +100、中位數幾乎不動、p95 +約 1000", abs(tl["mean"] - base["mean"] - 100) < 1e-9 and tl["p50"] - base["p50"] < 10 and tl["p95"] - base["p95"] > 900,
        f"Δ mean {tl['mean'] - base['mean']:.0f}, p50 {tl['p50'] - base['p50']:.0f}, p95 {tl['p95'] - base['p95']:.0f}")
    # t 與 q 只在沒有播錄的輪次之間比（2026-12-01 彩排：有播錄的那一批每一輪前面多等一秒多，第一個 token 225 對 95 ms）
    slow = [dict(mk(i, 600.0 + i, 600.0 + i + 1540.0), reply_onset_ms=400.0) for i in range(1, 21)]
    fast = [mk(i, 420.0 + i, tool=1000.0 if i % 10 == 9 else 0.0) for i in range(60)]
    st_ = {"threshold_ms": 1000.0, "paper": pp, "tool": {"sleep_s": 1.0, "every": 10}, "inputs": [],
           "passes": {"main": {"rounds": [mk(0, 900.0, 2280.0, cold=True)] + slow, "llm": {}, "audio": {"simulated": True}},
                      "tool": {"rounds": fast, "llm": {}, "audio": None}, "q8": {"rounds": [mk(i, 520.0 + i) for i in range(30)], "llm": {}, "audio": None}}}
    rp = analyse(st_)
    td = rp["tool"]["delta"]
    chk("t：同一批、同樣的輪次減掉那一格（平均 +100、中位數幾乎不動、p95 > +900），不拿有播錄的那一批當「沒有」",
        abs(td["mean"] - 100) < 1e-9 and abs(td["p50"]) < 10 and td["p95"] > 900, f"Δ mean {td['mean']:.0f}, p50 {td['p50']:.0f}, p95 {td['p95']:.0f}")
    chk("q：4 bit 的時間取自沒有播錄、沒有呼叫工具的輪次", rp["q"]["4"]["self_ms"]["n"] == 54 and not rp["q"]["4"]["played"] and not rp["q"]["8"]["played"])
    lr = rp["reports"]["listener"]
    chk("聽者端的「其餘」再拆：回答開頭的無聲 400、剩下 140", abs(lr["onset"]["p50"] - 400) < 1e-9 and abs(lr["rest_after_onset"]["p50"] - 140) < 1e-9
        and abs(rp["breakdown"]["cells"]["onset"] - 400) < 1e-9 and abs(rp["breakdown"]["cells"]["rest"] - 140) < 1e-9)
    a = [{"input": "x", "reply": "好。走吧。"}, {"input": "y", "reply": "不行。"}, {"input": "x", "reply": "好。走吧。"}]
    b = [{"input": "x", "reply": "好。出發。"}, {"input": "y", "reply": "不行。"}]
    ca = L.compare_answers(a, b)
    chk("兩份權重的回答：逐字相同 1 題、第一句相同 2 題", ca["n"] == 2 and ca["n_same"] == 1 and ca["n_same_first_sentence"] == 2 and ca["deterministic_a"])
    # 聲音
    rng = np.random.default_rng(3)
    ref = rng.normal(0, 0.2, FS) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * np.arange(FS) / FS))
    x = np.concatenate([np.zeros(1600), ref, np.zeros(3200)])
    on, end = L.speech_bounds(x, FS)
    chk("speech_bounds：有聲的起訖在 0.1 與 1.1 秒附近", abs(on - 0.1) <= 0.03 and abs(end - 1.1) <= 0.03, f"{on:.3f}–{end:.3f}")
    rec = np.zeros(4 * FS)
    d = int(1.2345 * FS)
    rec[d:d + FS] += 0.3 * ref
    rec[d + 200:d + 200 + FS] += 0.1 * ref
    rec += rng.normal(0, 0.02, len(rec))
    t, psr = L.locate(rec, ref, FS, 1.2, 0.3)
    chk("locate：有殘響與噪音時找回 1.2345 秒（±1 個取樣點）", abs(t - 1.2345) <= 1.01 / FS and psr > 8, f"{t:.5f} s, 尖峰比 {psr:.0f}")
    t2, psr2 = L.locate(rng.normal(0, 0.02, 4 * FS), ref, FS, 1.2, 0.3)
    chk("locate：錄音裡沒有那段聲音時尖峰比很低", psr2 < 8, f"{psr2:.1f}")
    # 替身的整條流程（模擬的播錄，照真的時間走）
    inputs = load_inputs(True)
    be = fake_backends(np.random.default_rng(1))
    loop = SimLoop(int(round(FK["loop_ms"] * DFS / 1000)), seed=1)
    r0 = run_round(0, inputs[0], be, loop, cold=True)
    r1 = run_round(1, inputs[1], be, loop)
    chk("替身一輪：各格相加＝自報", abs(sum(r1["cells"].values()) - r1["self"]) < 1e-6)
    chk("替身一輪：錄音裡找得到問題與回答", r1["lis_how"] == "recording", f"尖峰比 {r1['psr']}")
    chk("錄音裡看到的來回延遲＝模擬設的那個數（±1 ms）", all(abs(v - FK["loop_ms"]) <= 1.0 for v in r1["loop_seen_ms"]), f"{r1['loop_seen_ms']}")
    chk("錄音量到的與數取樣點算的差不到 2 ms", abs(r1["lis_recording"] - r1["lis_counted"]) < 2.0, f"{r1['lis_recording']:.1f} vs {r1['lis_counted']:.1f}")
    resid = r1["lis"] - r1["self"] - THR - FK["loop_ms"] - r1["reply_onset_ms"]
    # 下限 −5：回答的起點以 10 ms 一格量，模擬播錄的排程也會抖一兩毫秒（−1.0 時在容器裡三次有兩次剩 −0.9 到 −1.7，2026-12-01）
    chk("聽者端＝門檻＋自報＋來回延遲＋回答開頭的無聲＋排程（−5–50 ms）", -5.0 <= resid <= 50.0, f"剩 {resid:.1f} ms")
    chk("冷的那一輪比較慢（替身設的）", r0["self"] > r1["self"])
    r2 = run_round(2, inputs[2], be, None, tool_s=0.2)
    chk("工具呼叫的那一格＝睡的時間（±50 ms），沒有播錄時聽者端是空的", abs(r2["cells"]["tool"] - 200) < 50 and r2["lis"] is None)
    chk("每秒 token 數只算在等 token 的時間", r1["llm"]["gen_tps"] is not None and 0.3 * FK["tokens_per_s"] < r1["llm"]["gen_tps"] < 1.2 * FK["tokens_per_s"], f"{r1['llm']['gen_tps']:.0f}")
    out = Out(quiet=True)
    store = collect(True, out, n_override=12, tag="selftest")
    rep = analyse(store)
    chk("collect：三批都在，main 有聽者端", set(store["passes"]) == {"main", "tool", "q8"} and rep["reports"]["listener"] is not None)
    chk("8 bit 的替身比較慢、有幾題回答不同", rep["q"]["8"]["first_token_ms"]["p50"] > rep["q"]["4"]["first_token_ms"]["p50"] and 0 < rep["q"]["answers"]["n_same"] < rep["q"]["answers"]["n"])
    tmp = RUNS / "_selftest"
    d_ = Demo(out, store, tag="selftest")
    d_.run_all(tmp)
    d_.save(tmp, "rehearsal")
    chk("每個鍵都走得過、圖畫得出來、紀錄存得下去", (tmp / "reports.png").exists() and (tmp / "rehearsal.json").exists())
    back = json.loads((tmp / "rehearsal.json").read_text(encoding="utf-8"))["store"]
    chk("存下去再讀回來，表是同一張", summary(back)["rows"] == summary(store)["rows"])
    chk("表有七列", set(summary(store)["rows"]) == {"1", "2", "3", "4", "5", "q", "t"}, json.dumps(summary(store)["rows"], ensure_ascii=False))
    print(f"\n  {'全部通過' if n_bad == 0 else f'{n_bad} 項沒過'}")
    sys.exit(1 if n_bad else 0)


def keys():
    """一次一個鍵。不是終端機（被 pipe）時一行一個鍵，讀完就結束。"""
    if sys.stdin.isatty():
        while True:
            yield C.getkey()
    for ln in sys.stdin:
        if ln.strip():
            yield ln.strip()[0]


def load_rehearsal(out: Out) -> dict:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json：先跑 ./present.sh rehearse（或 ./present.sh fake 演練）")
    log = json.loads(src.read_text(encoding="utf-8"))
    out.banner(f"讀回 {log['time']} 的彩排", C.AMBER)
    return log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "rehearse", "replay", "fetch", "check", "fake", "selftest", "export"])
    ap.add_argument("--no-audio", action="store_true", help="不播錄（聽者端那一列會是空的）")
    ap.add_argument("--preview", action="store_true", help="rehearse：寫到 runs/preview/，不匯出")
    ap.add_argument("--rounds", type=int, default=None, help="rehearse：每一批最多跑幾輪（寫到 runs/preview/）")
    ap.add_argument("--only", default="main,tool,q8", help="rehearse：只跑哪幾批（寫到 runs/preview/）")
    ap.add_argument("--fake", action="store_true", help="check／rehearse：用替身")
    args = ap.parse_args()
    if args.cmd == "fetch": fetch(); return
    if args.cmd == "check": check(args.no_audio, args.fake); return
    if args.cmd == "selftest": selftest(); return
    if args.cmd == "export": export(); return

    out = Out()
    out.banner("W14 Demo 3: one system, five ways to report its latency")
    fake = args.cmd == "fake" or args.fake
    only = tuple(args.only.split(","))
    if fake:
        out(f"  {C.AMBER}FAKE：替身的問題（雜訊）、替身的模型（睡覺）、模擬的喇叭與麥克風。數字沒有意義，只用來演練按鍵。{C.RESET}")
    if args.cmd == "rehearse":
        store = collect(fake, out, args.rounds, args.no_audio, only, tag="FAKE" if fake else "rehearsal")
        d = Demo(out, store, tag=store["tag"])
        partial = args.preview or fake or args.rounds or set(only) != {"main", "tool", "q8"}
        folder = RUNS / ("_fake" if fake else "preview") if partial else REHEARSAL
        d.run_all(folder)
        d.save(folder, "rehearsal")
        if folder != REHEARSAL:
            print(f"\n寫在 {folder}/，沒有匯出。")
            return
        export()
        print("\n下一步：./present.sh 自己按一遍 1 2 3 4 5 d q q t s；runs/rehearsal/reports.png 看過；runs/_rec/ 的兩段錄音用耳朵聽；數字回填投影片的表。")
        return
    if args.cmd == "fake":
        store = collect(True, out, n_override=12, tag="FAKE")
        rng = np.random.default_rng(7)
        d = Demo(out, store, tag="FAKE", backends_factory=lambda o: fake_backends(rng), loop_factory=lambda o: make_loop(True, False, o))
    else:
        log = load_rehearsal(out)
        live = args.cmd == "show"
        d = Demo(out, log["store"], tag=f"measured on {log['time'][:10]}",
                 backends_factory=(lambda o: real_backends(REPO4, LLMC["label_4"], o)) if live else None,
                 loop_factory=lambda o: make_loop(False, args.no_audio, o))
    d.menu()
    C.note("  鍵在終端機這裡按。")
    for k in keys():
        if not d.dispatch(k):
            break
    if args.cmd == "show":
        d.save(RUNS / "live" / C.now().replace(":", "-"), "session")


if __name__ == "__main__":
    main()
