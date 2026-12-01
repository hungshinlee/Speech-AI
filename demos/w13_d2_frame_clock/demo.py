# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W13 demo 2：一格要多久（投影片 p53–p55；p56、p57 用它的結果）。

Moshi（moshi-mlx）在這台機器上一格一格跑，每一格前後各按一次碼錶：Mimi 編碼、大模型（Temporal Transformer）一步、
小模型（Depth Transformer）的幾步、Mimi 解碼。一格是 80 ms；四樣加起來超過 80 ms，聲音就斷。
Moshi 跑在 moshi-mlx 自己的環境（它釘的 mlx 與共用 .venv 的不相容），由 moshi_worker.py 當子程序；算術在 frame_clock.py。

  show       課堂：兩份權重（4 bit、8 bit）先載好等著，視窗裡單鍵操作。離開時存 runs/live/<時間>/（不進版控）
  rehearse   課前：每一份權重餵同一段錄音，照現場的步調（一格 80 ms）跑到程式自己停為止（這一版是第 4096 格 = 5:27.7，
             Mimi 的位置表走完；frame_clock.codec_stop()）。逐格的時間存 runs/rehearsal/（進版控 = 現場的退路），停在哪一格、為什麼
             記在 rehearsal.json，並匯出到投影片的 json。--minutes N（預設 6，要比 5:27.7 長才撞得到）、--only q4、
             --fast（不等，一格接一格）、--preview（寫到 runs/preview/、不匯出）
  replay     現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵，不載模型
  fetch      下載權重（要網路）→ model.lock。--also bf16 多抓不量化的那一份（15 GB）
  check      課前體檢：moshi-mlx 的環境、注意力看得到哪幾步（小尺寸實測）、每一份權重載不載得起來與一格幾毫秒、
             分開計時本身花多少、音訊裝置 → runs/check.json
  fake       沒有模型也能演練按鍵（畫面標明 FAKE，數字沒有意義）
  selftest   不需要權重：frame_clock.py 的算術、紀錄的讀寫、fake 整條流程；找得到 moshi-mlx 的環境時多跑一次小尺寸實測
  export     runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w13/w13-metrics.json（鍵 demo2）

視窗裡的鍵（順序照投影片 p55 講稿的【操作】）：
  1  開始對話（4 bit；戴耳機）。畫面：每一格花的時間與 80 ms 的紅線。再按一次停
  2  同上，8 bit
  s  一格裡面：大模型一步對小模型的幾步（剛才那一段；沒有就用彩排的）
  m  旁邊的算術：每秒幾步、每一格用掉幾成
  3  整段彩排的曲線（跑到它停）：一格的時間、落後多少、記憶體，與停在哪一格
  4  過了四分鐘：程式讓模型看得到哪一段過去（讀原始碼＋小尺寸實測），一直到它停的那一格；與彩排裡每一段的行為
  a b c  播彩排的三小段：第一分鐘裡、跨過 4:00、停下來之前的最後 20 秒（左：餵進去的聲音；右：Moshi）
  t  表（p55 的五列）     h  選單     q  離開

數字的定義：
  一格的時間      Mimi 編碼 + 語言模型（大模型 + 小模型 + 記帳）+ Mimi 解碼；不含音訊裝置的緩衝
  即時係數        一格的時間 ÷ 80 ms（中位數；另印最差的一格）
  落後            這一格的回答算完的時刻 − 這一格的聲音到齊的時刻。跟得上時約等於一格的時間；跟不上時一路變大
  記憶體          MLX 回報的使用中記憶體（權重 + KV cache），每 25 格讀一次
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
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
import frame_clock as F  # noqa: E402

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
RUNS = HERE / "runs"
REHEARSAL = RUNS / "rehearsal"
LOCK = HERE / "model.lock"
MEDIA = (DEMOS / CFG["paths"]["media"]).resolve()
ASSETS = (DEMOS.parent / "slides" / "assets" / "w13").resolve()
METRICS = ASSETS / "w13-metrics.json"
WORKER = HERE / "moshi_worker.py"

FR = float(CFG["moshi"]["frame_rate"])
FRAME_MS = 1000.0 / FR
FS, HOP = 24000, 1920
ORDER = list(CFG["variants"]["order"])
COL = {"tmp": "#6b6b6b", "dep": "#6c3483", "codec": "#1f4e9c", "limit": "#c0392b", "q4": "#1f4e9c", "q8": "#e08a00", "bf16": "#1f7a4d",
       "all": "#d9ead3", "sliding": "#fff2cc", "stale": "#f4cccc", "mixed": "#fce5cd", "stop": "#333333"}
CODEC = CFG["source_facts"]["codec"]
CODEC_STOP = F.codec_stop(int(CODEC["max_seq_len"]), float(CODEC["transformer_hz"]), FR)   # 推算：第 4096 格的 encode_step 報錯
KIND_ZH = {"all": "全部的過去都看得到", "sliding": "只看得到最近的一段", "stale": "看得到的停在某一格", "mixed": "新的加一段舊的"}
KIND_EN = {"all": "sees all of the past", "sliding": "sees the most recent stretch", "stale": "what it sees stops at one frame", "mixed": "new frames plus an old stretch"}


def vcfg(v: str) -> dict:
    return CFG["variants"][v]


def ms(x, d: int = 1) -> str:
    return "—" if x is None else f"{x:.{d}f}"


# ── moshi-mlx 的環境與權重 ───────────────────────────────────────────────────
def moshi_python() -> str | None:
    p = os.environ.get("MOSHI_PY") or CFG["env"].get("python") or ""
    if p and Path(p).exists():
        return p
    if shutil.which("uv"):
        try:
            d = subprocess.run(["uv", "tool", "dir"], capture_output=True, text=True, timeout=20).stdout.strip()
            cand = Path(d) / "moshi-mlx" / "bin" / "python"
            if cand.exists():
                return str(cand)
        except Exception:
            pass
    return None


def read_lock() -> dict:
    out = {}
    if LOCK.exists():
        for line in LOCK.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                k, v = line.split()[:2]
                out[k] = v
    return out


def weight_files(v: str, download: bool = False) -> dict:
    """三個檔在 HF 快取裡的路徑。離線時只讀快取；找不到就丟例外。"""
    from huggingface_hub import hf_hub_download
    c, rev = vcfg(v), read_lock().get(vcfg(v)["repo"])
    kw = {} if download else {"local_files_only": True}
    get = lambda name: hf_hub_download(c["repo"], name, revision=rev, **kw)  # noqa: E731
    out = {"model": get(c["file"]), "mimi": get(CFG["moshi"]["mimi_file"]), "tokenizer": get(CFG["moshi"]["tokenizer_file"])}
    out["revision"] = Path(out["model"]).parent.name
    out["bytes"] = Path(out["model"]).stat().st_size
    return out


class Worker:
    """一個 moshi_worker.py run 的子程序。events()：到目前為止收到的訊息。"""

    def __init__(self, v: str, source: str, frames: int, out: Path, *, fast=False, split=True, wait_go=False, stream=False):
        py = moshi_python()
        if py is None:
            raise RuntimeError("找不到 moshi-mlx 的環境：uv tool install moshi-mlx==0.3.0（或設 MOSHI_PY）")
        w = weight_files(v)
        self.v, self.out, self.weights = v, out, w
        cmd = [py, str(WORKER), "run", "--variant", v, "--bits", str(vcfg(v)["bits"]), "--model-file", w["model"], "--mimi-file", w["mimi"],
               "--tokenizer-file", w["tokenizer"], "--input", source, "--frames", str(frames), "--out", str(out),
               "--sampler", CFG["moshi"]["sampler"], "--temp", str(CFG["moshi"]["temp"])]
        cmd += (["--fast"] if fast else []) + ([] if split else ["--no-split"]) + (["--wait-go"] if wait_go else []) + (["--stream"] if stream else [])
        out.mkdir(parents=True, exist_ok=True)
        self.err = (out / "worker.log").open("w", encoding="utf-8")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1)
        self.q: queue.Queue = queue.Queue()
        self.ready = self.done = None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.p.stdout:
            if line.startswith("@@"):
                try:
                    self.q.put(json.loads(line[2:]))
                except json.JSONDecodeError:
                    pass
        self.q.put({"ev": "eof"})

    def send(self, word: str) -> None:
        try:
            self.p.stdin.write(word + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass

    def events(self, block: float = 0.0) -> list[dict]:
        out = []
        try:
            if block:
                out.append(self.q.get(timeout=block))
            while True:
                out.append(self.q.get_nowait())
        except queue.Empty:
            pass
        for e in out:
            if e["ev"] == "ready":
                self.ready = e
            elif e["ev"] == "done":
                self.done = e
            elif e["ev"] == "eof" and self.done is None:
                self.done = {"ev": "done", "frames": 0, "crashed": True}
        return out

    def wait(self, what: str, timeout: float, on=None) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            for e in self.events(block=0.5):
                if on:
                    on(e)
            if what == "ready" and self.ready:
                return self.ready
            if self.done:
                if what == "done" and not self.done.get("crashed"):
                    return self.done
                raise RuntimeError(f"子程序沒有跑完（{self.v}）：看 {self.out / 'worker.log'}")
        raise TimeoutError(f"等 {what} 超過 {timeout:.0f} 秒（{self.v}）")

    def close(self) -> None:
        self.send("quit")
        try:
            self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.err.close()


def run_tool(args: list[str], timeout: float = 600) -> dict:
    """moshi_worker.py 的 cachetest／info：回那一筆訊息。"""
    py = moshi_python()
    if py is None:
        raise RuntimeError("找不到 moshi-mlx 的環境")
    r = subprocess.run([py, str(WORKER), *args], capture_output=True, text=True, timeout=timeout)
    for line in r.stdout.splitlines():
        if line.startswith("@@"):
            return json.loads(line[2:])
    raise RuntimeError(f"moshi_worker.py {' '.join(args)} 沒有回訊息：\n{r.stderr[-2000:]}")


# ── 紀錄的讀寫 ───────────────────────────────────────────────────────────────
NUM = ("enc", "tmp", "dep", "rest", "lm", "dec", "lag", "behind", "tok", "out_db", "mem_gb", "c_offset", "c_idx", "c_len")


def read_frames(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    cols = {k: [] for k in head[1:-1]}
    pieces = []
    for line in lines[1:]:
        parts = line.split(",", len(head) - 1)
        for k, val in zip(head[1:-1], parts[1:-1]):
            cols[k].append(float(val) if val != "" else np.nan)
        pieces.append(json.loads(parts[-1]))
    fr = {k: np.array(v, float) for k, v in cols.items()}
    fr["pieces"] = pieces
    return fr


def write_frames(path: Path, fr: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(fr["lm"])
    with path.open("w", encoding="utf-8") as f:
        f.write("i," + ",".join(NUM) + ",piece\n")
        for i in range(n):
            vals = []
            for k in NUM:
                x = fr[k][i] if k in fr else np.nan
                vals.append("" if not np.isfinite(x) else (str(int(x)) if k in ("behind", "tok", "c_offset", "c_idx", "c_len") else f"{x:.3f}"))
            f.write(f"{i}," + ",".join(vals) + "," + json.dumps(fr["pieces"][i], ensure_ascii=False) + "\n")


def cache_check(fr: dict, context: int, max_size: int) -> dict | None:
    """紀錄裡的 KV cache 位置（真的模型跑出來的）對 frame_clock 的推算：第 s 步之後 offset = s + 1、寫入位置在 (s mod max_size) + 1。"""
    if "c_idx" not in fr or not np.isfinite(fr["c_idx"]).any():
        return None
    n = len(fr["lm"])
    s = np.arange(n)
    ok_off = bool((fr["c_offset"] == s + 1).all())
    ok_idx = bool((fr["c_idx"] == (s % max_size) + 1).all())
    return {"frames": n, "offset_as_predicted": ok_off, "write_slot_as_predicted": ok_idx, "buffer_len_max": int(np.nanmax(fr["c_len"])),
            "wrapped": bool(n > max_size)}


def analyse(fr: dict, facts: dict) -> dict:
    n_dep, ctx, mxs = facts["depth_slices"], facts["temporal"]["context"], facts["temporal"]["cache_max_size"]
    n = len(fr["lm"])
    fr["mem_gb"] = fr.get("mem_gb", np.full(n, np.nan))
    summ = F.summarise(fr, FRAME_MS, FR, n_dep, skip=int(CFG["measure"]["skip_frames"]))
    reg = F.regimes(n, ctx, mxs)
    sp = float(CFG["behaviour"]["speak_db"])
    return {"summary": summ, "regimes": F.behaviour(fr["pieces"], fr["out_db"], reg, FR, sp),
            "minutes": F.behaviour(fr["pieces"], fr["out_db"], F.minute_spans(n, FR), FR, sp),
            "cache": cache_check(fr, ctx, mxs), "words": len(F.words_from_pieces(fr["pieces"]))}


def excerpt_spans(total_s: float) -> list[tuple[str, float, float]]:
    """[excerpts] 的 at_s → (鍵, 起, 迄) 秒。負的從結尾往回數；超出整段的略過。"""
    out, L = [], float(CFG["excerpts"]["seconds"])
    for k, at in enumerate(CFG["excerpts"]["at_s"]):
        a = total_s + at if at < 0 else at
        if a >= 0 and a + L <= total_s + 1e-9:
            out.append(("abc"[k], a, a + L))
    return out


def cut_excerpts(session: Path, dest: Path, n_frames: int) -> list[dict]:
    out = []
    if not session.exists():
        return out
    with wave.open(str(session), "rb") as w:
        total, ch = w.getnframes(), w.getnchannels()
        for key, at, to in excerpt_spans(total / FS):
            a, b = int(round(at * FS)), int(round(to * FS))
            w.setpos(a)
            data = w.readframes(b - a)
            name = f"excerpt_{key}.wav"
            with wave.open(str(dest / name), "wb") as o:
                o.setnchannels(ch), o.setsampwidth(2), o.setframerate(FS)
                o.writeframes(data)
            out.append({"key": key, "file": name, "from_s": round(at, 2), "to_s": round(to, 2)})
    return out


def build_input(minutes: float) -> tuple[Path, dict]:
    """餵進去的「使用者」：W13 Demo 1 的三段錄音的使用者聲道（channel 0），中間隔幾秒，接成一圈再重複到夠長。"""
    src = CFG["rehearse"]["clips"]
    gap = np.zeros(int(CFG["rehearse"]["gap_s"] * FS), np.int16)
    parts = []
    for rel in src:
        with wave.open(str((HERE / rel).resolve()), "rb") as w:
            assert w.getframerate() == FS, f"{rel}：要 24 kHz"
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())[:, 0]
        parts += [x, gap]
    loop = np.concatenate(parts)
    need = int(minutes * 60 * FS)
    x = np.tile(loop, int(np.ceil(need / len(loop))))[:need]
    MEDIA.mkdir(parents=True, exist_ok=True)
    path = MEDIA / "input_loop.wav"
    with wave.open(str(path), "wb") as o:
        o.setnchannels(1), o.setsampwidth(2), o.setframerate(FS)
        o.writeframes(x.tobytes())
    return path, {"clips": src, "gap_s": CFG["rehearse"]["gap_s"], "loop_s": len(loop) / FS, "seconds": need / FS,
                  "what": "the user channels of the three W13 Demo 1 recordings (CANDOR turn-taking samples from kyutai/interactivity-alignment-samples), looped"}


# ── 彩排 ─────────────────────────────────────────────────────────────────────
def measure(v: str, source: Path, frames: int, dest: Path, media: Path, *, fast: bool, out=print) -> dict:
    """跑一份權重 frames 格，回這一份的紀錄（frames.csv 等留在 dest，整段的聲音留在 media）。"""
    tmp = media / v
    w = Worker(v, str(source), frames, tmp, fast=fast)
    try:
        r = w.wait("ready", float(CFG["measure"]["load_timeout_s"]))
        out(f"  {vcfg(v)['label']}：載入 {r['load_s']:.1f} s、暖身 {r['warmup_s']:.1f} s、記憶體 {ms(r['mem_gb'], 2)} GB；小模型 {r['facts']['depth_slices']} 步；"
            f"cache {r['facts']['temporal']['cache_class']}（context {r['facts']['temporal']['context']}、最多 {r['facts']['temporal']['cache_max_size']} 格）")
        per = int(round(60 * FR))

        def on(e):
            if e["ev"] == "progress" and e["i"] and e["i"] % per == 0:
                out(f"    第 {e['i'] // per} 分鐘：語言模型 {ms(e['lm'])} ms、落後 {ms(e['lag'])} ms、記憶體 {ms(e['mem'], 2)} GB")

        d = w.wait("done", frames * FRAME_MS / 1000 * (6 if fast else 1.5) + 600, on)
    finally:
        w.close()
    sb = d.get("stopped_by")
    if sb:
        out(f"    {C.BOLD}停在第 {sb['frame']} 格（{F.mmss(sb['frame'], FR)}）{C.RESET}：{sb['stage']}——{sb['error']}")
        out(f"    推算：{CODEC['impl']} 的 Mimi 位置表 {CODEC['max_seq_len']} 步 ÷ {CODEC['transformer_hz'] / FR:g} 步一格 = 第 {CODEC_STOP} 格"
            f"（{F.mmss(CODEC_STOP, FR)}）{'——一樣' if sb['frame'] == CODEC_STOP else C.RED + '——不一樣' + C.RESET}")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("frames.csv", "tokens.npz"):
        shutil.copyfile(tmp / name, dest / name)
    fr = read_frames(dest / "frames.csv")
    rec = {"label": vcfg(v)["label"], "repo": vcfg(v)["repo"], "file": vcfg(v)["file"], "revision": w.weights["revision"], "bytes": w.weights["bytes"],
           "bits": vcfg(v)["bits"], "paced": not fast, "load_s": r["load_s"], "warmup_s": r["warmup_s"], "mem_loaded_gb": r["mem_gb"],
           "mem_end_gb": d.get("mem_gb"), "mem_peak_gb": d.get("mem_peak_gb"), "facts": r["facts"], "versions": r["versions"],
           "frames_asked": frames, "stopped_by": sb, "codec_stop_predicted": CODEC_STOP,
           **analyse(fr, r["facts"]), "excerpts": cut_excerpts(tmp / "session.wav", dest, len(fr["lm"]))}
    return rec


def rehearse(minutes: float, only: list[str] | None, fast: bool, preview: bool) -> None:
    dest = RUNS / "preview" if preview else REHEARSAL
    dest.mkdir(parents=True, exist_ok=True)
    out = Out()
    frames = int(round(minutes * 60 * FR))
    source, inp = build_input(minutes)
    out.banner(f"彩排：每一份權重最多 {minutes:g} 分鐘（{frames} 格），{'全速' if fast else '照現場的步調'}，跑到程式自己停為止"
               f"（推算停在第 {CODEC_STOP} 格 = {F.mmss(CODEC_STOP, FR)}）；輸入 {source.name}")
    old = json.loads((dest / "rehearsal.json").read_text(encoding="utf-8")) if (dest / "rehearsal.json").exists() else {}
    store = {"created": C.now(), "frame_ms": FRAME_MS, "frame_rate": FR, "input": inp, "minutes": minutes, "order": [], "variants": {},
             "config": {"sampler": CFG["moshi"]["sampler"], "temp": CFG["moshi"]["temp"], "skip_frames": CFG["measure"]["skip_frames"],
                        "speak_db": CFG["behaviour"]["speak_db"]}}
    todo = only or ORDER
    for v in ORDER + [x for x in todo if x not in ORDER]:
        if v not in todo:
            if v in old.get("variants", {}):
                store["variants"][v] = old["variants"][v]
                store["order"].append(v)
            continue
        try:
            store["variants"][v] = measure(v, source, frames, dest / v, MEDIA / ("preview" if preview else "rehearsal"), fast=fast, out=out)
            store["order"].append(v)
        except Exception as e:                           # 一份跑不起來（例如 8 bit 沒有抓）不擋另一份；照實記
            out(f"  {C.RED}{v} 沒有跑完：{e}{C.RESET}")
            store["variants"][v] = {"label": vcfg(v)["label"], "failed": rel_paths(str(e))}
            store["order"].append(v)
    (dest / "rehearsal.json").write_text(json.dumps(store, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    d = Demo(out, store, dest, tag="")
    d.use_agg()
    for key, name in (("3", "whole_run"), ("4", "past_four_minutes"), ("s", "split"), ("t", "table")):
        d.key(key)
        d.save(dest / f"{name}.png")
    d.key("m")
    (dest / "transcript.txt").write_text(out.text(), encoding="utf-8")
    if not preview:
        export()


# ── 畫面 ─────────────────────────────────────────────────────────────────────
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


class Demo:
    """store：rehearse() 寫的那一份（或 fake 的）。folder：frames.csv 與三小段聲音所在。live：課堂上剛跑的那一段。"""

    def __init__(self, out: Out, store: dict, folder: Path, tag: str = "", workers: dict | None = None, live_dir: Path | None = None,
                 live_input: str = "mic"):
        self.out, self.store, self.folder, self.tag = out, store, folder, tag
        self.workers = workers or {}
        self.live_dir, self.live_input = live_dir, live_input
        self.fig = self.plt = self.timer = None
        self.frames_cache: dict[str, dict] = {}
        self.live: dict[str, dict] = {}                  # v → analyse() 的結果（剛跑完的）
        self.live_fr: dict[str, dict] = {}
        self.running: str | None = None
        self.buf: dict[str, list] = {}
        self.panel = "idle"
        self.plot_only = False

    # 資料
    def vs(self) -> list[str]:
        return [v for v in self.store["order"] if "summary" in self.store["variants"][v]]

    def rec(self, v: str) -> dict:
        return self.store["variants"][v]

    def frames(self, v: str) -> dict | None:
        if v not in self.frames_cache:
            p = self.folder / v / "frames.csv"
            self.frames_cache[v] = read_frames(p) if p.exists() else None
        return self.frames_cache[v]

    def facts(self) -> dict:
        for v in self.vs():
            return self.rec(v)["facts"]
        for w in self.workers.values():
            if w.ready:
                return w.ready["facts"]
        return CFG["source_facts"]

    # 視窗
    def open(self) -> None:
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.rcParams["keymap.save"], plt.rcParams["keymap.quit"], plt.rcParams["keymap.fullscreen"] = [], [], []
        plt.rcParams["keymap.yscale"], plt.rcParams["keymap.xscale"], plt.rcParams["keymap.pan"], plt.rcParams["keymap.home"] = [], [], [], []
        self.fig = plt.figure(figsize=(CFG["display"]["fig_w"], CFG["display"]["fig_h"]))
        self.fig.canvas.mpl_connect("key_press_event", lambda e: self.key(e.key))
        self.timer = self.fig.canvas.new_timer(interval=int(CFG["display"]["refresh_ms"]))
        self.timer.add_callback(self.tick)
        self.timer.start()
        self.draw_idle()

    def use_agg(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.plt = plt
        self.fig = plt.figure(figsize=(CFG["display"]["fig_w"], CFG["display"]["fig_h"]))

    def save(self, path: Path) -> None:
        if self.fig is not None:
            self.fig.savefig(path, dpi=110)

    def begin(self, title: str):
        if self.fig is None:
            return None
        self.fig.clf()
        self.fig.suptitle(("[%s]  " % self.tag if self.tag else "") + title, fontsize=15, x=0.02, ha="left", weight="bold")
        return self.fig

    def end(self) -> None:
        if self.fig is not None:
            self.fig.canvas.draw_idle()

    def draw_idle(self) -> None:
        if self.begin("Demo 2 · how long does one frame take?") is None:
            return
        ax = self.fig.add_axes([0.05, 0.1, 0.9, 0.75])
        ax.axis("off")
        ax.text(0, 0.9, "1  talk to Moshi, 4-bit weights      2  8-bit weights      (press again to stop)", fontsize=15)
        ax.text(0, 0.72, "s  inside one frame      m  the arithmetic", fontsize=15)
        ax.text(0, 0.54, "3  the whole run, until it stops      4  past four minutes      a b c  listen", fontsize=15)
        ax.text(0, 0.36, "t  the table      h  menu      q  quit", fontsize=15)
        ax.text(0, 0.1, f"one frame = {FRAME_MS:.0f} ms", fontsize=22, color=COL["limit"], weight="bold")
        self.end()

    # 鍵
    def key(self, k: str | None) -> bool:
        if k in ("1", "2"):
            i = int(k) - 1
            order = self.store["order"] or ORDER
            if i < len(order):
                self.toggle_live(order[i])
        elif k == "s":
            self.panel_split()
        elif k == "m":
            self.panel_arith()
        elif k == "3":
            self.panel_run()
        elif k == "4":
            self.panel_window()
        elif k in ("a", "b", "c"):
            self.play(k)
        elif k == "t":
            self.panel_table()
        elif k == "h":
            self.menu()
        elif k == "q":
            self.stop_live()
            if self.plt is not None and self.timer is not None:
                self.plt.close(self.fig)
            return False
        return True

    def menu(self) -> None:
        self.out.banner("鍵")
        self.out("  1 對話（4 bit）  2 對話（8 bit）  再按一次停     s 一格裡面  m 算術")
        self.out("  3 整段彩排（跑到它停）  4 過了四分鐘  a b c 聽三小段     t 表  h 選單  q 離開")

    # 1、2 ── 現場
    def toggle_live(self, v: str) -> None:
        if self.running == v:
            self.stop_live()
            return
        if self.running:
            self.stop_live()
        w = self.workers.get(v)
        lab = vcfg(v)["label"]
        if w is None:
            self.replay_live(v)
            return
        if w.done:
            self.out(f"  {lab} 那一個子程序已經結束（{'沒有跑起來，看 ' + str(w.out / 'worker.log') if w.done.get('crashed') else '跑過一次了；重開 demo 可以再跑'}）")
            return
        if not w.ready:
            self.out(f"  {lab} 還在載入……")
            try:
                w.wait("ready", float(CFG["measure"]["load_timeout_s"]))
            except Exception as e:
                self.out(f"  {C.RED}{lab} 載不起來：{e}{C.RESET}")
                return
        self.out.banner(f"{'1' if (self.store['order'] or ORDER).index(v) == 0 else '2'}  對話：{lab}（一格 {FRAME_MS:.0f} ms；再按一次停）")
        self.running, self.buf[v], self.panel = v, [], "live"
        self.words_line = ""
        w.send("go")
        if self.fig is None:                             # 沒有視窗：跑設定的秒數就停
            t_end = time.time() + float(CFG["live"]["no_plot_seconds"])
            while time.time() < t_end and not w.done:
                self.tick()
                time.sleep(0.2)
            self.stop_live()

    def tick(self) -> None:
        v = self.running
        if v is None:
            return
        w = self.workers[v]
        new = [e for e in w.events() if e["ev"] == "frame"]
        for e in new:
            if e["piece"]:
                sys.stdout.write(e["piece"].replace("▁", " "))
                sys.stdout.flush()
        self.buf[v] += new
        if w.done:
            self.stop_live()
        elif new:
            self.draw_live(v)

    def stop_live(self) -> None:
        v, self.running = self.running, None
        if v is None:
            return
        w = self.workers[v]
        w.send("stop")
        try:
            w.wait("done", 60)
        except Exception as e:
            self.out(f"\n  {C.RED}{e}{C.RESET}")
            return
        print()
        p = w.out / "frames.csv"
        if p.exists() and w.done.get("frames", 0) > 5:
            fr = read_frames(p)
            self.live_fr[v], self.live[v] = fr, analyse(fr, w.ready["facts"])
            self.report_live(v, w.done)
        self.draw_live(v, final=True)

    def report_live(self, v: str, done: dict) -> None:
        s, o = self.live[v]["summary"], self.out
        o(f"  {vcfg(v)['label']}：{s['frames']} 格 = {s['seconds']:.1f} 秒")
        o(f"  一格的時間  中位數 {ms(s['total']['median'])} ms、最差 {ms(s['total']['max'])} ms（期限 {FRAME_MS:.0f} ms）；超過期限 {s['over_deadline']} 格")
        o(f"  即時係數    {ms(s['rtf_median'], 2)}（最差的一格 {ms(s['rtf_worst'], 2)}）")
        o(f"  落後        中位數 {ms(s['lag']['median'])} ms、最大 {ms(s['lag']['max'])} ms；輸出斷了 {done.get('underruns', 0)} 次；記憶體 {ms(done.get('mem_gb'), 2)} GB")
        sb = done.get("stopped_by")
        if sb:
            o(f"  {C.RED}程式自己停了：第 {sb['frame']} 格（{F.mmss(sb['frame'], FR)}），{sb['stage']}——{sb['error']}{C.RESET}")

    def replay_live(self, v: str) -> None:
        """沒有子程序（replay／fake）：把彩排的頭幾十秒畫出來。"""
        fr = self.frames(v) if v in self.vs() else None
        if fr is None:
            self.out(f"  沒有 {vcfg(v)['label']} 的紀錄")
            return
        n = int(CFG["live"]["window_s"] * FR)
        self.out.banner(f"{vcfg(v)['label']}：彩排的頭 {CFG['live']['window_s']:g} 秒（不是現場）")
        self.buf[v] = [{"i": i, "enc": fr["enc"][i], "tmp": fr["tmp"][i], "dep": fr["dep"][i], "lm": fr["lm"][i], "dec": fr["dec"][i],
                        "lag": fr["lag"][i], "piece": fr["pieces"][i]} for i in range(min(n, len(fr["lm"])))]
        self.out("  " + "".join(p.replace("▁", " ") for p in fr["pieces"][:n]).strip())
        s = self.rec(v)["summary"]
        self.out(f"  整段彩排：一格的時間中位數 {ms(s['total']['median'])} ms、最差 {ms(s['total']['max'])} ms；即時係數 {ms(s['rtf_median'], 2)}")
        self.draw_live(v, final=True, note="rehearsal, first %g s" % CFG["live"]["window_s"])

    def draw_live(self, v: str, final: bool = False, note: str = "") -> None:
        buf = self.buf.get(v) or []
        if not buf or self.begin(f"{vcfg(v)['label']} · one frame, timed" + (f"   ({note})" if note else "")) is None:
            return
        n = int(CFG["live"]["window_s"] * FR)
        b = buf if final and len(buf) <= 4 * n else buf[-n:]
        t = np.array([e["i"] for e in b]) / FR
        f = lambda k: np.array([np.nan if e.get(k) is None else e[k] for e in b], float)  # noqa: E731
        codec, tmp, dep, lm = f("enc") + f("dec"), f("tmp"), f("dep"), f("lm")
        ax = self.fig.add_axes([0.07, 0.14, 0.62, 0.72])
        if np.isfinite(tmp).any():
            ax.stackplot(t, np.nan_to_num(tmp), np.nan_to_num(dep), np.nan_to_num(lm - tmp - dep + codec), colors=[COL["tmp"], COL["dep"], COL["codec"]],
                         labels=["large model, 1 step", f"small model, {self.facts()['depth_slices']} steps", "codec + bookkeeping"], alpha=0.9)
        else:
            ax.plot(t, lm + codec, color=COL["tmp"], label="one frame")
        ax.axhline(FRAME_MS, color=COL["limit"], lw=2.5)
        ax.text(t[0], FRAME_MS + 1.5, f"{FRAME_MS:.0f} ms: the deadline", color=COL["limit"], fontsize=13, weight="bold")
        tot = lm + codec
        ax.set_ylim(0, max(FRAME_MS * 1.25, float(np.nanmax(tot)) * 1.1))
        ax.set_xlabel("seconds into the conversation", fontsize=13)
        ax.set_ylabel("ms per frame", fontsize=13)
        ax.legend(loc="upper right", fontsize=12)
        ax.tick_params(labelsize=12)
        all_tot = np.array([e["enc"] + e["lm"] + e["dec"] for e in buf[int(CFG["measure"]["skip_frames"]):]] or [np.nan])
        lag = np.array([np.nan if e.get("lag") is None else e["lag"] for e in buf], float)
        ax2 = self.fig.add_axes([0.72, 0.14, 0.26, 0.72])
        ax2.axis("off")
        med = float(np.nanmedian(all_tot))
        rows = [("frames", f"{len(buf)}"), ("median", f"{med:.1f} ms"), ("worst", f"{np.nanmax(all_tot):.1f} ms"),
                ("real-time factor", f"{med / FRAME_MS:.2f}"), ("over the deadline", f"{int((all_tot > FRAME_MS).sum())}"),
                ("behind (median)", "—" if not np.isfinite(lag).any() else f"{np.nanmedian(lag):.0f} ms")]
        for i, (a, c) in enumerate(rows):
            ax2.text(0, 0.95 - i * 0.14, a, fontsize=14, color="#555")
            ax2.text(0, 0.89 - i * 0.14, c, fontsize=20, weight="bold")
        self.end()

    # s ── 一格裡面
    def source(self) -> tuple[dict, str]:
        """有剛跑完的現場就用現場的，沒有用彩排的。"""
        if self.live:
            return {v: self.live[v]["summary"] for v in self.live}, "live"
        return {v: self.rec(v)["summary"] for v in self.vs()}, "rehearsal"

    def panel_split(self) -> None:
        S, where = self.source()
        o, nd = self.out, self.facts()["depth_slices"]
        o.banner(f"s  一格裡面（{'剛才那一段' if where == 'live' else '彩排'}；中位數，ms）")
        if not S:
            o("  還沒有資料：先按 1，或先彩排")
            return
        o(f"  {'':8s}{'大模型 1 步':>12s}{'小模型 ' + str(nd) + ' 步':>12s}{'每一步':>10s}{'Mimi 編碼':>11s}{'Mimi 解碼':>11s}{'合計':>9s}")
        for v, s in S.items():
            if "tmp" not in s:
                o(f"  {vcfg(v)['label']:8s}（沒有分開計時）  語言模型 {ms(s['lm']['median'])}  合計 {ms(s['total']['median'])}")
                continue
            o(f"  {vcfg(v)['label']:8s}{ms(s['tmp']['median']):>14s}{ms(s['dep']['median']):>14s}{ms(s['dep_per_step_median'], 2):>12s}"
              f"{ms(s['enc']['median']):>13s}{ms(s['dec']['median']):>13s}{ms(s['total']['median']):>11s}")
            o(f"  {'':8s}大模型佔語言模型的 {100 * s['tmp_share_of_lm']:.0f}%；小模型一步是大模型一步的 1/{s['tmp']['median'] / s['dep_per_step_median']:.0f}")
        if self.begin(f"Inside one frame (median, {where})") is None:
            return
        ax = self.fig.add_axes([0.16, 0.16, 0.8, 0.66])
        ys = []
        for i, (v, s) in enumerate(S.items()):
            if "tmp" not in s:
                continue
            x = 0.0
            for val, col, lab in ((s["enc"]["median"], COL["codec"], "Mimi in"), (s["tmp"]["median"], COL["tmp"], "large model: 1 step"),
                                  (s["dep"]["median"], COL["dep"], f"small model: {nd} steps"), (s["dec"]["median"], COL["codec"], "Mimi out")):
                ax.barh(i, val, left=x, color=col, edgecolor="white", height=0.55)
                if val > 3:
                    ax.text(x + val / 2, i, f"{lab}\n{val:.1f} ms", ha="center", va="center", color="white", fontsize=12, weight="bold")
                x += val
            ys.append((i, vcfg(v)["label"]))
        ax.axvline(FRAME_MS, color=COL["limit"], lw=2.5)
        ax.text(FRAME_MS, len(ys) - 0.45, f" {FRAME_MS:.0f} ms", color=COL["limit"], fontsize=14, weight="bold", ha="left")
        ax.set_yticks([i for i, _ in ys], [l for _, l in ys], fontsize=15)
        ax.set_xlim(0, FRAME_MS * 1.15)
        ax.set_ylim(-0.6, max(len(ys), 1) - 0.2)
        ax.invert_yaxis()
        ax.set_xlabel("ms", fontsize=13)
        ax.tick_params(axis="x", labelsize=12)
        self.end()

    # m ── 算術
    def panel_arith(self) -> None:
        S, where = self.source()
        o, nd = self.out, self.facts()["depth_slices"]
        b = F.budget(FR, nd)
        o.banner("m  旁邊的算術")
        o(f"  每秒 {FR:g} 格 → 一格 {b['frame_ms']:.0f} ms。每秒：大模型 {b['temporal_steps_per_s']:g} 步、小模型 {FR:g} × {nd} = {b['depth_steps_per_s']:g} 步。")
        o("  （文字 token 不是小模型寫的：大模型的輸出過一個線性層就是它。小模型的每一步寫一個語音 token。）")
        for v, s in S.items():
            if "tmp" not in s:
                continue
            per_s = FR * (s["tmp"]["median"] + s["dep"]["median"])
            o(f"  {vcfg(v)['label']}（{where}）：{FR:g} × {ms(s['tmp']['median'])} + {b['depth_steps_per_s']:g} × {ms(s['dep_per_step_median'], 2)} = 每秒 {per_s:.0f} ms 在算"
              f"；加上 Mimi，每一格用掉 {100 * s['total']['median'] / FRAME_MS:.0f}% 的期限")

    # 停在哪一格
    def stopped(self, v: str) -> dict | None:
        return self.rec(v).get("stopped_by")

    def wall(self) -> tuple[int, bool]:
        """畫圖用的那一格：彩排記下的停止格（有的話），否則推算的。第二個值：是不是量到的。"""
        for v in self.vs():
            if self.stopped(v):
                return int(self.stopped(v)["frame"]), True
        return CODEC_STOP, False

    # 3 ── 整段彩排，跑到它停
    def panel_run(self) -> None:
        o, vs = self.out, self.vs()
        o.banner("3  整段彩排（跑到它停）：一格的時間、落後、記憶體")
        if not vs:
            o("  還沒有彩排的紀錄")
            return
        for v in vs:
            r = self.rec(v)
            pm = r["summary"]["per_minute"]
            o(f"  {r['label']}（{'照現場的步調' if r['paced'] else '全速'}；{r['summary']['frames']} 格 = {F.mmss(r['summary']['frames'], FR)}）")
            o("    分鐘      " + "".join(f"{m['minute']:>7d}" for m in pm))
            o("    一格 ms   " + "".join(f"{ms(m['total_median']):>7s}" for m in pm))
            o("    最差 ms   " + "".join(f"{ms(m['total_max'], 0):>7s}" for m in pm))
            o("    落後 ms   " + "".join(f"{ms(m['lag_median'], 0):>7s}" for m in pm))
            o("    記憶 GB   " + "".join(f"{ms(m.get('mem_gb'), 2):>7s}" for m in pm))
            sb = self.stopped(v)
            o(f"    停在第 {sb['frame']} 格（{F.mmss(sb['frame'], FR)}）：{sb['stage']}——{sb['error']}" if sb else "    沒有自己停（跑滿了要求的格數）")
        fa = self.facts()["temporal"]
        wall, measured = self.wall()
        o(f"  直線：{F.mmss(fa['context'], FR)} 歷史到 {fa['context']} 格（訓練的 context）；{F.mmss(wall, FR)} 程式停了"
          f"（{'量到的' if measured else '推算的'}：{CODEC['impl']} 的 Mimi 位置表 {CODEC['max_seq_len']} 步、一格走 {CODEC['transformer_hz'] / FR:g} 步"
          f"——大模型的緩衝區 {fa['cache_max_size']} 格也在這一格寫滿）")
        if self.begin("The whole run, until it stops: time per frame, how far behind, memory") is None:
            return
        ax = self.fig.add_axes([0.07, 0.44, 0.9, 0.42])
        ax2 = self.fig.add_axes([0.07, 0.1, 0.41, 0.24])
        ax3 = self.fig.add_axes([0.56, 0.1, 0.41, 0.24])
        top = FRAME_MS * 1.2
        for v in vs:
            fr = self.frames(v)
            if fr is None:
                continue
            tot = fr["enc"] + fr["lm"] + fr["dec"]
            x = np.arange(len(tot)) / FR / 60
            ax.plot(x, tot, color=COL.get(v, "#444"), lw=0.4, alpha=0.3)
            bx, by = F.bins(tot, int(CFG["display"]["bin_frames"]))
            ax.plot(bx / FR / 60, by, color=COL.get(v, "#444"), lw=2.6, label=self.rec(v)["label"])
            top = max(top, float(np.nanpercentile(tot, 99.5)) * 1.1)
            lx, ly = F.bins(fr["lag"], int(CFG["display"]["bin_frames"]))
            ax2.plot(lx / FR / 60, ly, color=COL.get(v, "#444"), lw=2)
            m = np.isfinite(fr["mem_gb"])
            ax3.plot(x[m], fr["mem_gb"][m], color=COL.get(v, "#444"), lw=2)
        ax.axhline(FRAME_MS, color=COL["limit"], lw=2.5)
        xmax = max([self.rec(v)["summary"]["frames"] for v in vs] + [wall]) / FR / 60 + 0.25
        for a in (ax, ax2, ax3):
            a.axvline(fa["context"] / FR / 60, color="#888", ls="--", lw=1.2)
            a.axvline(wall / FR / 60, color=COL["stop"], lw=2.2)
            if a is ax:
                a.text(fa["context"] / FR / 60, top * 0.97, " history = training context", fontsize=11, color="#555", va="top")
                a.text(wall / FR / 60, top * 0.97, f"stops: {F.mmss(wall, FR)} ", fontsize=12, color=COL["stop"], va="top", ha="right", weight="bold")
            a.tick_params(labelsize=11)
            a.set_xlim(0, xmax)
        ax.set_ylim(0, top)
        ax.set_ylabel("ms per frame", fontsize=13)
        ax.legend(loc="lower right", fontsize=13)
        ax2.set_ylabel("behind (ms)", fontsize=12)
        ax2.set_xlabel("minutes", fontsize=12)
        ax3.set_ylabel("memory (GB)", fontsize=12)
        ax3.set_xlabel("minutes", fontsize=12)
        self.end()

    # 4 ── 過了四分鐘
    def panel_window(self) -> None:
        o, fa = self.out, self.facts()["temporal"]
        ctx, mxs = fa["context"], fa["cache_max_size"]
        n, measured = self.wall()                        # 這個程式走到的最後一格（2026-12-01 起：停在那裡就是結果）
        reg = F.regimes(n, ctx, mxs)
        o.banner("4  過了四分鐘：程式讓模型看得到哪一段過去")
        o(f"  讀 moshi-mlx 的原始碼：大模型的 KV cache 是 {fa['cache_class']}，最多留 {mxs} 格；每一步的注意力只取緩衝區最後面的 {ctx} + 1 格。")
        for r in reg:
            o(f"    {F.mmss(r['a'], FR):>7s} – {F.mmss(r['b'], FR):>7s}  {KIND_ZH[r['kind']]}")
        o(f"    {F.mmss(n, FR):>7s}            程式停了（{'彩排量到的' if measured else '推算的'}）：Mimi（{CODEC['impl']}）的位置表走完")
        if n <= mxs:
            o(f"  大模型的緩衝區也是在第 {mxs} 格寫滿——同一格。寫滿之後怎麼覆蓋，這個程式走不到。")
        o("  （模型每一格仍然從輸入拿到上一格的 token；滑動視窗切掉的是用注意力回頭看的那一部分。）")
        for v in self.vs():
            c = self.rec(v).get("cache")
            if c:
                o(f"  {self.rec(v)['label']} 彩排時記下的 cache 位置：offset {'如推算' if c['offset_as_predicted'] else '與推算不同'}、"
                  f"寫入的格 {'如推算' if c['write_slot_as_predicted'] else '與推算不同'}；緩衝區最長 {c['buffer_len_max']} 格")
        for v in self.vs():
            o(f"  {self.rec(v)['label']} 每一段的行為（描述；輸入是同一圈錄音重複播）：")
            for r in self.rec(v)["regimes"]:
                o(f"    {F.mmss(r['a'], FR):>7s} – {F.mmss(r['b'], FR):>7s}  {KIND_ZH[r['kind']]:<12s} 每分鐘 {r['words_per_min']:.0f} 個詞、"
                  f"出聲 {100 * r['speaking_share']:.0f}%、三個詞一組重複 {('%.0f%%' % (100 * r['repeated_trigram_share'])) if r['repeated_trigram_share'] is not None else '—'}")
        if self.begin("Past four minutes: which part of the past can the model look back at?") is None:
            return
        xmax = n / FR / 60 + 0.5
        ax = self.fig.add_axes([0.07, 0.4, 0.55, 0.47])
        step = max(1, n // 600)
        for s in range(0, n, step):
            a = F.attended(s, ctx, mxs)
            brk = np.nonzero(np.diff(a) > 1)[0]
            for seg in np.split(a, brk + 1):
                ax.plot([s / FR / 60] * 2, [seg[0] / FR / 60, seg[-1] / FR / 60], color="#3d6fb6", lw=1.6, solid_capstyle="butt")
        ax.plot([0, n / FR / 60], [0, n / FR / 60], color="black", lw=1)
        for r in reg:
            ax.axvspan(r["a"] / FR / 60, r["b"] / FR / 60, color=COL[r["kind"]], alpha=0.55, lw=0)
        ax.axvspan(n / FR / 60, xmax, color="#bbbbbb", alpha=0.5, lw=0)
        ax.axvline(n / FR / 60, color=COL["stop"], lw=3)
        ax.text(n / FR / 60 + 0.05, 0.5 * n / FR / 60, "the program\nstops here", fontsize=12, color=COL["stop"], weight="bold", va="center")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, xmax)
        ax.set_xlabel("now (minutes into the conversation)", fontsize=13)
        ax.set_ylabel("the past it attends to (minutes)", fontsize=13)
        ax.tick_params(labelsize=11)
        ax.text(0.02, 0.95, "black line: now", transform=ax.transAxes, fontsize=11, va="top")
        axl = self.fig.add_axes([0.66, 0.4, 0.32, 0.47])
        axl.axis("off")
        rows = [(COL[r["kind"]], f"{F.mmss(r['a'], FR)} – {F.mmss(r['b'], FR)}", KIND_EN[r["kind"]]) for r in reg[:5]]
        rows.append((COL["stop"], f"{F.mmss(n, FR)}  ({'measured' if measured else 'predicted'})", "stops: the codec's position table ends"))
        for i, (col, a_, b_) in enumerate(rows):
            axl.add_patch(self.plt.Rectangle((0, 0.9 - i * 0.16), 0.07, 0.09, color=col, transform=axl.transAxes))
            axl.text(0.1, 0.945 - i * 0.16, a_, fontsize=13, weight="bold", va="center")
            axl.text(0.1, 0.885 - i * 0.16, b_, fontsize=12, va="center", color="#444")
        axl.text(0, 0.0, f"moshi-mlx {self.versions().get('moshi-mlx', '')}: buffer {mxs} frames, attention takes the last {ctx} + 1\n"
                 f"{CODEC['impl']}: {CODEC['max_seq_len']} positions at {CODEC['transformer_hz']:g} Hz = {CODEC_STOP} frames", fontsize=10.5, color="#555")
        axb = self.fig.add_axes([0.07, 0.09, 0.9, 0.2])
        w = 0.8 / max(len(self.vs()), 1)
        for j, v in enumerate(self.vs()):
            mins = self.rec(v)["minutes"]
            axb.bar([m["a"] / FR / 60 + 0.1 + j * w for m in mins], [m["words_per_min"] for m in mins], width=w, align="edge", color=COL.get(v, "#444"),
                    label=self.rec(v)["label"])
        axb.set_xlim(0, xmax)
        axb.axvline(n / FR / 60, color=COL["stop"], lw=2.2)
        axb.set_ylabel("words a minute", fontsize=12)
        axb.set_xlabel("minutes", fontsize=12)
        axb.tick_params(labelsize=11)
        if self.vs():
            axb.legend(fontsize=11, loc="upper right")
        self.end()

    def versions(self) -> dict:
        for v in self.vs():
            return self.rec(v).get("versions", {})
        return {}

    # a b c ── 聽
    def play(self, k: str) -> None:
        for v in self.vs():
            for e in self.rec(v).get("excerpts", []):
                if e["key"] == k and (self.folder / v / e["file"]).exists():
                    self.out(f"  播 {self.rec(v)['label']} 彩排的 {F.mmss(e['from_s'] * FR, FR)} – {F.mmss(e['to_s'] * FR, FR)}（左：餵進去的聲音；右：Moshi）")
                    C.play(self.folder / v / e["file"])
                    return
        self.out(f"  沒有 {k} 那一小段（還沒彩排，或這台機器上沒有那個檔——三小段不進版控）")

    # t ── 表
    def table_rows(self) -> tuple[list[str], list[list[str]]]:
        vs = self.vs()
        head = [""] + [self.rec(v)["label"] for v in vs]
        g = lambda v: self.rec(v)["summary"]  # noqa: E731

        def mins(v):
            pm = {m["minute"]: m for m in g(v)["per_minute"]}
            return " · ".join(ms(pm[k]["total_median"]) if k in pm else "—" for k in (1, 3, 5)) + " ms"

        def ran(v):
            sb = self.stopped(v)
            return f"{F.mmss(g(v)['frames'], FR)}, then it stops" if sb else f"{F.mmss(g(v)['frames'], FR)} (did not stop)"

        rows = [["time for one frame (median · worst)"] + [f"{ms(g(v)['total']['median'])} · {ms(g(v)['total']['max'])} ms" for v in vs],
                ["real-time factor: that time ÷ 80 ms"] + [f"{ms(g(v)['rtf_median'], 2)} · {ms(g(v)['rtf_worst'], 2)}" for v in vs],
                ["memory in use: loaded → when it stops"] + [f"{ms(self.rec(v)['mem_loaded_gb'], 1)} → {ms(self.rec(v)['mem_end_gb'], 1)} GB" for v in vs],
                ["time per frame at minute 1 · 3 · 5"] + [mins(v) for v in vs],
                ["how long it ran"] + [ran(v) for v in vs]]
        return head, rows

    def panel_table(self) -> None:
        o = self.out
        o.banner("t  表（p55）")
        if not self.vs():
            o("  還沒有彩排的紀錄")
            return
        head, rows = self.table_rows()
        o("  " + f"{head[0]:<40s}" + "".join(f"{h:>36s}" for h in head[1:]))
        for r in rows:
            o("  " + f"{r[0]:<40s}" + "".join(f"{c:>36s}" for c in r[1:]))
        for v in self.store["order"]:
            if "failed" in self.rec(v):
                o(f"  {self.rec(v)['label']}：沒有跑完——{self.rec(v)['failed']}")
            elif self.stopped(v):
                sb = self.stopped(v)
                o(f"  {self.rec(v)['label']}：停在第 {sb['frame']} 格（{F.mmss(sb['frame'], FR)}），{sb['stage']}——{sb['error']}")
        if self.begin("Demo 2 — one frame, timed (rehearsal)") is None:
            return
        ax = self.fig.add_axes([0.03, 0.08, 0.94, 0.78])
        ax.axis("off")
        tb = ax.table(cellText=rows, colLabels=head, loc="center", cellLoc="left", colWidths=[0.4] + [0.6 / max(len(head) - 1, 1)] * (len(head) - 1))
        tb.auto_set_font_size(False)
        tb.set_fontsize(14)
        tb.scale(1, 3.0)
        self.end()


# ── fetch / check / export ───────────────────────────────────────────────────
def fetch(also: list[str]) -> None:
    from huggingface_hub import HfApi
    C.banner("fetch：權重（要網路）")
    lock = read_lock()
    for v in ORDER + [x for x in also if x not in ORDER]:
        c = vcfg(v)
        if c["repo"] not in lock:
            lock[c["repo"]] = HfApi().model_info(c["repo"]).sha
            LOCK.write_text("# 由 ./present.sh fetch 寫。一行一個 repo 與它的 commit。\n" + "".join(f"{k} {s}\n" for k, s in sorted(lock.items())), encoding="utf-8")
        w = weight_files(v, download=True)
        print(f"  {c['label']:6s} {c['repo']} @ {w['revision'][:8]}  {c['file']}  {w['bytes'] / 2**30:.2f} GiB")
    print("  moshi-mlx 的環境：", moshi_python() or f"{C.RED}找不到——uv tool install moshi-mlx==0.3.0{C.RESET}")


def check(no_audio: bool, frames: int) -> None:
    C.banner("check：moshi-mlx 的環境、注意力的窗、每一份權重、音訊裝置")
    rep: dict = {"created": C.now(), "moshi_python": moshi_python(), "variants": {}}
    info = run_tool(["info"])["versions"]
    rep["versions"] = info
    print("  環境：" + "、".join(f"{k} {v}" for k, v in info.items() if k not in ("platform", "machine")))
    print(f"        {info['platform']}")
    ct = run_tool(["cachetest"])
    rep["cachetest"] = {k: ct[k] for k in ("context", "max_size", "steps", "ok", "mismatched_steps", "cache_class", "never_seen_by_any_later_step")}
    print(f"  注意力的窗（{ct['cache_class']}，小尺寸：context {ct['context']}、緩衝區 {ct['max_size']}、{ct['steps']} 步，逐步擾動輸入）："
          f"{'與 frame_clock.attended() 逐步相等' if ct['ok'] else C.RED + '不相等：' + str(ct['mismatched_steps'][:10]) + C.RESET}")
    ns, runs = ct["never_seen_by_any_later_step"], []
    for j in ns:
        if runs and j == runs[-1][1] + 1:
            runs[-1][1] = j
        else:
            runs.append([j, j])
    print("    後面再也沒有任何一步看得到的：" + ("、".join(f"第 {a}–{b} 步" for a, b in runs) if runs else "沒有")
          + f"（推算：緩衝區寫滿後的頭 {ct['max_size'] - ct['context'] - 1} 步，每一圈一次）")
    source, _ = build_input(max(1.0, frames * 2 / FR / 60))
    for v in ORDER:
        try:
            weight_files(v)
        except Exception:
            print(f"  {vcfg(v)['label']}：權重不在快取裡（./present.sh fetch）")
            rep["variants"][v] = {"cached": False}
            continue
        row: dict = {"cached": True}
        for mode, split in (("split", True), ("plain", False)):
            w = Worker(v, str(source), frames, RUNS / "_check" / f"{v}_{mode}", fast=True, split=split)
            try:
                r = w.wait("ready", float(CFG["measure"]["load_timeout_s"]))
                w.wait("done", 1800)
            except Exception as e:
                row[mode] = {"failed": str(e)}
                print(f"  {C.RED}{vcfg(v)['label']}（{mode}）沒有跑完：{e}{C.RESET}")
                continue
            finally:
                w.close()
            fr = read_frames(RUNS / "_check" / f"{v}_{mode}" / "frames.csv")
            s = F.summarise(fr, FRAME_MS, FR, r["facts"]["depth_slices"], skip=int(CFG["measure"]["skip_frames"]))
            row[mode] = {"lm_median": s["lm"]["median"], "total_median": s["total"]["median"], "total_max": s["total"]["max"], "rtf_median": s["rtf_median"],
                         "tmp_median": s.get("tmp", {}).get("median"), "dep_median": s.get("dep", {}).get("median"), "load_s": r["load_s"], "mem_gb": r["mem_gb"]}
            row["facts"] = r["facts"]
        rep["variants"][v] = row
        if "lm_median" in row.get("split", {}) and "lm_median" in row.get("plain", {}):
            a, b = row["split"], row["plain"]
            row["split_overhead_ms"] = a["lm_median"] - b["lm_median"]
            print(f"  {vcfg(v)['label']}：{frames} 格全速——一格 {ms(a['total_median'])} ms（最差 {ms(a['total_max'])}），即時係數 {ms(a['rtf_median'], 2)} → "
                  f"{'跟得上' if a['rtf_median'] < 1 else C.RED + '跟不上' + C.RESET}；大模型 {ms(a['tmp_median'])}、小模型 {row['facts']['depth_slices']} 步 {ms(a['dep_median'])}；"
                  f"載入 {a['load_s']:.1f} s、{ms(a['mem_gb'], 2)} GB")
            print(f"    分開計時本身：語言模型 {ms(a['lm_median'], 2)} 對不分開 {ms(b['lm_median'], 2)} ms（差 {row['split_overhead_ms']:+.2f}）")
            fa = row["facts"]
            print(f"    讀到的：小模型 {fa['depth_slices']} 步（生成 {fa['generated_codebooks']} 條語音；文字 token 由大模型的輸出過線性層）；"
                  f"context {fa['temporal']['context']}、cache 最多 {fa['temporal']['cache_max_size']} 格")
    if not no_audio:
        try:
            import sounddevice as sd
            i, o = sd.query_devices(kind="input"), sd.query_devices(kind="output")
            rep["audio"] = {"input": i["name"], "output": o["name"]}
            print(f"  音訊：輸入「{i['name']}」、輸出「{o['name']}」——{C.BOLD}現場對話要戴耳機{C.RESET}（不戴，它會聽到自己；W10）")
            sd.check_input_settings(samplerate=FS, channels=1)
            sd.check_output_settings(samplerate=FS, channels=1)
            print("        24 kHz 單聲道的輸入與輸出都開得起來（這是共用 .venv 的 sounddevice 問的；現場用的是 moshi-mlx 環境裡的那一份）")
        except Exception as e:
            rep["audio"] = {"error": str(e)}
            print(f"  {C.RED}音訊裝置：{e}{C.RESET}")
    RUNS.mkdir(exist_ok=True)
    (RUNS / "check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("  → runs/check.json")


def rel_paths(s: str) -> str:
    """錯誤訊息裡的絕對路徑（/Users/<名字>/Course-Hub/speech_ai/…）→ 從 speech_ai/ 起算。這一份 json 跟著投影片的 assets 走。"""
    import re
    return re.sub(r"\S*?/(speech_ai/)", r"\1", str(s))


def summary_for_slides(store: dict) -> dict:
    out = {"created": store["created"], "frame_ms": store["frame_ms"], "minutes": store["minutes"], "input": store["input"]["what"], "variants": {}}
    for v in store["order"]:
        r = store["variants"][v]
        if "summary" not in r:
            out["variants"][v] = {"label": r["label"], "failed": rel_paths(r["failed"])}
            continue
        s = r["summary"]
        out["variants"][v] = {
            "label": r["label"], "repo": r["repo"], "revision": r["revision"], "paced": r["paced"], "frames": s["frames"],
            "total_ms": s["total"], "tmp_ms": s.get("tmp"), "dep_ms": s.get("dep"), "enc_ms": s["enc"], "dec_ms": s["dec"],
            "dep_per_step_ms": s.get("dep_per_step_median"), "rtf_median": s["rtf_median"], "rtf_worst": s["rtf_worst"],
            "over_deadline": s["over_deadline"], "lag_ms": s["lag"], "per_minute": s["per_minute"],
            "mem_loaded_gb": r["mem_loaded_gb"], "mem_end_gb": r["mem_end_gb"], "load_s": r["load_s"],
            "frames_asked": r.get("frames_asked"), "stopped_by": r.get("stopped_by"), "codec_stop_predicted": r.get("codec_stop_predicted"),
            "depth_steps": r["facts"]["depth_slices"], "context": r["facts"]["temporal"]["context"], "cache_max_size": r["facts"]["temporal"]["cache_max_size"],
            "cache": r["cache"], "regimes": r["regimes"], "versions": r["versions"]}
    return out


def export() -> None:
    p = REHEARSAL / "rehearsal.json"
    if not p.exists():
        print("還沒有 runs/rehearsal/rehearsal.json")
        return
    store = json.loads(p.read_text(encoding="utf-8"))
    m = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    m["demo2"] = summary_for_slides(store)
    METRICS.write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"→ {METRICS.name}（鍵 demo2）")


# ── fake / selftest ──────────────────────────────────────────────────────────
def fake_frames(n: int, base_tmp: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    s = np.arange(n)
    ctx, mxs = CFG["source_facts"]["temporal"]["context"], CFG["source_facts"]["temporal"]["cache_max_size"]
    tmp = base_tmp + 0.004 * np.minimum(s, ctx) + rng.gamma(2.0, 0.6, n)
    dep = 0.4 * base_tmp + rng.gamma(2.0, 0.3, n)
    enc, dec, rest = 2.0 + rng.random(n), 2.5 + rng.random(n), 0.3 + 0.1 * rng.random(n)
    tmp[0] += 60
    lm = tmp + dep + rest
    words = "so i think that is a good question and yeah it depends on what you mean".split()
    pieces = ["▁" + words[(i // 3) % len(words)] if (i % 3 == 0 and (i // 40) % 2 == 0) else "" for i in range(n)]
    db = np.where((s // 40) % 2 == 0, -22.0, -70.0) + rng.normal(0, 1, n)
    mem = np.where(s % 25 == 0, 5.0 + 2.1 * np.minimum(s, mxs) / mxs, np.nan)
    return {"enc": enc, "tmp": tmp, "dep": dep, "rest": rest, "lm": lm, "dec": dec, "lag": enc + lm + dec + 1.0, "behind": np.zeros(n),
            "tok": np.where(np.array([bool(p) for p in pieces]), 100, 3).astype(float), "out_db": db, "mem_gb": mem, "c_offset": s + 1.0,
            "c_idx": (s % mxs) + 1.0, "c_len": np.minimum(np.ceil((s + 1) / 256) * 256, mxs), "pieces": pieces}


def fake_store(folder: Path, minutes: float = 6.0) -> dict:
    """假的彩排：跟真的一樣停在 codec 的那一格（要求的格數比它多時）。"""
    asked = int(minutes * 60 * FR)
    n = min(asked, CODEC_STOP)
    sb = {"frame": n, "stage": "mimi.encode_step", "error": "FAKE: the codec's position table ends"} if asked > CODEC_STOP else None
    facts = CFG["source_facts"]
    store = {"created": C.now(), "frame_ms": FRAME_MS, "frame_rate": FR, "minutes": minutes, "order": list(ORDER), "variants": {},
             "input": {"what": "FAKE"}, "config": {}}
    for k, v in enumerate(ORDER):
        fr = fake_frames(n, 28.0 + 14 * k, 7 + k)
        write_frames(folder / v / "frames.csv", fr)
        store["variants"][v] = {"label": vcfg(v)["label"], "repo": vcfg(v)["repo"], "file": vcfg(v)["file"], "revision": "fake", "bytes": 0, "bits": vcfg(v)["bits"],
                                "paced": True, "load_s": 1.0, "warmup_s": 0.1, "mem_loaded_gb": 5.0 + 3.4 * k, "mem_end_gb": 7.1 + 3.4 * k, "mem_peak_gb": 7.2 + 3.4 * k,
                                "facts": facts, "versions": {"moshi-mlx": "FAKE"}, "frames_asked": asked, "stopped_by": sb, "codec_stop_predicted": CODEC_STOP,
                                **analyse(read_frames(folder / v / "frames.csv"), facts), "excerpts": []}
    return store


def selftest() -> None:
    C.banner("selftest（不需要權重）")
    n_ok = 0

    def ok(cond: bool, what: str) -> None:
        nonlocal n_ok
        print(f"  {'✓' if cond else C.RED + '✗' + C.RESET} {what}")
        if not cond:
            raise SystemExit(1)
        n_ok += 1

    for ctx, mxs in ((30, 40), (5, 9), (3000, 4096)):
        n = 2 * mxs + 11
        W = F.window_summary(n, ctx, mxs)
        bad = 0
        for s in range(n):
            a = F.attended(s, ctx, mxs)
            past = a[a < s]
            bad += not (len(a) == W["count"][s] and (s in a) == W["self_in"][s] and (s - a.min()) == W["oldest_age"][s]
                        and ((s - past.max()) if past.size else 0) == W["newest_age"][s])
        ok(bad == 0, f"window_summary 的閉式對 attended() 逐步相等（context {ctx}、緩衝區 {mxs}、{n} 步）")
    a = F.attended(4096 + 500, 3000, 4096)
    ok(a.max() == 4095 and a.min() == 1095 and len(a) == 3001, "緩衝區寫滿後第 500 步：看得到的是第 1095–4095 步，不含它自己")
    a = F.attended(5191, 3000, 4096)
    ok(5191 in a and 5190 not in a and 4096 not in a and 4095 in a, "第 5191 步：自己回到窗內；第 4096–5190 步不在")
    reg = F.regimes(7500, 3000, 4096)
    ok([r["kind"] for r in reg] == ["all", "sliding", "stale", "mixed"] and reg[2]["a"] == 4096 and reg[2]["b"] == 5191 and reg[-1]["b"] == 7500, "regimes：四段，stale 是 4096–5191")
    ok(abs((5191 - 4096) / FR - 87.6) < 1e-9 and F.mmss(4096, FR) == "5:27.7", "寫滿在 5:27.7，看不到的那一段 87.6 秒（大模型那一段程式的算術；整個程式走不到，見下一項）")
    ok(CODEC_STOP == 4096 == CFG["source_facts"]["temporal"]["cache_max_size"] and F.mmss(CODEC_STOP, FR) == "5:27.7",
       f"codec 的位置表 {CODEC['max_seq_len']} 步、一格走 {CODEC['transformer_hz'] / FR:g} 步 → 停在第 {CODEC_STOP} 格 = 5:27.7，與大模型的緩衝區寫滿同一格")
    sp = excerpt_spans(CODEC_STOP / FR)
    ok([k for k, _, _ in sp] == ["a", "b", "c"] and sp[0][1] == 50.0 and sp[1][1] == 230.0 and abs(sp[2][2] - CODEC_STOP / FR) < 1e-9 and abs(sp[2][1] - (CODEC_STOP / FR - 20)) < 1e-9,
       "三小段：0:50、3:50 起，與停下來之前的最後 20 秒")
    b = F.budget(FR, CFG["source_facts"]["depth_slices"])
    data = json.loads((ASSETS / "w13-data.json").read_text(encoding="utf-8")) if (ASSETS / "w13-data.json").exists() else None
    ok(b["frame_ms"] == 80.0 and b["depth_steps_per_s"] == FR * CFG["source_facts"]["depth_slices"], f"一格 80 ms；每秒小模型 {b['depth_steps_per_s']:g} 步")
    if data is not None:
        per = data["moshi"]["per_second"]
        ok(per["temporal_steps"] == b["temporal_steps_per_s"] and per["depth_steps"] == b["depth_steps_per_s"], "每秒幾步與 w13-data.json 相同")
    ok(F.words_from_pieces(["", "▁he", "llo", "", "▁wor", "ld", "▁", "!"]) == [(1, "hello"), (4, "world"), (6, "!")], "piece 併成詞")
    fr = {"enc": np.full(750, 2.0), "lm": np.r_[500.0, np.full(749, 40.0)], "tmp": np.r_[490.0, np.full(749, 24.0)], "dep": np.full(750, 16.0),
          "dec": np.full(750, 3.0), "lag": np.full(750, 46.0)}
    s = F.summarise(fr, 80.0, 12.5, 8, skip=25)
    ok(s["total"]["median"] == 45.0 and s["rtf_median"] == 45 / 80 and s["dep_per_step_median"] == 2.0 and s["over_deadline"] == 0
       and s["per_minute"][0]["total_max"] == 505.0 and len(s["per_minute"]) == 1, "summarise：中位數、即時係數、每一步、頭幾格不算進整體但算進每分鐘")
    pieces = (["▁a", "▁b", "▁c", ""] * 10)
    bh = F.behaviour(pieces, np.r_[np.full(20, -20.0), np.full(20, -80.0)], [{"a": 0, "b": 20, "kind": "x"}, {"a": 20, "b": 40, "kind": "y"}], 12.5)
    ok(bh[0]["words"] == 15 and bh[0]["speaking_share"] == 1.0 and bh[1]["speaking_share"] == 0.0 and bh[1]["repeated_trigram_share"] == 1.0, "behaviour：詞數、出聲的比例、重複")
    tmp = RUNS / "_selftest"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    store = fake_store(tmp, minutes=6.0)
    fr2 = read_frames(tmp / ORDER[0] / "frames.csv")
    ok(len(fr2["lm"]) == CODEC_STOP and fr2["pieces"][0] == "▁so" and np.isnan(fr2["mem_gb"][1]) and store["variants"][ORDER[0]]["cache"]["write_slot_as_predicted"]
       and not store["variants"][ORDER[0]]["cache"]["wrapped"], "frames.csv 讀寫；cache 位置的對照（停在寫滿之前，沒有繞回）")
    d = Demo(Out(quiet=True), store, tmp, tag="FAKE")
    d.use_agg()
    for k in ("3", "4", "s", "m", "t", "1", "2", "a", "h"):
        d.key(k)
        d.save(tmp / f"panel_{k}.png")
    rows = d.table_rows()[1]
    ok(any("5:27.7" in line for line in d.out.lines) and any("real-time" in " ".join(r) for r in rows) and rows[-1][1] == "5:27.7, then it stops"
       and [r["kind"] for r in store["variants"][ORDER[0]]["regimes"]] == ["all", "sliding"], "fake 整條流程：每個鍵都畫得出來；表的最後一列是停在哪裡")
    sm = summary_for_slides(store)
    ok(set(sm["variants"]) == set(ORDER) and sm["variants"][ORDER[0]]["depth_steps"] == 8 and sm["variants"][ORDER[0]]["stopped_by"]["frame"] == CODEC_STOP, "匯出給投影片的摘要")
    ok(rel_paths("子程序沒有跑完（q4）：看 /Users/x/Course-Hub/speech_ai/demos/_media/w13_d2/q4/worker.log") == "子程序沒有跑完（q4）：看 speech_ai/demos/_media/w13_d2/q4/worker.log",
       "匯出的錯誤訊息不帶本機的絕對路徑")
    if moshi_python():
        ct = run_tool(["cachetest"])
        ok(ct["ok"], f"moshi-mlx {ct['versions']['moshi-mlx']}（mlx {ct['versions']['mlx']}）的 Transformer 小尺寸實測：每一步依賴的過去 = attended()")
    else:
        print("  （找不到 moshi-mlx 的環境：小尺寸實測略過；./present.sh check 會跑）")
    if (REHEARSAL / "rehearsal.json").exists() and METRICS.exists():
        m = json.loads(METRICS.read_text(encoding="utf-8")).get("demo2")
        st = json.loads((REHEARSAL / "rehearsal.json").read_text(encoding="utf-8"))
        ok(m is not None and json.dumps(m, sort_keys=True) == json.dumps(summary_for_slides(st), sort_keys=True), "w13-metrics.json 的 demo2 = 彩排紀錄的摘要")
    print(f"  {n_ok} 項全過")


# ── main ─────────────────────────────────────────────────────────────────────
def interact(d: Demo, no_plot: bool) -> None:
    d.menu()
    if no_plot:
        while d.key(C.getkey()):
            pass
        return
    d.open()
    d.plt.show()


def show(no_plot: bool, live_input: str, only: list[str] | None) -> None:
    store = json.loads((REHEARSAL / "rehearsal.json").read_text(encoding="utf-8")) if (REHEARSAL / "rehearsal.json").exists() else \
        {"created": C.now(), "frame_ms": FRAME_MS, "frame_rate": FR, "minutes": 0, "order": [], "variants": {}, "input": {"what": ""}}
    live_dir = RUNS / "live" / time.strftime("%Y%m%d-%H%M%S")
    out = Out()
    frames = int(CFG["live"]["max_minutes"] * 60 * FR)
    workers = {}
    C.banner("載入權重（兩份都先載好等著；按 1 或 2 才開始）" + ("" if live_input == "mic" else f"　輸入：{live_input}"))
    for v in (only or ORDER):
        try:
            workers[v] = Worker(v, live_input, frames, live_dir / v, wait_go=True, stream=True)
        except Exception as e:
            print(f"  {C.RED}{vcfg(v)['label']}：{e}{C.RESET}")
    for v, w in workers.items():
        try:
            r = w.wait("ready", float(CFG["measure"]["load_timeout_s"]))
            print(f"  {vcfg(v)['label']}：載入 {r['load_s']:.1f} s、{ms(r['mem_gb'], 2)} GB")
        except Exception as e:
            print(f"  {C.RED}{vcfg(v)['label']} 載不起來：{e}{C.RESET}")
    if not store["order"]:
        store["order"] = list(workers)
        for v in workers:
            store["variants"][v] = {"label": vcfg(v)["label"]}
    d = Demo(out, store, REHEARSAL, workers=workers, live_dir=live_dir, live_input=live_input)
    try:
        interact(d, no_plot)
    finally:
        d.stop_live()
        for w in workers.values():
            w.close()
        live_dir.mkdir(parents=True, exist_ok=True)
        (live_dir / "transcript.txt").write_text(out.text(), encoding="utf-8")
        (live_dir / "live.json").write_text(json.dumps({v: d.live[v] for v in d.live}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="W13 demo 2：一格要多久")
    p.add_argument("cmd", nargs="?", default="show", choices=["show", "rehearse", "replay", "fetch", "check", "fake", "selftest", "export"])
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--minutes", type=float, default=float(CFG["rehearse"]["minutes"]))
    p.add_argument("--only", nargs="*")
    p.add_argument("--also", nargs="*", default=[])
    p.add_argument("--fast", action="store_true")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--frames", type=int, default=int(CFG["measure"]["check_frames"]))
    p.add_argument("--live-input", default=CFG["live"]["input"])
    a = p.parse_args()
    if a.cmd == "show":
        show(a.no_plot, a.live_input, a.only)
    elif a.cmd == "rehearse":
        rehearse(a.minutes, a.only, a.fast, a.preview)
    elif a.cmd == "replay":
        p_ = REHEARSAL / "rehearsal.json"
        if not p_.exists():
            raise SystemExit("還沒有 runs/rehearsal/rehearsal.json：先 ./present.sh rehearse")
        interact(Demo(Out(), json.loads(p_.read_text(encoding="utf-8")), REHEARSAL, tag="REPLAY"), a.no_plot)
    elif a.cmd == "fake":
        folder = RUNS / "_fake"
        interact(Demo(Out(), fake_store(folder), folder, tag="FAKE"), a.no_plot)
    elif a.cmd == "fetch":
        fetch(a.also)
    elif a.cmd == "check":
        check(a.no_audio, a.frames)
    elif a.cmd == "selftest":
        selftest()
    elif a.cmd == "export":
        export()


if __name__ == "__main__":
    main()
