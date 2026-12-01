# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W13 demo 1：一段雙軌對話攤成十七條（投影片 p29–p31；p32、p33 用它的數字）。

不跑 Moshi。拿一段雙軌錄音（channel 0 = 使用者、channel 1 = 模型），照 Moshi 論文的規則重建它的訓練目標：
兩條聲道各過 Mimi 的 encoder（8 層、12.5 Hz）→ 系統那一條用 Whisper 拿每個詞的開始時間、用 Moshi 的文字 tokenizer
切成 token、照式 5 排成文字串流 → acoustic 的 7 層往後移一格 → 疊成 17 × T 的格子。規則都在 streams.py。

  show       課堂：載模型、把設定檔裡的每一段錄音算一遍，視窗裡單鍵操作。離開時存 runs/live/<時間>/（不進版控）
  rehearse   課前：不互動，同樣算一遍，圖、數字、紀錄存 runs/rehearsal/（進版控 = 現場的退路），並匯出到投影片的 json
             --preview 寫到 runs/preview/、不匯出
  replay     現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵、同樣的畫面，不載任何模型
  fetch      下載 Moshi 的文字 tokenizer（一個檔），確認 Mimi 與 Whisper small 在快取裡（要網路）→ model.lock
  check      課前體檢：版本、三樣東西載不載得起來、Mimi 在 cpu／mps 上的 token 一不一樣、詞的時間、音訊裝置 → runs/check.json
  fake       沒有模型也能演練：合成的兩條聲道與替身（畫面標明；數字沒有意義）
  selftest   不需要模型：式 5 的排法、delay、活動偵測、帳的算術、fake 整條流程；有彩排紀錄時對 w13-metrics.json
  export     runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w13/w13-metrics.json（鍵 demo1）

視窗裡的鍵（順序照投影片 p31 講稿的【操作】）：
  1  十七條一組一組上色：文字 → 系統 semantic → 系統 acoustic → 使用者 semantic → 使用者 acoustic；最上面兩條是誰在出聲
  2  三個數：系統不出聲的格佔幾成、文字串流的 padding 佔幾成、系統不出聲的那些格裡 semantic token 有幾種
  3  系統不出聲的那些格放大：每一格的 semantic token 編號
  4  這一段錄音的帳：攤平對加起來
  p  播這一段（立體聲：左使用者、右模型）     w  詞、時間與 token     d  acoustic delay：0 ↔ 1 格
  z  全零的訊號過同一個 Mimi                   c  換一段錄音          t  表（p31 的四列）
  h  選單     q  離開

數字的定義：
  一格               1 / 12.5 s = 80 ms（Mimi 的 frame）
  在出聲             能量式的偵測得到的語音段蓋到這一格的一半以上（[activity] min_cover）
  p_sil              系統那一條聲道不出聲的格 ÷ 全部的格
  padding            文字串流裡 PAD 與 EPAD 的格 ÷ 全部的格（另外印只數系統在出聲的那些格的版本）
  distinct tokens    系統不出聲的那些格裡，Mimi 第 1 層（semantic）出現過幾種不同的編號
  positions          攤平 = 17 × T；加起來 = T
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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
import streams as S  # noqa: E402

CFG = tomllib.loads((HERE / "demo_config.toml").read_text(encoding="utf-8"))
RUNS = HERE / "runs"
REHEARSAL = RUNS / "rehearsal"
FAKE = RUNS / "_fake"
LOCK = HERE / "model.lock"
ASSETS = (DEMOS.parent / "slides" / "assets" / "w13").resolve()
METRICS = ASSETS / "w13-metrics.json"

FR = float(CFG["moshi"]["frame_rate"])
NQ = int(CFG["moshi"]["n_q"])
NDLY = int(CFG["moshi"]["n_dly"])
NSTR = 2 * NQ + 1
DIG = int(CFG["display"]["digits"])
ORDER = list(CFG["clips"]["order"])
SOURCE = "Ohashi et al., EMNLP 2026 (arXiv:2606.11167) · kyutai/interactivity-alignment-samples · CC BY-NC 4.0"

COL = {"text": "#6c3483", "pad": "#ece6f3", "epad": "#e8a33d", "sys": "#1f4e9c", "usr": "#1f7a4d", "init": "#c9c9c9", "blank": "#f4f4f4"}
GROUP_EN = {"text": "text (system)", "sys_sem": "system · semantic", "sys_ac": f"system · acoustic 2–{NQ}",
            "usr_sem": "user · semantic", "usr_ac": f"user · acoustic 2–{NQ}"}
GROUP_ZH = {"text": "文字（系統）", "sys_sem": "系統 semantic", "sys_ac": f"系統 acoustic 2–{NQ}", "usr_sem": "使用者 semantic", "usr_ac": f"使用者 acoustic 2–{NQ}"}


def P(rel: str) -> Path:
    return (HERE / rel).resolve()


def pct(v, d: int = DIG) -> str:
    return "—" if v is None else f"{100 * v:.{d}f}%"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_stereo(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 2 or w.getsampwidth() != 2:
            raise ValueError(f"{path.name} 要是 16-bit 的 stereo WAV（channel 0 = 使用者、channel 1 = 模型）")
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, 2) / 32768.0
    return x[:, 0].copy(), x[:, 1].copy(), sr


def read_lock(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not line.startswith("#"):
                if len(parts) == 2:
                    out[parts[0]] = parts[1]
                elif len(parts) == 1:
                    out["openai/whisper-small"] = parts[0]          # W4 Demo 3 的 model.lock 只有一行 commit
    return out


def versions() -> dict:
    from importlib import metadata
    v = C.versions()
    for pkg in ("torch", "transformers", "huggingface_hub", "sentencepiece"):
        try:
            v[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            v[pkg] = None
    return v


# ── 三樣要載的東西 ───────────────────────────────────────────────────────────
class Mimi:
    """W6 Demo 1 的 Codec（transformers 的 MimiModel）。encode(x) → (N_q, T) 的 int64。"""
    how = "Mimi (transformers MimiModel)"

    def __init__(self, device: str | None = None):
        w6 = load_module("w06_d1_demo", P(CFG["mimi"]["dir"]) / "demo.py")
        self.codec = w6.Codec("mimi", device or CFG["mimi"]["device"])
        self.fs = self.codec.fs_model
        self.codebook_size = self.codec.codebook_size

    def encode(self, x: np.ndarray, sr: int) -> np.ndarray:
        assert sr == self.fs, f"Mimi 吃 {self.fs} Hz，這段是 {sr} Hz"
        return self.codec.encode_with_param(x, NQ)

    def info(self) -> dict:
        return self.codec.info()


class WordTimer:
    """W4 Demo 3 的 Real（Whisper small）。words(x, sr) → [{"word", "start", "end"}, …]；時間是 token 的開始，一個詞的結束是下一個詞的開始。"""
    how = "Whisper small (token timestamps)"

    def __init__(self, device: str | None = None):
        self.w4 = load_module("w04_d3_demo", P(CFG["words"]["dir"]) / "demo.py")
        self.real = self.w4.Real(device or CFG["words"]["device"])

    def words(self, x: np.ndarray, sr: int) -> list[dict]:
        import dsp
        if len(x) / sr > 29.5:
            raise ValueError("這支程式只處理 30 秒以內的錄音（Whisper 的一個視窗）")
        x16 = dsp.resample(x.astype(np.float64), sr, 16000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            seq, ts = self.real.hf_token_timestamps(x16)
        keep = [(int(i), float(t)) for i, t in zip(seq, ts) if int(i) < self.real.eot]
        pieces = self.real.pieces([i for i, _ in keep])
        groups = self.w4.group_words(pieces)
        dur = len(x) / sr
        out = []
        for g in groups:
            out.append({"word": "".join(pieces[k] for k in g).strip(), "start": round(min(keep[g[0]][1], dur), 3)})
        for a, b in zip(out, out[1:] + [{"start": dur}]):
            a["end"] = round(max(b["start"], a["start"]), 3)
        return [w for w in out if w["word"]]

    def info(self) -> dict:
        return {"repo": "openai/whisper-small", "commit": read_lock(P(CFG["words"]["dir"]) / "model.lock").get("openai/whisper-small"),
                "device": str(self.real.device)}


class Tokenizer:
    """Moshi 的文字 tokenizer（SentencePiece）。一個詞自己切一次。"""
    how = "Moshi's SentencePiece tokenizer"

    def __init__(self):
        import sentencepiece
        c = CFG["tokenizer"]
        from huggingface_hub import hf_hub_download
        sha = read_lock(LOCK).get(c["repo"])
        try:
            path = hf_hub_download(c["repo"], c["file"], revision=sha, local_files_only=True)
        except Exception:
            raise FileNotFoundError(f"快取裡沒有 {c['repo']} 的 {c['file']}：先跑 ./present.sh fetch")
        self.sp = sentencepiece.SentencePieceProcessor(path)
        self.commit = sha

    def pieces(self, word: str) -> list[str]:
        return list(self.sp.encode(word, out_type=str))

    def info(self) -> dict:
        c = CFG["tokenizer"]
        return {"repo": c["repo"], "file": c["file"], "commit": self.commit, "vocab": int(self.sp.get_piece_size()),
                "pad": [c["pad_id"], self.sp.id_to_piece(int(c["pad_id"]))], "epad": [c["epad_id"], self.sp.id_to_piece(int(c["epad_id"]))]}


# ── 替身（fake 與 selftest 用；數字沒有意義）──────────────────────────────────
class StandInMimi:
    how = "STAND-IN codec"
    fs, codebook_size = 24000, 2048

    def encode(self, x: np.ndarray, sr: int) -> np.ndarray:
        T = S.n_frames(len(x), sr, FR)
        db = S.frame_level_db(x, sr, T, FR)
        rng = np.random.default_rng(13)
        codes = rng.integers(0, self.codebook_size, size=(NQ, T))
        quiet = db < -45
        for q in range(NQ):
            codes[q, quiet] = (np.round(db[quiet] / 4).astype(np.int64) * (q + 3)) % 5 + 100 * (q + 1)
        return codes.astype(np.int64)

    def info(self) -> dict:
        return {"repo": None, "note": self.how}


class StandInTimer:
    how = "STAND-IN word times"
    TEXT = "yeah I think that could work but we should check the numbers first"

    def words(self, x: np.ndarray, sr: int) -> list[dict]:
        segs = S.energy_vad(x, sr)
        total = sum(e - s for s, e in segs)
        ws = self.TEXT.split()
        out, used = [], 0.0
        if total <= 0:
            return [{"word": "you", "start": 0.0, "end": round(len(x) / sr, 3)}]
        n = max(1, min(len(ws), int(total / 0.3)))
        step = total / n
        for i in range(n):
            pos, t = i * step, None
            for s, e in segs:
                if pos < (e - s):
                    t = s + pos
                    break
                pos -= e - s
            out.append({"word": ws[i], "start": round(0.0 if i == 0 else t, 3)})
        for a, b in zip(out, out[1:] + [{"start": len(x) / sr}]):
            a["end"] = round(b["start"], 3)
        return out

    def info(self) -> dict:
        return {"repo": None, "note": self.how}


class StandInTok:
    how = "STAND-IN tokenizer"

    def pieces(self, word: str) -> list[str]:
        return ["▁" + word] if len(word) <= 5 else ["▁" + word[:4], word[4:]]

    def info(self) -> dict:
        return {"repo": None, "note": self.how}


# ── 算一段 ───────────────────────────────────────────────────────────────────
def analyse_clip(cid: str, path: Path, label: str, mimi, timer, tok) -> dict:
    usr, sys_, sr = read_stereo(path)
    T = S.n_frames(len(sys_), sr, FR)
    t0 = time.perf_counter()
    codes = {"usr": mimi.encode(usr, sr), "sys": mimi.encode(sys_, sr)}
    t_mimi = time.perf_counter() - t0
    for k, c in codes.items():
        if c.shape != (NQ, T):
            raise RuntimeError(f"{cid}：{k} 的 code 是 {c.shape}，預期 ({NQ}, {T})")
    segs = {"usr": S.energy_vad(usr, sr), "sys": S.energy_vad(sys_, sr)}
    act = {k: S.frame_activity(segs[k], T, FR, float(CFG["activity"]["min_cover"])) for k in segs}
    level = {"usr": S.frame_level_db(usr, sr, T, FR), "sys": S.frame_level_db(sys_, sr, T, FR)}
    t0 = time.perf_counter()
    raw = timer.words(sys_, sr)
    t_words = time.perf_counter() - t0
    words = S.place_words(raw, segs["sys"], bool(CFG["words"]["snap_to_speech"]))
    for w in words:
        w["pieces"] = tok.pieces(w["word"])
        w["frame"] = None if w["dropped"] else int(np.floor(w["used_start"] * FR + 1e-9))
    text = S.text_stream(words, T, FR)
    sil = 1 - act["sys"]
    lv = level["sys"]
    counts = {
        "T": T, "seconds": round(len(sys_) / sr, 3),
        "sys_silent_frames": int(sil.sum()), "p_sil": float(sil.mean()),
        "usr_silent_frames": int((1 - act["usr"]).sum()), "p_sil_usr": float((1 - act["usr"]).mean()),
        "both_speaking_frames": int((act["sys"] * act["usr"]).sum()), "both_silent_frames": int(((1 - act["sys"]) * (1 - act["usr"])).sum()),
        "text_all": S.text_shares(text["cells"]), "text_while_speaking": S.text_shares(text["cells"], act["sys"]),
        "level_db": {"sys_silent_median": float(np.median(lv[sil > 0])) if sil.sum() else None,
                     "sys_speaking_median": float(np.median(lv[act["sys"] > 0])) if act["sys"].sum() else None,
                     "sys_zero_sample_share": float(np.mean(sys_ == 0)), "usr_zero_sample_share": float(np.mean(usr == 0))},
    }
    census = {"sys_silent": S.token_census(codes["sys"], sil), "sys_speaking": S.token_census(codes["sys"], act["sys"]),
              "usr_silent": S.token_census(codes["usr"], 1 - act["usr"]), "usr_speaking": S.token_census(codes["usr"], act["usr"])}
    return {"id": cid, "file": str(path.relative_to(HERE)) if path.is_relative_to(HERE) else path.name, "label": label, "fs": sr,
            "segs": {k: [list(s) for s in v] for k, v in segs.items()}, "act": {k: v.tolist() for k, v in act.items()},
            "level_db": {k: [round(float(d), 1) for d in v] for k, v in level.items()},
            "codes": {k: v.tolist() for k, v in codes.items()}, "words": words, "text": text,
            "counts": counts, "census": census, "bill": S.bill(T, NQ, FR), "seconds_mimi": round(t_mimi, 3), "seconds_words": round(t_words, 3)}


def analyse(clips: list[tuple[str, Path, str]], mimi, timer, tok, out=print) -> dict:
    store = {"how": f"{mimi.how}; {timer.how}; {tok.how}", "frame_rate": FR, "n_q": NQ, "n_dly": NDLY, "n_str": NSTR,
             "order": [c[0] for c in clips], "clips": {}, "models": {"mimi": mimi.info(), "words": timer.info(), "tokenizer": tok.info()},
             "tokenizer": {"pad_id": CFG["tokenizer"]["pad_id"], "epad_id": CFG["tokenizer"]["epad_id"]}, "source": SOURCE}
    for cid, path, label in clips:
        e = analyse_clip(cid, path, label, mimi, timer, tok)
        store["clips"][cid] = e
        c = e["counts"]
        out(f"  {cid}：{c['seconds']:.2f} s、T = {c['T']} 格、{len(e['words'])} 個詞（Mimi {e['seconds_mimi']:.2f} s、詞的時間 {e['seconds_words']:.2f} s）")
    zc = CFG["zeros"]
    z = mimi.encode(np.zeros(int(float(zc["seconds"]) * mimi.fs), dtype=np.float32), mimi.fs)
    k = min(int(zc["skip_frames"]), z.shape[1] - 1)
    store["zeros"] = {"seconds": float(zc["seconds"]), "T": int(z.shape[1]), "skip_frames": k, "semantic": z[0].tolist(), "acoustic_2": z[1].tolist(),
                      "after_skip": S.token_census(z, np.arange(z.shape[1]) >= k), "all": S.token_census(z, np.ones(z.shape[1]))}
    return store


# ── 紀錄 ─────────────────────────────────────────────────────────────────────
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


def shade(base: str, token: int) -> tuple[float, float, float]:
    """同一個 token 編號同一個深淺（同一組同一個色相）。"""
    r, g, b = (int(base[i:i + 2], 16) / 255 for i in (1, 3, 5))
    f = 0.12 + 0.76 * (((int(token) + 1) * 2654435761) % 997) / 996
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def rgb(hexcol: str) -> tuple[float, float, float]:
    return tuple(int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5))


# ── Demo ─────────────────────────────────────────────────────────────────────
class Demo:
    """store：analyse() 的輸出（或從 rehearsal.json 讀回的同一份）。聲音從 wavdir 讀。"""

    def __init__(self, out: Out, store: dict, wavdir: Path, tag: str = ""):
        self.out, self.store, self.wavdir, self.tag = out, store, wavdir, tag
        self.order = store["order"]
        d = CFG["clips"]["default"]
        self.i = self.order.index(d) if d in self.order else 0
        self.rows = S.stream_rows(store["n_q"])
        self.revealed, self.panel, self.dly = 0, "idle", store["n_dly"]
        self.info: list[str] = []
        self.fig = self.plt = None
        self.pause = float(CFG["display"]["reveal_pause_s"])

    @property
    def cid(self) -> str:
        return self.order[self.i]

    @property
    def e(self) -> dict:
        return self.store["clips"][self.cid]

    def grid(self) -> list[list]:
        """17 × T：每一格是 PAD／EPAD／token 字串（文字那一條）或 int（語音；INIT = −1）。"""
        e = self.e
        sys_ = S.delay(np.array(e["codes"]["sys"]), self.dly)
        usr = S.delay(np.array(e["codes"]["usr"]), self.dly)
        return [list(e["text"]["cells"])] + [r.tolist() for r in sys_] + [r.tolist() for r in usr]

    # 1 ── 格子
    def panel_grid(self) -> None:
        e, o = self.e, self.out
        o.banner(f"1  {e['label']}：{e['counts']['seconds']:.2f} s = {e['counts']['T']} 格 × {NSTR} 條")
        self.panel, self.info = "grid", []
        groups = list(S.STREAM_GROUPS)
        for k, g in enumerate(groups, 1):
            self.revealed = k
            n = sum(r["group"] == g for r in self.rows)
            o(f"  {GROUP_ZH[g]:<18s} {n} 條")
            self.redraw()
            if self.fig is not None and k < len(groups) and self.pause > 0:
                self.plt.pause(self.pause)
        seg = lambda who: "、".join(f"{a:.2f}–{b:.2f}" for a, b in e["segs"][who]) or "（沒有偵測到語音）"  # noqa: E731
        o(f"  誰在出聲（能量式的偵測，秒）：使用者 {seg('usr')}｜系統 {seg('sys')}")
        o(f"  兩邊同時出聲 {e['counts']['both_speaking_frames']} 格、兩邊都沒出聲 {e['counts']['both_silent_frames']} 格。acoustic delay = {self.dly} 格。")

    # 2 ── 三個數
    def panel_counts(self) -> None:
        e, o = self.e, self.out
        c, cs = e["counts"], e["census"]["sys_silent"]
        ta, tw = c["text_all"], c["text_while_speaking"]
        o.banner("2  三個數")
        o(f"  系統不出聲的格      {c['sys_silent_frames']} / {c['T']} = {pct(c['p_sil'])}（使用者那一條：{pct(c['p_sil_usr'])}）")
        o(f"  文字串流的 padding  PAD {ta['pad']} + EPAD {ta['epad']} = {ta['pad'] + ta['epad']} / {ta['frames']} = {pct(ta['padding_share'])}；詞的 token {ta['tokens']} 格")
        o(f"    只數系統在出聲的 {tw['frames']} 格：{pct(tw['padding_share'])}（論文的「約 65%」是英語對話語音的整體，定義不同）")
        o(f"  不出聲的格裡的 semantic token：{cs['distinct_per_level'][0] if cs['frames'] else '—'} 種（{cs['frames']} 格）——按 3 看是哪幾種")
        self.info = [f"system silent in {c['sys_silent_frames']} of {c['T']} frames = {pct(c['p_sil'])}",
                     f"text stream: PAD {ta['pad']} + EPAD {ta['epad']} of {ta['frames']} = {pct(ta['padding_share'])} padding   (word tokens: {ta['tokens']})",
                     f"   counting only the {tw['frames']} frames in which the system speaks: {pct(tw['padding_share'])}",
                     f"semantic tokens in the silent frames: {cs['distinct_per_level'][0] if cs['frames'] else '—'} distinct  (press 3)"]
        if self.revealed == 0:
            self.revealed = len(S.STREAM_GROUPS)
        if self.panel == "idle":
            self.panel = "grid"
        self.redraw()

    # 3 ── 不出聲的格
    def panel_silent(self) -> None:
        e, o = self.e, self.out
        cs, sp = e["census"]["sys_silent"], e["census"]["sys_speaking"]
        o.banner("3  系統不出聲的那些格：semantic token 的編號")
        self.panel, self.revealed = "silent", len(S.STREAM_GROUPS)
        if not cs["frames"]:
            o("  這一段裡系統每一格都在出聲。")
        else:
            o("  照時間排（編號×連續幾格）： " + "  ".join(f"{t}×{n}" for t, n in cs["runs"]))
            o(f"  {cs['frames']} 格裡有 {cs['distinct_per_level'][0]} 種。最常見的：" + "、".join(f"{t['token']}（{t['frames']} 格，{pct(t['share'], 0)}）" for t in cs["top"][:4]))
            o(f"  各層有幾種（第 1 層到第 {NQ} 層）：{' '.join(str(n) for n in cs['distinct_per_level'])}；整格（{NQ} 個一組）有 {cs['distinct_frames']} 種")
        if sp["frames"]:
            o(f"  對照——系統在出聲的 {sp['frames']} 格：semantic {sp['distinct_per_level'][0]} 種；整格 {sp['distinct_frames']} 種")
        us = e["census"]["usr_silent"]
        lv = e["counts"]["level_db"]
        if us["frames"]:
            o(f"  對照——使用者那一條不出聲的 {us['frames']} 格：semantic {us['distinct_per_level'][0]} 種（那一條恰好是 0 的樣本佔 {pct(lv['usr_zero_sample_share'])}）")
        if lv["sys_silent_median"] is not None:
            o(f"  那些格的音量（RMS 的中位數）：{lv['sys_silent_median']:.1f} dBFS" + (f"；出聲的格 {lv['sys_speaking_median']:.1f} dBFS" if lv["sys_speaking_median"] is not None else "")
              + f"。恰好是 0 的樣本佔 {pct(lv['sys_zero_sample_share'])}")
        self.info = []
        self.redraw()

    # 4 ── 帳
    def panel_bill(self) -> None:
        b, o = self.e["bill"], self.out
        o.banner("4  這一段錄音的帳")
        o(f"  T = {b['T']} 格（{self.e['counts']['seconds']:.2f} s，一格 {1000 / FR:g} ms；不滿一格的尾巴補成一格）")
        o(f"  攤平成一條：{NSTR} × {b['T']} = {b['positions_flattened']} 個位置，大模型走 {b['backbone_steps_flattened']} 步（每秒 {b['per_second']['flattened']:g}）")
        o(f"  同一格加起來：{b['positions_summed']} 個位置，大模型走 {b['backbone_steps_summed']} 步（每秒 {b['per_second']['summed']:g}）；"
          f"小模型在使用時走 {NQ} × {b['T']} = {NQ * b['T']} 步")
        self.info = [f"T = {b['T']} frames ({self.e['counts']['seconds']:.2f} s)",
                     f"flattened: {NSTR} × {b['T']} = {b['positions_flattened']} positions, {b['backbone_steps_flattened']} steps of the large model  ({b['per_second']['flattened']:g} a second)",
                     f"summed:    {b['positions_summed']} positions, {b['backbone_steps_summed']} steps of the large model  ({b['per_second']['summed']:g} a second)",
                     f"           + {NQ} × {b['T']} = {NQ * b['T']} steps of the small model in use"]
        if self.revealed == 0:
            self.revealed = len(S.STREAM_GROUPS)
        if self.panel in ("idle", "silent"):
            self.panel = "grid"
        self.redraw()

    # 其他的鍵
    def play(self) -> None:
        p = self.wavdir / Path(self.e["file"]).name
        self.out(f"  ▶ {self.e['label']}（左：使用者；右：模型）")
        if p.exists():
            C.play(p)
        else:
            self.out(f"  {C.RED}找不到 {p}{C.RESET}")

    def panel_words(self) -> None:
        e, o = self.e, self.out
        o.banner("w  系統那一條：詞、時間、token")
        t = self.store["tokenizer"]
        o(f"  {'詞':<16s}{'辨識器給的':>10s}{'排進去用的':>10s}{'格':>5s}   token")
        for w in e["words"]:
            flag = "  ← 整個範圍沒有語音，不排" if w["dropped"] else ("  ← 移到語音段的起點" if w["moved"] else "")
            fr = "—" if w["frame"] is None else str(w["frame"])
            o(f"  {w['word']:<16s}{w['start']:>10.2f}{w['used_start']:>10.2f}{fr:>5s}   {' '.join(w['pieces'])}{flag}")
        x = e["text"]
        o(f"  {len(e['words'])} 個詞：移了 {sum(w['moved'] for w in e['words'])} 個、沒排 {sum(w['dropped'] for w in e['words'])} 個；"
          f"被後面的詞蓋掉的 token {x['overwritten']} 個、沒放的 EPAD {x['epad_skipped']} 個、排到結尾之外 {x['cut']} 個")
        o(f"  PAD 是 id {t['pad_id']}、EPAD 是 id {t['epad_id']}（讀 moshi_mlx 的程式得到的）")

    def toggle_delay(self) -> None:
        self.dly = 0 if self.dly else self.store["n_dly"]
        self.out(f"  acoustic delay = {self.dly} 格" + ("（每一欄是同一個時刻的 8 層）" if self.dly == 0 else "（第 2 層起往右移；最左邊空出來的格是初始值）"))
        if self.revealed == 0:
            self.revealed = len(S.STREAM_GROUPS)
        if self.panel == "idle":
            self.panel = "grid"
        self.redraw()

    def panel_zeros(self) -> None:
        z, o = self.store["zeros"], self.out
        o.banner(f"z  {z['seconds']:g} 秒全零的訊號過同一個 Mimi（{z['T']} 格）")
        o("  semantic： " + "  ".join(f"{t}×{n}" for t, n in S.run_lengths(z["semantic"])))
        a = z["after_skip"]
        o(f"  跳過頭 {z['skip_frames']} 格之後：semantic {a['distinct_per_level'][0]} 種、各層 {' '.join(str(n) for n in a['distinct_per_level'])}")
        cs = self.e["census"]["sys_silent"]
        if cs["frames"]:
            zs = set(z["semantic"])
            hit = sum(n for t, n in cs["runs"] if t in zs)
            o(f"  這一段裡系統不出聲的 {cs['frames']} 格，有 {hit} 格的 semantic token 也出現在上面那一串裡")
        # 同樣是數位的零，前面有聲音的時候（使用者那一條在他講完之後）編成什麼
        lv, sem = self.e["level_db"]["usr"], self.e["codes"]["usr"][0]
        idx = [t for t, v in enumerate(lv) if v <= -199.0]
        if idx and a["top"]:
            top_z = a["top"][0]["token"]
            seen: dict[int, int] = {}
            for t in idx:
                seen[int(sem[t])] = seen.get(int(sem[t]), 0) + 1
            most = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            o(f"  對照——使用者那一條有 {len(idx)} 格也是數位的零（接在他說話之後）：最常見的 "
              + "、".join(f"{t}（{n} 格）" for t, n in most) + f"；是 {top_z} 的 {seen.get(top_z, 0)} 格")

    def move(self) -> None:
        self.i = (self.i + 1) % len(self.order)
        self.revealed, self.panel, self.info, self.dly = len(S.STREAM_GROUPS), "grid", [], self.store["n_dly"]
        e = self.e
        self.out(f"\n  換到 {self.cid}：{e['label']}（{e['counts']['seconds']:.2f} s、{e['counts']['T']} 格）")
        self.redraw()

    def table(self) -> None:
        o = self.out
        o.banner("t  表（p31）")
        o(f"  {'':<52s}" + "".join(f"{cid:>14s}" for cid in self.order))
        rows = [("frames in which the system is silent, p_sil", lambda e: pct(e["counts"]["p_sil"])),
                ("padding in the text stream", lambda e: pct(e["counts"]["text_all"]["padding_share"])),
                ("  … counting only frames in which it speaks", lambda e: pct(e["counts"]["text_while_speaking"]["padding_share"])),
                ("distinct semantic tokens among the silent frames", lambda e: f"{e['census']['sys_silent']['distinct_per_level'][0]} / {e['census']['sys_silent']['frames']}" if e["census"]["sys_silent"]["frames"] else "—"),
                ("  … among the frames in which it speaks", lambda e: f"{e['census']['sys_speaking']['distinct_per_level'][0]} / {e['census']['sys_speaking']['frames']}" if e["census"]["sys_speaking"]["frames"] else "—"),
                ("positions: flattened · summed", lambda e: f"{e['bill']['positions_flattened']} · {e['bill']['positions_summed']}")]
        for name, fn in rows:
            o(f"  {name:<52s}" + "".join(f"{fn(self.store['clips'][cid]):>14s}" for cid in self.order))
        o(f"  （{self.store['how']}）")

    # 畫
    def make_fig(self):
        import matplotlib.pyplot as plt
        for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[k] = []
        warnings.filterwarnings("ignore", message="Glyph .* missing from font")
        self.plt = plt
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
        return f"[{self.store['how']}{'; ' + self.tag if self.tag else ''}]   audio: {SOURCE}"

    def _image(self) -> np.ndarray:
        e = self.e
        T = e["counts"]["T"]
        g = self.grid()
        shown = set(S.STREAM_GROUPS[: self.revealed])
        img = np.ones((len(self.rows), T, 3))
        for r, row in enumerate(self.rows):
            if row["group"] not in shown:
                img[r, :] = rgb(COL["blank"])
                continue
            for t in range(T):
                v = g[r][t]
                if row["group"] == "text":
                    img[r, t] = rgb(COL["pad"] if v == S.PAD else COL["epad"] if v == S.EPAD else COL["text"])
                elif v < 0:
                    img[r, t] = rgb(COL["init"])
                else:
                    img[r, t] = shade(COL["sys" if row["group"].startswith("sys") else "usr"], v)
        return img

    def draw(self) -> None:
        fig = self.fig
        fig.clear()
        if self.panel == "idle":
            fig.text(0.5, 0.56, "W13 Demo 1 — a conversation laid out in seventeen streams", ha="center", fontsize=24, weight="bold")
            fig.text(0.5, 0.46, "1  the grid     2  three counts     3  the silent frames     4  the bill     p  play     h  menu", ha="center", fontsize=14, color="#555555")
            fig.text(0.5, 0.39, "Moshi itself does not run: this rebuilds its training target from the paper's rules", ha="center", fontsize=12, color="#888888")
            fig.text(0.995, 0.005, self._note(), ha="right", va="bottom", fontsize=8, color="#888888")
            return
        e = self.e
        T, c = e["counts"]["T"], e["counts"]
        gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 6.0, 2.2], left=0.12, right=0.985, top=0.93, bottom=0.05, hspace=0.34)
        fig.suptitle(f"{e['label']}   ·   {c['seconds']:.2f} s = {T} frames × {NSTR} streams   ·   acoustic delay {self.dly}", fontsize=14, weight="bold", x=0.12, ha="left")
        # 誰在出聲
        ax0 = fig.add_subplot(gs[0])
        for y, who, col in ((1, "usr", COL["usr"]), (0, "sys", COL["sys"])):
            a = np.array(e["act"][who])
            ax0.broken_barh([(s, n - s) for s, n in S.runs(a > 0)], (y + 0.15, 0.7), color=col)
        ax0.set_xlim(0, T); ax0.set_ylim(0, 2)
        ax0.set_yticks([0.5, 1.5]); ax0.set_yticklabels(["system speaking", "user speaking"], fontsize=11)
        ax0.tick_params(bottom=False, labelbottom=False)
        for s in ("top", "right", "bottom"):
            ax0.spines[s].set_visible(False)
        # 格子
        ax = fig.add_subplot(gs[1], sharex=ax0)
        ax.imshow(self._image(), aspect="auto", interpolation="nearest", extent=(0, T, len(self.rows), 0))
        bounds, ticks, labels, start = [], [], [], 0
        for g in S.STREAM_GROUPS:
            n = sum(r["group"] == g for r in self.rows)
            ticks.append(start + n / 2); labels.append(GROUP_EN[g]); start += n; bounds.append(start)
        for b in bounds[:-1]:
            ax.axhline(b, color="white", lw=2.5)
        ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=11)
        for lab, g in zip(ax.get_yticklabels(), S.STREAM_GROUPS):
            lab.set_color(COL["text"] if g == "text" else COL["sys"] if g.startswith("sys") else COL["usr"])
        sec = np.arange(0, T / FR + 1e-9, 1.0)
        ax.set_xticks(sec * FR); ax.set_xticklabels([f"{s:g}" for s in sec], fontsize=10)
        ax.set_xlabel(f"seconds   (one column = one frame = {1000 / FR:g} ms)", fontsize=11, labelpad=2)
        ax.tick_params(length=0)
        shown = self.revealed >= 1
        if shown and T <= 200:
            for t, v in enumerate(e["text"]["cells"]):
                if v not in (S.PAD, S.EPAD):
                    ax.text(t + 0.5, -0.12, v.replace("▁", "·"), rotation=90, ha="center", va="bottom", fontsize=8, color=COL["text"], clip_on=False)
        if self.panel == "silent":
            a = np.array(e["act"]["sys"])
            lo = 1
            for s, n in S.runs(a > 0):
                ax.add_patch(self.plt.Rectangle((s, lo), n - s, NQ, facecolor="white", alpha=0.82, edgecolor="none"))
        # 下面那一格
        axb = fig.add_subplot(gs[2])
        axb.axis("off")
        if self.panel == "silent":
            self._draw_silent(axb)
        else:
            lines = self.info or ["PAD  light violet      EPAD  amber      word token  violet (the piece is written above it)",
                                  "audio tokens: one shade per token id, within one colour per speaker      grey: initial value (delay)"]
            axb.text(0.0, 0.92, "\n".join(lines), transform=axb.transAxes, va="top", ha="left", fontsize=14, family="monospace", linespacing=1.6)
        fig.text(0.995, 0.005, self._note(), ha="right", va="bottom", fontsize=8, color="#888888")

    def _draw_silent(self, axb) -> None:
        e = self.e
        cs = e["census"]["sys_silent"]
        if not cs["frames"]:
            axb.text(0.0, 0.8, "the system speaks in every frame of this recording", transform=axb.transAxes, fontsize=14)
            return
        idx = [t for t, a in enumerate(e["act"]["sys"]) if not a]
        sem = [e["codes"]["sys"][0][t] for t in idx]
        n = len(idx)
        axb.axis("on")
        img = np.array([[shade(COL["sys"], v) for v in sem]])
        axb.imshow(img, aspect="auto", interpolation="nearest", extent=(0, n, 1, 0))
        axb.set_ylim(2.1, -1.5); axb.set_xlim(0, max(n, 1))
        axb.set_yticks([]); axb.set_xticks([])
        for s in axb.spines.values():
            s.set_visible(False)
        fs = 11 if n <= 60 else 9 if n <= 100 else 7
        for k, v in enumerate(sem):
            axb.text(k + 0.5, 0.5, str(v), rotation=90, ha="center", va="center", fontsize=fs, color="black")
        top = "   ".join(f"{t['token']} × {t['frames']}" for t in cs["top"][:5])
        axb.text(0, -0.3, f"the system's {n} silent frames, in order — the semantic token in each:   {cs['distinct_per_level'][0]} distinct", fontsize=13, weight="bold", va="bottom")
        axb.text(0, 1.25, f"most frequent:   {top}", fontsize=13, va="top", family="monospace")

    def menu(self) -> None:
        o = self.out
        o(f"\n  {len(self.order)} 段：{' '.join(self.order)}（現在：{self.cid}）")
        o("  1 格子一組一組上色   2 三個數   3 不出聲的格放大   4 帳   |   p 播   w 詞與 token   d delay 0↔1   z 全零過 Mimi   c 換一段   t 表   h 選單   q 離開")

    def dispatch(self, k: str | None) -> bool:
        if k == "1": self.panel_grid()
        elif k == "2": self.panel_counts()
        elif k == "3": self.panel_silent()
        elif k == "4": self.panel_bill()
        elif k == "p": self.play()
        elif k == "w": self.panel_words()
        elif k == "d": self.toggle_delay()
        elif k == "z": self.panel_zeros()
        elif k == "c": self.move()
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
        warnings.filterwarnings("ignore", message="Glyph .* missing from font")
        self.plt, self.pause = plt, 0.0
        d = CFG["display"]
        folder.mkdir(parents=True, exist_ok=True)

        def shot(name: str) -> None:
            self.fig = plt.figure(figsize=(d["fig_w"], d["fig_h"]))
            self.draw()
            self.fig.savefig(folder / f"{name}.png", dpi=100)
            plt.close(self.fig)
            self.fig = None

        for n in range(len(self.order)):
            cid = self.cid
            self.dispatch("1"); shot(f"{cid}_1_grid")
            self.dispatch("2"); shot(f"{cid}_2_counts")
            self.dispatch("3"); shot(f"{cid}_3_silent")
            self.dispatch("4"); shot(f"{cid}_4_bill")
            self.dispatch("w")
            if n == 0:
                self.dispatch("d"); shot(f"{cid}_delay0"); self.dispatch("d")
                self.dispatch("z")
            self.dispatch("c")
        self.table()

    def save(self, folder: Path, stem: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        log = {"time": C.now(), "tag": self.tag, "versions": versions(), "config": CFG, "store": self.store}
        (folder / f"{stem}.json").write_text(json.dumps(log, ensure_ascii=False, separators=(",", ":"), default=float) + "\n", encoding="utf-8")
        (folder / f"{stem}.txt").write_text(self.out.text(), encoding="utf-8")
        C.note(f"  存在 {folder}/（{stem}.json、{stem}.txt）")


# ── 素材 ─────────────────────────────────────────────────────────────────────
def real_clips() -> list[tuple[str, Path, str]]:
    out = []
    for cid in ORDER:
        c = CFG["clips"][cid]
        p = P(c["file"])
        if not p.exists():
            sys.exit(f"找不到 {p}")
        out.append((cid, p, c["label"]))
    return out


def fake_clips(folder: Path) -> list[tuple[str, Path, str]]:
    """合成兩段「對話」：使用者先說、系統接（有一小段重疊）；另一段系統全程不出聲。不是語音，只是有包絡的噪音。"""
    folder.mkdir(parents=True, exist_ok=True)
    sr, rng = 24000, np.random.default_rng(7)

    def burst(n: int, spans: list[tuple[float, float]], floor_db: float | None) -> np.ndarray:
        x = np.zeros(n) if floor_db is None else rng.standard_normal(n) * 10 ** (floor_db / 20)
        for a, b in spans:
            i, j = int(a * sr), int(b * sr)
            env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * np.arange(j - i) / sr) ** 2
            x[i:j] += 0.2 * env * rng.standard_normal(j - i)
        return x

    def write(name: str, usr: np.ndarray, sys_: np.ndarray) -> Path:
        p = folder / f"{name}.wav"
        st = np.stack([usr, sys_], axis=1)
        with wave.open(str(p), "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes(np.int16(np.clip(st, -1, 1) * 32767).tobytes())
        return p

    n = int(9.6 * sr)
    a = write("fake_a", burst(n, [(0.2, 4.6)], None), burst(n, [(4.2, 8.9)], -62.0))
    b = write("fake_b", burst(n, [(0.3, 2.0), (2.6, 5.5)], None), burst(n, [], -75.0))
    return [("fake_a", a, "FAKE A (synthetic noise bursts)"), ("fake_b", b, "FAKE B (the system never speaks)")]


def fake_store(out=print) -> dict:
    return analyse(fake_clips(FAKE), StandInMimi(), StandInTimer(), StandInTok(), out)


# ── fetch／check ─────────────────────────────────────────────────────────────
def fetch() -> None:
    from huggingface_hub import hf_hub_download, snapshot_download
    C.banner("fetch：Moshi 的文字 tokenizer（一個檔）；確認 Mimi 與 Whisper small 在快取裡")
    c = CFG["tokenizer"]
    lock = read_lock(LOCK)
    path = hf_hub_download(c["repo"], c["file"], revision=lock.get(c["repo"]))
    sha = Path(path).parent.name
    print(f"  {c['repo']} {c['file']} @ {sha[:8]}")
    LOCK.write_text(f"# 由 ./present.sh fetch 寫。Mimi 與 Whisper small 的 commit 分別讀 W6 Demo 1、W4 Demo 3 的 model.lock。\n{c['repo']} {sha}\n", encoding="utf-8")
    for repo, lockfile, pats in (("kyutai/mimi", P(CFG["mimi"]["dir"]) / "model.lock", ["*.json", "*.txt", "*.safetensors", "*.bin", "*.model"]),
                                 ("openai/whisper-small", P(CFG["words"]["dir"]) / "model.lock", ["*.json", "*.txt", "*.safetensors"])):
        rev = read_lock(lockfile).get(repo)
        p = snapshot_download(repo, revision=rev, allow_patterns=pats)
        print(f"  {repo} @ {Path(p).name[:8]}")
    print("下一步：./present.sh check")


def check(no_audio: bool = False) -> None:
    C.banner("check：課前體檢")
    res: dict = {"time": C.now(), "versions": versions()}
    print("  " + "  ".join(f"{k} {v}" for k, v in res["versions"].items() if k != "platform"))
    ok = True
    clips = real_clips()
    usr, sys_, sr = read_stereo(clips[0][1])
    # tokenizer
    try:
        tok = Tokenizer()
        ti = tok.info()
        res["tokenizer"] = {**ti, "examples": {w: tok.pieces(w) for w in ("Hello,", "I'm", "Moshi.")}}
        print(f"  tokenizer：{ti['vocab']} 個 piece；id {ti['pad'][0]} = {ti['pad'][1]}、id {ti['epad'][0]} = {ti['epad'][1]}；" + "、".join(f"{w} → {' '.join(p)}" for w, p in res["tokenizer"]["examples"].items()))
    except Exception as e:
        ok = False
        res["tokenizer"] = {"error": f"{type(e).__name__}: {e}"}
        print(f"  {C.RED}tokenizer 載不起來：{e}{C.RESET}")
    # Mimi：每個裝置各跑一次
    import torch
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    codes, res["mimi"] = {}, {}
    for dev in devs:
        try:
            t0 = time.perf_counter()
            m = Mimi(dev)
            load = time.perf_counter() - t0
            t0 = time.perf_counter()
            codes[dev] = m.encode(sys_, sr)
            enc = time.perf_counter() - t0
            full = m.codec.encode_all(sys_)[:NQ]
            res["mimi"][dev] = {**m.info(), "load_s": round(load, 2), "encode_s": round(enc, 3), "shape": list(codes[dev].shape),
                                "first_rows_equal_param": bool((full == codes[dev]).all())}
            print(f"  Mimi 在 {dev}：載入 {load:.1f} s、{len(sys_) / sr:.1f} s 的聲音 encode {enc:.2f} s → {codes[dev].shape}；"
                  f"「取頭 {NQ} 列」與「層數參數 = {NQ}」{'相同' if res['mimi'][dev]['first_rows_equal_param'] else '不同'}")
        except Exception as e:
            ok = False
            res["mimi"][dev] = {"error": f"{type(e).__name__}: {e}"}
            print(f"  {C.RED}Mimi 在 {dev} 失敗：{type(e).__name__}: {e}{C.RESET}")
    if "cpu" in codes and "mps" in codes:
        same = (codes["cpu"] == codes["mps"])
        res["mimi"]["cpu_vs_mps"] = {"equal_share": float(same.mean()), "per_level": [float(r.mean()) for r in same]}
        print(f"  cpu 對 mps：{pct(float(same.mean()), 2)} 的格相同；各層 {' '.join(pct(float(r.mean()), 0) for r in same)}")
    # 詞的時間
    try:
        t0 = time.perf_counter()
        timer = WordTimer()
        load = time.perf_counter() - t0
        t0 = time.perf_counter()
        ws = timer.words(sys_, sr)
        dt = time.perf_counter() - t0
        segs = S.energy_vad(sys_, sr)
        placed = S.place_words(ws, segs, True)
        res["words"] = {**timer.info(), "load_s": round(load, 2), "seconds": round(dt, 2), "words": placed, "segs": [list(s) for s in segs]}
        print(f"  Whisper small（{timer.info()['device']}）：載入 {load:.1f} s、{dt:.1f} s → {len(ws)} 個詞；開始時間在語音段之外而被移動的 {sum(w['moved'] for w in placed)} 個、沒有語音而不排的 {sum(w['dropped'] for w in placed)} 個")
        print("    " + " ".join(f"{w['word']}@{w['start']:.2f}" for w in ws[:12]) + (" …" if len(ws) > 12 else ""))
    except Exception as e:
        ok = False
        res["words"] = {"error": f"{type(e).__name__}: {e}"}
        print(f"  {C.RED}Whisper 失敗：{type(e).__name__}: {e}{C.RESET}")
    # 素材
    res["clips"] = {}
    for cid, p, _ in clips:
        u, s, r = read_stereo(p)
        res["clips"][cid] = {"fs": r, "seconds": round(len(s) / r, 3), "frames": S.n_frames(len(s), r, FR)}
        if r != 24000:
            ok = False
            print(f"  {C.RED}{cid} 是 {r} Hz，Mimi 要 24000{C.RESET}")
    print("  錄音：" + "、".join(f"{k} {v['seconds']:.2f} s = {v['frames']} 格" for k, v in res["clips"].items()))
    if not no_audio:
        try:
            import sounddevice as sd
            o = sd.query_devices(kind="output")
            res["audio_out"] = {"name": o["name"], "channels": int(o["max_output_channels"])}
            print(f"  輸出裝置：{o['name']}（{o['max_output_channels']} 聲道）" + ("" if o["max_output_channels"] >= 2 else f"  {C.AMBER}← 不是立體聲，左右分不開{C.RESET}"))
        except Exception as e:
            res["audio_out"] = {"error": str(e)}
            print(f"  {C.AMBER}查不到輸出裝置：{e}{C.RESET}")
    res["ok"] = ok
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"  → runs/check.json   {'✓ 可以彩排：./present.sh rehearse' if ok else C.RED + '✗ 有東西沒過' + C.RESET}")
    if not ok:
        sys.exit(1)


# ── export ───────────────────────────────────────────────────────────────────
def summary(store: dict) -> dict:
    out = {}
    for cid in store["order"]:
        e = store["clips"][cid]
        cs, sp = e["census"]["sys_silent"], e["census"]["sys_speaking"]
        out[cid] = {"label": e["label"], "file": e["file"], "seconds": e["counts"]["seconds"], "T": e["counts"]["T"],
                    "segs": e["segs"], "p_sil": e["counts"]["p_sil"], "sys_silent_frames": e["counts"]["sys_silent_frames"],
                    "p_sil_usr": e["counts"]["p_sil_usr"], "both_speaking_frames": e["counts"]["both_speaking_frames"],
                    "text_all": e["counts"]["text_all"], "text_while_speaking": e["counts"]["text_while_speaking"],
                    "words": len(e["words"]), "words_moved": sum(w["moved"] for w in e["words"]), "words_dropped": sum(w["dropped"] for w in e["words"]),
                    "silent": {k: cs[k] for k in ("frames", "distinct_per_level", "distinct_frames", "top", "runs")},
                    "speaking": {k: sp[k] for k in ("frames", "distinct_per_level", "distinct_frames")},
                    "level_db": e["counts"]["level_db"], "bill": e["bill"]}
    return out


def export() -> None:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    st = log["store"]
    if "STAND-IN" in st["how"]:
        sys.exit("runs/rehearsal/ 是替身跑的，不匯出")
    data = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    data["demo1"] = {"source": "demos/w13_d1_seventeen_streams/runs/rehearsal/rehearsal.json", "time": log["time"], "how": st["how"],
                     "audio": st["source"], "frame_rate": st["frame_rate"], "n_q": st["n_q"], "n_dly": st["n_dly"], "n_str": st["n_str"],
                     "activity": "energy detector (streams.energy_vad); a frame counts as speaking when at least half of it is covered",
                     "versions": {k: log["versions"].get(k) for k in ("python", "numpy", "torch", "transformers", "sentencepiece")},
                     "models": st["models"], "default": CFG["clips"]["default"], "order": st["order"], "clips": summary(st),
                     "zeros": {k: st["zeros"][k] for k in ("seconds", "T", "skip_frames", "after_skip")}}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    d = data["demo1"]["clips"][data["demo1"]["default"]]
    print(f"→ {METRICS}（demo1：{len(st['order'])} 段；{data['demo1']['default']} 的 p_sil = {pct(d['p_sil'])}）")


# ── selftest ─────────────────────────────────────────────────────────────────
def selftest() -> None:
    C.banner("selftest（不需要模型）", C.AMBER)
    bad = 0

    def chk(name: str, cond: bool, extra: str = "") -> None:
        nonlocal bad
        bad += not cond
        print(f"  {'✓' if cond else C.RED + '✗' + C.RESET} {name}{'  ' + extra if extra else ''}")

    # 式 5：論文那張圖的例子
    w = [{"word": "Hello,", "used_start": 5 / FR, "pieces": ["Hello,"]}, {"word": "I'm", "used_start": 8 / FR, "pieces": ["▁I", "'", "m"]},
         {"word": "Moshi", "used_start": 11 / FR, "pieces": ["▁M", "oshi"]}]
    r = S.text_stream(w, 16, FR)
    want = [S.PAD] * 4 + [S.EPAD, "Hello,", S.PAD, S.EPAD, "▁I", "'", "m", "▁M", "oshi"] + [S.PAD] * 3
    chk("式 5：Hello, PAD EPAD ▁I ' m ▁M oshi PAD…（EPAD 不蓋掉前一個詞的 token）", r["cells"] == want and r["epad_skipped"] == 1 and r["overwritten"] == 0)
    r = S.text_stream([{"word": "Hi", "used_start": 0.0, "pieces": ["▁Hi"]}], 4, FR)
    chk("式 5：詞從第一格開始 → EPAD 放第一格、token 往後移", r["cells"] == [S.EPAD, "▁Hi", S.PAD, S.PAD])
    r = S.text_stream([{"word": "a", "used_start": 0.08, "pieces": ["▁a", "b", "c"]}, {"word": "d", "used_start": 0.16, "pieces": ["▁d"]}], 3, FR)
    chk("式 5：後面的詞蓋掉前面的 token、排到結尾之外的丟掉——都有數", r["cells"] == [S.EPAD, "▁a", "▁d"] and r["overwritten"] == 1 and r["cut"] == 1 and r["epad_skipped"] == 1)
    r = S.text_stream([{"word": "x", "used_start": 0.4, "pieces": ["▁x"], "dropped": True}], 8, FR)
    chk("不排的詞不進文字串流", r["cells"] == [S.PAD] * 8)
    sh = S.text_shares(want)
    chk("padding 的比例", sh["pad"] == 8 and sh["epad"] == 2 and sh["tokens"] == 6 and abs(sh["padding_share"] - 10 / 16) < 1e-12)
    # 詞對上語音段
    pw = S.place_words([{"word": "Yeah", "start": 0.0, "end": 5.7}, {"word": "I", "start": 5.9, "end": 6.3}, {"word": "you", "start": 12.0, "end": 13.0}], [(5.28, 10.33)])
    chk("詞的開始在語音段之外 → 移到那一段的起點；整個範圍沒有語音 → 不排", pw[0]["moved"] and pw[0]["used_start"] == 5.28 and not pw[1]["moved"] and pw[2]["dropped"])
    pw = S.place_words([{"word": "Yeah", "start": 0.0, "end": 5.7}], [(5.28, 10.33)], snap=False)
    chk("snap_to_speech = false 時原樣使用", pw[0]["used_start"] == 0.0 and not pw[0]["moved"])
    # delay 與 17 條
    codes = np.arange(NQ * 6).reshape(NQ, 6)
    d = S.delay(codes, 1)
    chk("delay：semantic 不動、其餘往後移一格、空出來的是初始值", (d[0] == codes[0]).all() and (d[1:, 1:] == codes[1:, :-1]).all() and (d[1:, 0] == -1).all() and (S.delay(codes, 0) == codes).all())
    rows = S.stream_rows(NQ)
    chk(f"一格 {NSTR} 條，順序：文字、系統 semantic、系統 acoustic、使用者 semantic、使用者 acoustic",
        len(rows) == NSTR and [r["group"] for r in rows] == ["text", "sys_sem"] + ["sys_ac"] * (NQ - 1) + ["usr_sem"] + ["usr_ac"] * (NQ - 1))
    # 活動偵測
    sr, rng = 24000, np.random.default_rng(0)
    x = rng.standard_normal(sr * 4) * 1e-3
    x[sr:2 * sr] += 0.2 * rng.standard_normal(sr)
    segs = S.energy_vad(x, sr)
    chk("能量式偵測：1–2 秒的一段", len(segs) == 1 and abs(segs[0][0] - 1.0) < 0.05 and abs(segs[0][1] - 2.0) < 0.05, str(segs))
    chk("動態範圍不到 12 dB → 整條沒有語音", S.energy_vad(rng.standard_normal(sr * 2) * 1e-3, sr) == [])
    a = S.frame_activity([(1.01, 2.0)], 50, FR)
    chk("一格蓋到一半以上才算出聲", int(a.sum()) == 12 and a[12] == 0 and a[13] == 1 and a[24] == 1 and a[25] == 0, f"{int(a.sum())} 格")
    ref = DEMOS.parent / "slides" / "scripts" / "analyze_duplex_audio.py"
    if ref.exists():
        A = load_module("analyze_duplex_audio", ref)
        theirs = [(round(float(s), 4), round(float(e), 4)) for s, e in A.vad(x.astype(np.float32), sr)[0]]
        chk("與 slides/scripts/analyze_duplex_audio.py 的 vad() 同一個結果", theirs == segs)
    chk("Mimi 的格數：10.8 s → 135、10.9 s → 137", S.n_frames(int(10.8 * sr), sr, FR) == 135 and S.n_frames(261599, sr, FR) == 137)
    # 數
    cz = S.token_census(np.array([[5, 5, 7, 5, 9], [1, 1, 1, 1, 2]]), np.array([1, 1, 1, 1, 0]))
    chk("census：幾種、最常見、連續幾格", cz["distinct_per_level"] == [2, 1] and cz["top"][0] == {"token": 5, "frames": 3, "share": 0.75} and cz["runs"] == [[5, 2], [7, 1], [5, 1]] and cz["distinct_frames"] == 2)
    b = S.bill(135, NQ, FR)
    chk("帳：17 × 135 = 2295 對 135；每秒 212.5 對 12.5；小模型 8 × 135（文字不是 depth 的一步，4.186）", b["positions_flattened"] == 2295 and b["positions_summed"] == 135 and b["per_second"]["flattened"] == 212.5 and b["depth_steps_in_use"] == 1080 and b["per_second"]["depth_in_use"] == 100)
    dj = ASSETS / "w13-data.json"
    if dj.exists():
        m = json.loads(dj.read_text(encoding="utf-8"))["moshi"]
        chk("設定檔對 w13-data.json → moshi", m["frame_rate_hz"] == FR and m["N_q"] == NQ and m["N_str"] == NSTR and m["acoustic_delay_frames"]["later_stages"] == NDLY
            and m["per_second"]["flattened_backbone_steps"] == b["per_second"]["flattened"] and m["N_dep_in_use"] == NQ
            and m["per_second"]["depth_steps"] == b["per_second"]["depth_in_use"])
    # fake 整條流程
    import matplotlib
    matplotlib.use("Agg")
    out, real_play, real_note = Out(quiet=True), C.play, C.note
    C.note = lambda *a, **k: None
    try:
        store = fake_store(lambda *a: None)
        dm = Demo(out, store, FAKE, tag="selftest")
        tmp = RUNS / "_selftest"
        dm.run_all(tmp)
        dm.save(tmp, "selftest")
    finally:
        C.play, C.note = real_play, real_note
    ea, eb = store["clips"]["fake_a"], store["clips"]["fake_b"]
    chk("fake：整條流程走完、圖存得出來", (tmp / "fake_a_1_grid.png").exists() and (tmp / "fake_b_3_silent.png").exists() and (tmp / "selftest.json").exists())
    chk("fake：格子是 17 × T", len(dm.grid()) == NSTR and all(len(r) == dm.e["counts"]["T"] for r in dm.grid()))
    chk("fake A：系統不出聲的格、詞的第一個被移到語音段的起點", 0.4 < ea["counts"]["p_sil"] < 0.6 and ea["words"][0]["moved"] and not ea["words"][0]["dropped"], pct(ea["counts"]["p_sil"]))
    chk("fake B：系統全程不出聲 → 唯一的詞不排、文字串流全是 PAD", eb["counts"]["p_sil"] == 1.0 and eb["words"][0]["dropped"] and eb["counts"]["text_all"]["pad"] == eb["counts"]["T"])
    back = json.loads((tmp / "selftest.json").read_text(encoding="utf-8"))["store"]
    chk("存出去再讀回來是同一份", json.dumps(back, sort_keys=True, default=float) == json.dumps(json.loads(json.dumps(store, default=float)), sort_keys=True))
    # 彩排紀錄對投影片的 json
    src = REHEARSAL / "rehearsal.json"
    if src.exists() and METRICS.exists():
        st = json.loads(src.read_text(encoding="utf-8"))["store"]
        mj = json.loads(METRICS.read_text(encoding="utf-8")).get("demo1")
        chk("runs/rehearsal/ 對 w13-metrics.json → demo1", mj is not None and json.dumps(mj["clips"], sort_keys=True) == json.dumps(json.loads(json.dumps(summary(st), default=float)), sort_keys=True))
    else:
        C.note("  （還沒有彩排紀錄或 w13-metrics.json，那一項跳過）")
    print(f"\n{'全部通過' if not bad else C.RED + str(bad) + ' 項沒過' + C.RESET}")
    if bad:
        sys.exit(1)


def build_replay(out: Out) -> Demo:
    src = REHEARSAL / "rehearsal.json"
    if not src.exists():
        sys.exit("沒有 runs/rehearsal/rehearsal.json，先跑 ./present.sh rehearse")
    log = json.loads(src.read_text(encoding="utf-8"))
    out.banner(f"REPLAY：{log['time']} 的彩排（{len(log['store']['order'])} 段）", C.AMBER)
    return Demo(out, log["store"], HERE / "audio", tag=f"replay of {log['time'][:10]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "rehearse", "replay", "fetch", "check", "fake", "selftest", "export"])
    ap.add_argument("--no-plot", action="store_true", help="不開視窗，鍵在終端機按")
    ap.add_argument("--no-audio", action="store_true", help="check：跳過音訊裝置")
    ap.add_argument("--preview", action="store_true", help="rehearse：寫到 runs/preview/，不匯出")
    ap.add_argument("--device", help="show／rehearse：Mimi 的裝置（cpu／mps；不給 = 設定檔）")
    args = ap.parse_args()
    if args.cmd == "fetch": fetch(); return
    if args.cmd == "check": check(args.no_audio); return
    if args.cmd == "selftest": selftest(); return
    if args.cmd == "export": export(); return

    if args.cmd == "rehearse" or args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
    out = Out()
    out.banner("W13 Demo 1: a conversation laid out in seventeen streams")
    if args.cmd == "replay":
        d = build_replay(out)
    elif args.cmd == "fake":
        out(f"  {C.AMBER}FAKE：合成的兩條聲道與替身。數字沒有意義，只用來演練按鍵。{C.RESET}")
        d = Demo(out, fake_store(out), FAKE, tag="FAKE")
    else:
        t0 = time.perf_counter()
        mimi, timer, tok = Mimi(args.device), WordTimer(), Tokenizer()
        out(f"  三樣東西載入 {time.perf_counter() - t0:.1f} 秒。")
        t0 = time.perf_counter()
        store = analyse(real_clips(), mimi, timer, tok, out)
        out(f"  {len(store['order'])} 段算完 {time.perf_counter() - t0:.1f} 秒。{store['how']}")
        d = Demo(out, store, HERE / "audio", tag="rehearsal" if args.cmd == "rehearse" else "")
    if args.cmd == "rehearse":
        folder = RUNS / "preview" if args.preview else REHEARSAL
        d.run_all(folder)
        d.save(folder, "rehearsal")
        if args.preview:
            print(f"\n--preview：寫在 {folder}/，沒有匯出。")
            return
        export()
        print("\n下一步：./present.sh 自己按一遍 1 2 3 4 p w d d z c t；runs/rehearsal/*.png 看過；數字回填 p31 的表。")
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
