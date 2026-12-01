# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W13 demo 2 的子程序：在 moshi-mlx 自己的環境裡跑 Moshi，一格一格計時。demo.py 用子程序叫它，兩邊只交換檔案與一行一筆的 json。

  run        載一份權重，餵一個 wav（或麥克風），每一格記：Mimi 編碼、大模型、小模型、Mimi 解碼各幾毫秒；
             這一格比它的期限晚多少；文字 token；輸出的音量；MLX 佔用的記憶體；KV cache 的位置。
             中途報錯（例如 Mimi 的位置表在第 4096 格走完，frame_clock.codec_stop()）就停在那一格：
             done 訊息的 stopped_by 記哪一格、哪一段、錯誤訊息，之前的格照樣寫進 frames.csv／session.wav／tokens.npz
  cachetest  不需要權重：用 moshi_mlx 的 Transformer 類別（小尺寸、一層）逐步擾動輸入，
             看每一步的輸出依賴過去的哪幾步，對 frame_clock.attended() 的推算
  info       這個環境的版本

計時的作法：moshi_mlx 的 Lm._sample 先跑大模型（Temporal Transformer）、取文字 token，再叫 depformer.sample 跑小模型。
這裡把 depformer.sample 包一層：進去之前先 mx.eval 大模型的輸出（MLX 是惰性的，不 eval 量不到），出來之後 eval 它的 token。
  tmp  = 這一格開始 → 大模型的輸出與文字 token 算完
  dep  = 小模型的 len(depformer.slices) 步
  rest = 之後到語音 token 取出來為止（記帳）
--no-split 不包那一層（只量 lm 的總和），用來看包那一層本身花多少。
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_clock as F  # noqa: E402

FS, HOP = 24000, 1920
PAD_IDS = (0, 3)                     # moshi_mlx 印字時跳過的兩個 id（run_inference.py、local.py）
_REAL_STDOUT = sys.stdout


def emit(ev: str, **kw) -> None:
    """給 demo.py 的訊息：一行一筆，@@ 開頭（其他套件印到 stdout 的東西不會混進來）。"""
    _REAL_STDOUT.write("@@" + json.dumps({"ev": ev, **kw}, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


def now() -> float:
    return time.perf_counter()


def mem_gb(mx) -> tuple[float | None, float | None]:
    for mod in (mx, getattr(mx, "metal", None)):
        if mod is not None and hasattr(mod, "get_active_memory"):
            try:
                return mod.get_active_memory() / 2**30, mod.get_peak_memory() / 2**30
            except Exception:
                pass
    return None, None


def versions() -> dict:
    import importlib.metadata as md
    import platform
    out = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine()}
    for p in ("moshi-mlx", "mlx", "rustymimi", "numpy", "sentencepiece", "sounddevice", "huggingface-hub", "safetensors"):
        try:
            out[p] = md.version(p)
        except Exception:
            out[p] = None
    try:
        import mlx.core as mx
        out["mlx_device"] = str(mx.default_device())
    except Exception as e:
        out["mlx_device"] = f"?（{e}）"
    return out


# ── 權重 ─────────────────────────────────────────────────────────────────────
def load_lm(model_file: str, bits: int):
    """照 moshi_mlx/local.py 的 server()：config_v0_1、bfloat16、quantize（4 → group 32、8 → group 64）、load_weights、warmup。"""
    import mlx.core as mx
    import mlx.nn as nn
    from moshi_mlx import models
    mx.random.seed(299792458)
    cfg = models.config_v0_1()
    model = models.Lm(cfg)
    model.set_dtype(mx.bfloat16)
    if bits in (4, 8):
        nn.quantize(model, bits=bits, group_size=32 if bits == 4 else 64)
    t0 = now()
    model.load_weights(model_file, strict=True)
    mx.eval(model.parameters())
    t1 = now()
    model.warmup()
    t2 = now()
    return model, cfg, {"load_s": t1 - t0, "warmup_s": t2 - t1}


def model_facts(model, cfg) -> dict:
    c = model.transformer_cache[0].self_attn
    return {"depth_slices": len(model.depformer.slices), "generated_codebooks": cfg.generated_codebooks, "other_codebooks": cfg.other_codebooks,
            "audio_codebooks": cfg.audio_codebooks, "audio_delays": list(cfg.audio_delays),
            "temporal": {"layers": cfg.transformer.num_layers, "d_model": cfg.transformer.d_model, "context": cfg.transformer.context,
                         "cache_class": type(c).__name__, "cache_max_size": getattr(c, "max_size", None), "cache_keep": getattr(c, "keep", None)},
            "depth": {"layers": cfg.depformer.transformer.num_layers, "d_model": cfg.depformer.transformer.d_model,
                      "context": cfg.depformer.transformer.context},
            "text_from": "text_linear on the temporal transformer's output (Lm._sample); the depth transformer does not produce it"}


class Splitter:
    """把 depformer.sample 包一層，量大模型與小模型各自的時間。"""

    def __init__(self, model, mx):
        self.t1 = self.t2 = None
        orig = model.depformer.sample

        def timed(main_transformer_out, sampler, text_token, cache, cfg_coef=1.0):
            mx.eval(main_transformer_out, text_token)
            self.t1 = now()
            out = orig(main_transformer_out, sampler, text_token, cache, cfg_coef=cfg_coef)
            mx.eval(out)
            self.t2 = now()
            return out

        model.depformer.sample = timed


# ── 輸入 ─────────────────────────────────────────────────────────────────────
def read_mono(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == FS and w.getsampwidth() == 2, f"{path}：要 24 kHz、16-bit"
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())[:, 0]
    return (x / 32768.0).astype(np.float32)


class FileSource:
    """wav 當使用者。paced：第 i 格在 t0 + (i + 1) × 80 ms「到齊」，到齊之前不處理（跟現場一樣）；否則一格接一格全速跑。"""

    def __init__(self, path: str, frames: int, paced: bool):
        x = read_mono(path)
        need = frames * HOP
        self.x = np.tile(x, int(np.ceil(need / len(x))))[:need] if len(x) < need else x[:need]
        self.frames, self.paced, self.t0 = frames, paced, None
        self.underruns = 0

    def start(self) -> None:
        self.t0 = now()

    def get(self, i: int) -> tuple[np.ndarray, float | None, int]:
        if i >= self.frames:
            raise StopIteration
        due = None
        if self.paced:
            due = self.t0 + (i + 1) * HOP / FS
            d = due - now()
            if d > 0:
                time.sleep(d)
        behind = 0 if due is None else max(0, int((now() - due) * FS / HOP))
        return self.x[i * HOP:(i + 1) * HOP], due, behind

    def put(self, pcm: np.ndarray) -> None:
        pass

    def stop(self) -> None:
        pass


class MicSource:
    """麥克風當使用者，回答從輸出裝置播。照 moshi_mlx/local.py：輸入、輸出各一個 stream，一格 1920 個樣本；callback 只搬資料。"""

    def __init__(self, frames: int):
        import sounddevice as sd
        self.frames, self.underruns, self.started = frames, 0, False
        self.inq: queue.Queue = queue.Queue()
        self.outq: queue.Queue = queue.Queue()

        def on_in(indata, n, t, status):
            self.inq.put((now(), indata[:, 0].astype(np.float32)))

        def on_out(outdata, n, t, status):
            try:
                outdata[:, 0] = self.outq.get_nowait()
                self.started = True
            except queue.Empty:
                outdata[:] = 0
                if self.started:                         # 第一格的回答到之前沒有東西可播，不算斷
                    self.underruns += 1

        self.ins = sd.InputStream(samplerate=FS, channels=1, blocksize=HOP, dtype="float32", callback=on_in)
        self.outs = sd.OutputStream(samplerate=FS, channels=1, blocksize=HOP, dtype="float32", callback=on_out)

    def start(self) -> None:
        self.outs.start()
        self.ins.start()

    def get(self, i: int) -> tuple[np.ndarray, float | None, int]:
        if i >= self.frames:
            raise StopIteration
        due, x = self.inq.get()
        return x, due, self.inq.qsize()

    def put(self, pcm: np.ndarray) -> None:
        self.outq.put(pcm)

    def stop(self) -> None:
        for st in (self.ins, self.outs):
            st.stop()
            st.close()


def stdin_watch(flag: threading.Event, go: threading.Event) -> None:
    for line in sys.stdin:
        w = line.strip()
        if w == "go":
            go.set()
        elif w in ("stop", "quit"):
            flag.set()
            go.set()
            if w == "quit":
                return


# ── run ──────────────────────────────────────────────────────────────────────
def run(a) -> None:
    import mlx.core as mx
    import rustymimi
    import sentencepiece
    from moshi_mlx import models, utils

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr                              # 其他套件的 print 走 stderr；協定只走 emit()
    emit("loading", variant=a.variant, file=a.model_file)
    model, cfg, tl = load_lm(a.model_file, a.bits)
    facts = model_facts(model, cfg)
    act, peak = mem_gb(mx)
    spm = sentencepiece.SentencePieceProcessor(a.tokenizer_file)
    mimi = rustymimi.Tokenizer(a.mimi_file, num_codebooks=max(cfg.generated_codebooks, cfg.other_codebooks))
    split = None if a.no_split else Splitter(model, mx)
    samp = dict(temp=a.temp) if a.sampler == "local" else None
    text_s = utils.Sampler(**samp) if samp else utils.Sampler(top_k=25, temp=a.temp)
    audio_s = utils.Sampler(**samp) if samp else utils.Sampler(top_k=250, temp=a.temp)
    gen = models.LmGen(model=model, max_steps=a.frames + 5, text_sampler=text_s, audio_sampler=audio_s, check=False)
    emit("ready", variant=a.variant, facts=facts, mem_gb=act, mem_peak_gb=peak, versions=versions(), **tl)

    stop, go = threading.Event(), threading.Event()
    threading.Thread(target=stdin_watch, args=(stop, go), daemon=True).start()
    if a.wait_go:
        go.wait()
        if stop.is_set():
            emit("done", variant=a.variant, frames=0, stopped=True)
            return

    src = MicSource(a.frames) if a.input == "mic" else FileSource(a.input, a.frames, not a.fast)
    cols = ("enc", "tmp", "dep", "rest", "lm", "dec", "lag", "behind", "tok", "out_db", "mem_gb", "c_offset", "c_idx", "c_len")
    rows: list[tuple] = []
    pieces: list[str] = []
    pcm_in, pcm_out = [], []
    cache0 = model.transformer_cache[0].self_attn
    oc = cfg.other_codebooks
    src.start()
    emit("started", variant=a.variant, input=a.input, paced=not a.fast, t=time.time())
    i, stage, stopped_by = 0, "", None
    try:
        while not stop.is_set():
            try:
                x, due, behind = src.get(i)
            except StopIteration:
                break
            t_in = now()
            stage = "mimi.encode_step"
            codes = mimi.encode_step(np.ascontiguousarray(x, np.float32)[None, None, :])
            other = mx.array(codes).transpose(0, 2, 1)[:, :, :oc]
            t0 = now()
            stage = "LmGen.step"
            text = gen.step(other[0])
            tok = int(text[0].item())
            at = gen.last_audio_tokens()
            at_np = None if at is None else np.array(at[:, :, None]).astype(np.uint32)
            t3 = now()
            y = np.zeros(HOP, np.float32)
            stage = "mimi.decode_step"
            if at_np is not None:
                y = np.asarray(mimi.decode_step(at_np))[0, 0].astype(np.float32)
            stage = ""
            t4 = now()
            src.put(y)
            lag = None if due is None else (t4 - due) * 1e3
            tmp = dep = rest = None
            if split is not None and split.t1 is not None:
                tmp, dep, rest = (split.t1 - t0) * 1e3, (split.t2 - split.t1) * 1e3, (t3 - split.t2) * 1e3
            piece = "" if tok in PAD_IDS else spm.id_to_piece(tok)
            db = float(20 * np.log10(max(float(np.sqrt(np.mean(y.astype(np.float64) ** 2))), 1e-6)))
            m = mem_gb(mx)[0] if i % 25 == 0 else None
            row = ((t0 - t_in) * 1e3, tmp, dep, rest, (t3 - t0) * 1e3, (t4 - t3) * 1e3, lag, behind, tok, db, m,
                   int(cache0.offset), int(getattr(cache0, "_idx", -1)), int(cache0.keys.shape[2]))
            rows.append(row)
            pieces.append(piece)
            pcm_in.append(np.asarray(x, np.float32))
            pcm_out.append(y)
            if a.stream:
                emit("frame", i=i, enc=row[0], tmp=tmp, dep=dep, lm=row[4], dec=row[5], lag=lag, behind=behind, piece=piece, db=db, mem=m)
            elif i % a.report == 0:
                emit("progress", i=i, of=a.frames, lm=row[4], lag=lag, mem=m)
            i += 1
    except KeyboardInterrupt:
        pass
    except Exception as e:                               # 程式自己停了（2026-12-01 的彩排：第 4096 格的 mimi.encode_step）——照實記，前面的格照存
        import traceback
        traceback.print_exc()
        stopped_by = {"frame": i, "stage": stage or "?", "error": f"{type(e).__name__}: {e}"}
    finally:
        src.stop()

    n = len(rows)
    with (out / "frames.csv").open("w", encoding="utf-8") as f:
        f.write("i," + ",".join(cols) + ",piece\n")
        for k, r in enumerate(rows):
            f.write(str(k) + "," + ",".join("" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r)
                    + "," + json.dumps(pieces[k], ensure_ascii=False) + "\n")
    if n:
        st = np.stack([np.concatenate(pcm_in), np.concatenate(pcm_out)], axis=1)
        with wave.open(str(out / "session.wav"), "wb") as w:
            w.setnchannels(2), w.setsampwidth(2), w.setframerate(FS)
            w.writeframes(np.int16(np.clip(st, -1, 1) * 32767).tobytes())
        np.savez_compressed(out / "tokens.npz", gen_sequence=np.array(gen.gen_sequence[0, :, :n]).astype(np.int16))
    act, peak = mem_gb(mx)
    emit("done", variant=a.variant, frames=n, stopped=stop.is_set(), stopped_by=stopped_by, underruns=src.underruns, mem_gb=act, mem_peak_gb=peak,
         split=split is not None, out=str(out))


# ── cachetest ────────────────────────────────────────────────────────────────
def cachetest(a) -> None:
    import mlx.core as mx
    from moshi_mlx.modules.transformer import Transformer, TransformerConfig
    ctx, mxs, steps = a.context, a.max_size, a.steps
    cfg = TransformerConfig(d_model=32, num_heads=4, num_layers=1, causal=True, norm_first=True, bias_ff=False, bias_attn=False,
                            layer_scale=None, positional_embedding="rope", use_conv_block=False, cross_attention=False,
                            conv_kernel_size=3, use_conv_bias=True, gating=True, norm="rms_norm", context=ctx, max_period=10000,
                            max_seq_len=mxs, kv_repeat=1, dim_feedforward=64, conv_layout=False)
    mx.random.seed(0)
    tr = Transformer(cfg)
    mx.eval(tr.parameters())
    xs = mx.random.normal((steps, 1, 1, 32))

    def go(perturb: int | None) -> np.ndarray:
        cache, outs = tr.make_rot_cache(), []
        for s in range(steps):
            y = tr(xs[s] + (5.0 if perturb == s else 0.0), cache=cache)
            mx.eval(y)
            outs.append(np.array(y.astype(mx.float32))[0, 0])
        return np.stack(outs)

    base = go(None)
    seen = np.zeros((steps, steps), bool)
    for j in range(steps):
        seen[:, j] = np.abs(go(j) - base).max(axis=1) > 1e-6
    bad = []
    for s in range(steps):
        got = set(np.nonzero(seen[s])[0].tolist()) - {s}
        want = set(F.attended(s, ctx, mxs).tolist()) - {s}
        if got != want:
            bad.append(s)
    lo = mxs - ctx - 1
    upto = steps - mxs                                   # 只看後面至少還有一整圈的那些步
    never = [j for j in range(upto) if not seen[j + 1:, j].any()]
    want_never = [j for j in range(upto) if j >= mxs and (j % mxs) < lo]
    emit("cachetest", context=ctx, max_size=mxs, steps=steps, mismatched_steps=bad, ok=(not bad) and never == want_never,
         cache_class=type(tr.make_rot_cache()[0].self_attn).__name__,
         never_seen_by_any_later_step=never, predicted_never_seen=want_never, versions=versions())


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--variant", required=True)
    r.add_argument("--bits", type=int, default=0)
    r.add_argument("--model-file", required=True)
    r.add_argument("--mimi-file", required=True)
    r.add_argument("--tokenizer-file", required=True)
    r.add_argument("--input", required=True, help="wav 的路徑，或 mic")
    r.add_argument("--frames", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--fast", action="store_true")
    r.add_argument("--no-split", action="store_true")
    r.add_argument("--wait-go", action="store_true")
    r.add_argument("--stream", action="store_true", help="每一格送一筆（課堂的畫面用）；否則每 --report 格送一筆進度")
    r.add_argument("--report", type=int, default=125)
    r.add_argument("--sampler", default="local", choices=["local", "run_inference"])
    r.add_argument("--temp", type=float, default=0.8)
    c = sub.add_parser("cachetest")
    c.add_argument("--context", type=int, default=30)
    c.add_argument("--max-size", type=int, default=40)
    c.add_argument("--steps", type=int, default=130)
    sub.add_parser("info")
    a = p.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "cachetest":
        cachetest(a)
    else:
        emit("info", versions=versions())


if __name__ == "__main__":
    main()
