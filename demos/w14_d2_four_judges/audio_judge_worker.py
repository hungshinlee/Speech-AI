# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""Judge c of W14 demo 2: an audio LM that listens to the recording and answers the same question.

Runs in ../.venv-sts (the environment of W11 demo 2: the newer mlx-audio with the `sts` module). demo.py
starts it as a child process; one JSON object per line on stdin, one per line on stdout:

    {"cmd": "load", "repo": ..., "revision": ...}
    {"cmd": "judge", "wav": <stereo 16-bit WAV>, "prompt": ..., "fs": 16000, "max_new_tokens": ..., "temperature": ..., "thinking": false}
    {"cmd": "quit"}

The model takes one channel: the two channels are averaged and resampled to `fs`. The call is the one
W11 demo 2 uses for "spoken question in, text out", with the written question in the same turn.
"""
from __future__ import annotations

import json
import sys
import time
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np

REAL_OUT = sys.stdout
sys.stdout = sys.stderr                     # anything a library prints goes to stderr; the protocol owns stdout


def say(obj: dict) -> None:
    REAL_OUT.write(json.dumps(obj, ensure_ascii=False, default=float) + "\n")
    REAL_OUT.flush()


def versions() -> dict:
    from importlib import metadata
    out = {"python": sys.version.split()[0]}
    for pkg in ("mlx", "mlx-audio", "mlx-lm", "numpy", "scipy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def local_snapshot(repo: str, sha: str | None) -> str:
    from huggingface_hub import constants, snapshot_download
    try:
        return snapshot_download(repo, revision=sha, local_files_only=True)
    except Exception:
        root = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots"
        for c in ([root / sha] if sha else sorted(root.glob("*"))):
            if (c / "config.json").exists():
                return str(c)
        raise FileNotFoundError(f"{repo} is not in the cache: run ./present.sh fetch in ../w11_d2_typed_vs_spoken")


def mixdown(path: str, fs: int) -> np.ndarray:
    """Stereo 16-bit WAV -> one channel (the mean of the two) at fs, float32."""
    from scipy.signal import resample_poly
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16-bit")
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    x = x.reshape(-1, ch).mean(axis=1)
    if sr != fs:
        r = Fraction(fs, sr)
        x = resample_poly(x, r.numerator, r.denominator)
    return x.astype(np.float32)


def main() -> None:
    model = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "quit":
                say({"ok": True})
                return
            if cmd == "load":
                from mlx_audio.sts import load
                t0 = time.perf_counter()
                model = load(local_snapshot(req["repo"], req.get("revision")), strict=True)
                say({"ok": True, "load_s": round(time.perf_counter() - t0, 2), "versions": versions()})
            elif cmd == "judge":
                if model is None:
                    raise RuntimeError("load first")
                x = mixdown(req["wav"], int(req["fs"]))
                t0 = time.perf_counter()
                res = model.generate(x, text=req["prompt"], task="speech_to_text", sample_rate=int(req["fs"]),
                                     max_new_tokens=int(req["max_new_tokens"]), temperature=float(req["temperature"]),
                                     thinking=bool(req["thinking"]), system_prompt=None)
                say({"ok": True, "reply": res.text, "t": round(time.perf_counter() - t0, 2), "n_in": int(getattr(res, "prompt_tokens", 0) or 0),
                     "n_tok": int(getattr(res, "generation_tokens", 0) or 0), "audio_s": round(len(x) / int(req["fs"]), 2)})
            else:
                raise ValueError(f"unknown cmd {cmd!r}")
        except Exception as e:                                  # one failed request must not end the session
            say({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
