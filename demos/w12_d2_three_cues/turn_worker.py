# -*- coding: utf-8 -*-
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
"""W12 demo 2 的子程序：只聽聲音的兩個讀者與壓平音高，住在另一個環境（../.venv-turn），demo.py 用子程序叫它，結果寫成 json。

  versions   印這個環境裡的版本
  fetch      下載 Smart Turn 的 ONNX、MaAI 的 VAP 權重、Mimi（VAP 的 encoder），commit 寫進 model.lock
  run        一批 wav → 每一個檔：Smart Turn 在給定的時刻各問一次、VAP 逐格的輸出
  flatten    一批 wav → 每一個檔兩個版本：音高換成一條水平線、音高照原樣（都經過同一條重合成的路）

為什麼另一個環境：Smart Turn 要 onnxruntime，共用環境裡沒有；MaAI（maai）釘了 transformers 的版本，
而且它的相依帶進 PyQt、pygame、pyaudio（即時輸入與畫圖用的）。這裡只用它離線的那一條路（MaaiBatch），
所以 setup.sh 用 --no-deps 裝它、只補離線那條路需要的套件；pyaudio 與 pygame 在這裡用空的模組頂替。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
HERE = Path(__file__).resolve().parent
MODEL_LOCK = HERE / "model.lock"
FS = 16000


def versions() -> dict:
    from importlib import metadata
    v = {"python": sys.version.split()[0]}
    for pkg in ("maai", "onnxruntime", "torch", "transformers", "praat-parselmouth", "numpy", "huggingface_hub"):
        try:
            v[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            v[pkg] = None
    return v


def read_lock() -> dict:
    if not MODEL_LOCK.exists():
        return {}
    return dict(line.split() for line in MODEL_LOCK.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#"))


def write_lock(lock: dict) -> None:
    MODEL_LOCK.write_text("".join(f"{k} {v}\n" for k, v in sorted(lock.items())), encoding="utf-8")


def vap_file(lang: str) -> str:
    """MaAI 的 vap 模式預設載的那一個檔：Mimi encoder、12.5 Hz、context 20 秒、noise-robust（mc）的那一版。"""
    return f"vap_mc_mimi_state_dict_{lang}_12.5hz_20000msec.pt"


def paths(job: dict, offline: bool = True) -> dict:
    """job 裡點名的模型 → 本機快取裡的路徑（照 model.lock 的 commit）。"""
    from huggingface_hub import hf_hub_download, snapshot_download
    lock = read_lock()
    out = {"vap": {}}
    st = job["smart_turn"]
    out["smart"] = hf_hub_download(st["repo"], st["file"], revision=lock.get(st["repo"]), local_files_only=offline)
    vp = job["vap"]
    out["mimi"] = snapshot_download(vp["mimi_repo"], revision=lock.get(vp["mimi_repo"]), local_files_only=offline,
                                    allow_patterns=["*.json", "*.safetensors"])
    for lang in sorted(set(vp["langs"])):
        repo = vp["repo"].format(lang=lang)
        out["vap"][lang] = hf_hub_download(repo, vap_file(lang), revision=lock.get(repo), local_files_only=offline)
    return out


def fetch(a) -> dict:
    from huggingface_hub import HfApi
    job = json.loads(Path(a.job).read_text(encoding="utf-8"))
    lock = read_lock()
    repos = [job["smart_turn"]["repo"], job["vap"]["mimi_repo"]] + [job["vap"]["repo"].format(lang=g) for g in sorted(set(job["vap"]["langs"]))]
    for repo in repos:
        if repo not in lock:
            lock[repo] = HfApi().model_info(repo).sha
    write_lock(lock)
    p = paths(job, offline=False)
    return {"lock": {r: lock[r] for r in repos}, "paths": p, "versions": versions()}


class SmartTurn:
    """Smart Turn v3：Whisper Tiny 的 encoder 加一個線性分類器，ONNX。前處理照 pipecat-ai/smart-turn 的 inference.py：
    只看最後 8 秒，不夠就在前面補零；Whisper 的 log-mel（chunk_length = 8）。輸出已經是 sigmoid 之後的機率。"""

    def __init__(self, path: str, seconds: int = 8):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        self.fe = WhisperFeatureExtractor(chunk_length=seconds)
        self.n = seconds * FS

    def __call__(self, x) -> float:
        import numpy as np
        x = np.asarray(x, dtype=np.float32)[-self.n:]
        x = np.pad(x, (self.n - len(x), 0))
        f = self.fe(x, sampling_rate=FS, return_tensors="np", padding="max_length", max_length=self.n, truncation=True, do_normalize=True)
        return float(self.sess.run(None, {"input_features": f.input_features.astype(np.float32)})[0].reshape(-1)[0])


def load_maai():
    for m in ("pyaudio", "pygame"):          # 即時輸入用的，離線那條路用不到；沒裝就用空的模組頂替
        try:
            __import__(m)
        except Exception:
            sys.modules[m] = types.ModuleType(m)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        from maai import MaaiBatch
    return MaaiBatch


def read_wav(path: str):
    import numpy as np
    from scipy.io import wavfile
    fs, x = wavfile.read(path)
    if fs != FS:
        raise ValueError(f"{path}：{fs} Hz，要 {FS}")
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
    return x if x.ndim == 1 else x.mean(axis=1)


def run(a) -> dict:
    import contextlib
    import io
    import numpy as np
    job = json.loads(Path(a.job).read_text(encoding="utf-8"))
    p = paths(job)
    res: dict = {"items": {}, "versions": versions(), "lock": read_lock(), "load_s": {}}
    do = set(job.get("do", ["smart", "vap"]))
    waves = {it["key"]: read_wav(it["wav"]) for it in job["items"]}
    if "smart" in do:
        t0 = time.perf_counter()
        st = SmartTurn(p["smart"], int(job["smart_turn"]["seconds"]))
        res["load_s"]["smart"] = time.perf_counter() - t0
        for it in job["items"]:
            x = waves[it["key"]]
            ts = [float(t) for t in it["smart_times"]]
            t0 = time.perf_counter()
            ps = [st(x[:max(1, int(round(t * FS)))]) for t in ts]
            res["items"].setdefault(it["key"], {})["smart"] = {"t": ts, "p": [round(v, 4) for v in ps],
                                                                "ms_per_call": 1000 * (time.perf_counter() - t0) / max(1, len(ts))}
    if "vap" in do:
        MaaiBatch = load_maai()
        for lang in sorted({it["vap_lang"] for it in job["items"]}):
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                vap = MaaiBatch("vap", lang, device="cpu", local_model=p["vap"][lang], mimi_model_name=p["mimi"])
            res["load_s"][f"vap_{lang}"] = time.perf_counter() - t0
            res["vap_frame_rate"] = vap.frame_rate
            for it in job["items"]:
                if it["vap_lang"] != lang:
                    continue
                x = waves[it["key"]]
                t0 = time.perf_counter()
                # 第一條聲道是使用者，第二條（系統）給全零
                o = vap.process(x, np.zeros_like(x))
                dt = time.perf_counter() - t0
                r4 = lambda v: [round(float(u), 4) for u in v]
                res["items"].setdefault(it["key"], {})["vap"] = {
                    "model": lang, "t": r4(o["time_sec"]), "now": r4(o["p_now"][:, 1]), "future": r4(o["p_future"][:, 1]),
                    "vad_user": r4(o["vad"][:, 0]), "compute_s": dt}
    return res


def flatten(a) -> dict:
    """Praat（parselmouth）的 Manipulation：抽出音高 → 換掉 PitchTier → overlap-add 重合成。
    flat：整條換成一個點（這一句有聲段 F0 的中位數）；resynth：PitchTier 不動，只走同一條重合成的路（對照組）。"""
    import numpy as np
    import parselmouth
    from parselmouth.praat import call
    from scipy.io import wavfile
    job = json.loads(Path(a.job).read_text(encoding="utf-8"))
    fl = job["flatten"]
    res = {"items": {}, "versions": versions()}
    for it in job["items"]:
        x = read_wav(it["wav"])
        snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=FS)
        man = call(snd, "To Manipulation", float(fl["time_step"]), float(fl["f0_min"]), float(fl["f0_max"]))
        tier = call(man, "Extract pitch tier")
        n = int(call(tier, "Get number of points"))
        f0 = np.array([call(tier, "Get value at index", k + 1) for k in range(n)])
        e: dict = {"points": n}
        if n:
            med = float(np.median(f0))
            e.update(f0_median=med, f0_min=float(f0.min()), f0_max=float(f0.max()),
                     f0_sd_semitones=float(np.std(12 * np.log2(f0 / med))))
            out_r = call(man, "Get resynthesis (overlap-add)")
            call(tier, "Remove points between", 0.0, snd.xmax)
            call(tier, "Add point", snd.xmax / 2, med)
            call([tier, man], "Replace pitch tier")
            out_f = call(man, "Get resynthesis (overlap-add)")
            # 檢查：壓平之後再抽一次音高
            p2 = out_f.to_pitch(time_step=float(fl["time_step"]), pitch_floor=float(fl["f0_min"]), pitch_ceiling=float(fl["f0_max"])).selected_array["frequency"]
            p2 = p2[p2 > 0]
            e["flat_f0_sd_semitones"] = float(np.std(12 * np.log2(p2 / np.median(p2)))) if p2.size else None
            for name, s in (("resynth", out_r), ("flat", out_f)):
                y = np.clip(s.values[0], -1, 1)
                y = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]
                Path(it[name]).parent.mkdir(parents=True, exist_ok=True)
                wavfile.write(it[name], FS, np.int16(y * 32767))
        res["items"][it["key"]] = e
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["versions", "fetch", "run", "flatten"])
    ap.add_argument("--job")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = versions() if a.cmd == "versions" else {"fetch": fetch, "run": run, "flatten": flatten}[a.cmd](a)
    txt = json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n"
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    else:
        sys.stdout.write(txt)


if __name__ == "__main__":
    main()
