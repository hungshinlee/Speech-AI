#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W12 demo 2 多需要的一個環境：speech_ai/demos/.venv-turn（Smart Turn 的 onnxruntime、MaAI 的 VAP、Praat 的重合成）。
#
#   ./setup.sh            建（或更新）../.venv-turn，鎖版本到 ../versions-turn.lock 與 ../requirements-turn.lock.txt，跑 selftest
#
# 為什麼另開一個環境、不裝進共用的 ../.venv：
#   maai 釘了 transformers 的版本（0.2.28 釘 5.5.3；共用環境是另一版，前十一週的 demo 都釘在上面），
#   它宣告的相依另外帶進 PyQt5、pygame、pyaudio（即時輸入與畫圖用的；pyaudio 在 macOS 上要另外裝 PortAudio 才編得起來）。
#   這個 demo 只用它離線的那一條路（MaaiBatch），所以用 --no-deps 裝 maai，只補那條路要的套件；
#   pyaudio 與 pygame 在 turn_worker.py 裡用空的模組頂替。文字 LLM、Whisper、Silero VAD 仍由共用環境跑。
#
# 版本政策：Python、numpy、scipy、torch 從 ../versions.lock 讀（與其他環境同一版）；
# maai、transformers、onnxruntime、praat-parselmouth 第一次裝下面寫的版本（寫這個 demo 時在 Linux 容器裡跑過的那一組），
# 其餘取解出來的版本；全部鎖進 ../versions-turn.lock，之後都用鎖定的。要升級就刪掉那一行再跑（升 maai 時 transformers 要跟它的釘走）。
set -euo pipefail
cd "$(dirname "$0")"
DEMOS=".."
ENV="${DEMOS}/.venv-turn"
PY="${ENV}/bin/python"
BASE="${DEMOS}/versions.lock"
LOCK="${DEMOS}/versions-turn.lock"
HEADER="# 由 demos/w12_d2_three_cues/setup.sh 產生（../.venv-turn）。與 versions.lock 相同的釘從那裡讀；要換版本就刪掉對應那一行再重跑。"
command -v uv >/dev/null || { echo "需要 uv：brew install uv" >&2; exit 1; }
[[ -f "${BASE}" ]] || { echo "找不到 ${BASE}：先跑 ${DEMOS}/setup.sh" >&2; exit 1; }

base() { grep -E "^$1=" "${BASE}" | cut -d= -f2; }
lock() { grep -E "^$1=" "${LOCK}" 2>/dev/null | cut -d= -f2 || true; }
ver() { "${PY}" -c "from importlib.metadata import version; print(version('$1'))" 2>/dev/null || true; }
pin() { local v; v="$(lock "$2")"; v="${v:-${3:-}}"; if [[ -n "${v}" ]]; then echo "$1==${v}"; else echo "$1"; fi; }

[[ -x "${PY}" ]] || uv venv --python "$(base PYTHON_VERSION)" "${ENV}"
uv pip install --python "${PY}" \
  "numpy==$(base NUMPY_VERSION)" "scipy==$(base SCIPY_VERSION)" "torch==$(base TORCH_VERSION)" \
  "$(pin transformers TURN_TRANSFORMERS_VERSION 5.5.3)" "$(pin onnxruntime ONNXRUNTIME_VERSION 1.32.0)" \
  "$(pin praat-parselmouth PRAAT_PARSELMOUTH_VERSION 0.4.7)" "$(pin einops EINOPS_VERSION)" \
  "$(pin huggingface_hub HUGGINGFACE_HUB_VERSION)" "$(pin soundfile SOUNDFILE_VERSION "$(base SOUNDFILE_VERSION)")"
uv pip install --python "${PY}" --no-deps "$(pin maai MAAI_VERSION 0.2.28)"

{
  echo "${HEADER}"
  {
    echo "PYTHON_VERSION=$(base PYTHON_VERSION)"
    echo "NUMPY_VERSION=$(ver numpy)"
    echo "SCIPY_VERSION=$(ver scipy)"
    echo "TORCH_VERSION=$(ver torch)"
    echo "TURN_TRANSFORMERS_VERSION=$(ver transformers)"
    echo "ONNXRUNTIME_VERSION=$(ver onnxruntime)"
    echo "PRAAT_PARSELMOUTH_VERSION=$(ver praat-parselmouth)"
    echo "EINOPS_VERSION=$(ver einops)"
    echo "HUGGINGFACE_HUB_VERSION=$(ver huggingface_hub)"
    echo "SOUNDFILE_VERSION=$(ver soundfile)"
    echo "MAAI_VERSION=$(ver maai)"
  } | LC_ALL=C sort
} > "${LOCK}.tmp" && mv "${LOCK}.tmp" "${LOCK}"
uv pip freeze --python "${PY}" > "${DEMOS}/requirements-turn.lock.txt"
echo
echo "→ maai $(ver maai)（--no-deps）、transformers $(ver transformers)、onnxruntime $(ver onnxruntime)、praat-parselmouth $(ver praat-parselmouth)；${LOCK}、${DEMOS}/requirements-turn.lock.txt"
"${PY}" turn_worker.py versions
"${DEMOS}/.venv/bin/python" demo.py selftest
echo
echo "下一步：./present.sh fetch（要網路；約 1.4 GB，Whisper small 若已有就不重抓）→ ./present.sh align → ./present.sh check → ./present.sh rehearse"
