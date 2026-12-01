#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W12 demo 2 課堂與課前的入口。
#
#   ./present.sh               上課用：讀回 runs/rehearsal/ 的數字，配 Demo 1 的錄音，視窗裡單鍵操作：
#                              1 一句話、三條軌跡   2 加上辨識器即時吐的字   3 Demo 1 的平面   4 壓平音高（再按：依語言）   5 台語（再按：依語言）
#                              ] [ 下一句／上一句、w W1 那一句、p 再播、f 播壓平的、g 現場重算這一句、t 表、h 選單、q 離開
#                              （離開時存 runs/live/<時間>/，不進版控；--no-plot 鍵在終端機按）
#   ./present.sh fetch         下載模型（只有這一步要網路）：Smart Turn、VAP 與 Mimi、文字 LLM、Whisper small → model.lock
#   ./present.sh align         每一段語音對上它的字，接著做還沒做的（align <id>、align all、align --auto）→ data/ipu_text.json
#   ./present.sh check         課前體檢：兩個環境的版本、四個模型載不載得起來與速度、錄音／手標／對字齊不齊 → runs/check.json
#   ./present.sh rehearse      課前彩排：不互動，全部算一遍（含壓平音高），存 runs/rehearsal/（進版控 = 現場的退路），並匯出 w12-metrics.json（demo2）
#                              （--only w1,z03 只算幾句，存 runs/preview/；--no-flat 不做壓平音高）
#   ./present.sh replay        現場出狀況時：同上課用，但不載任何模型
#   ./present.sh fake          沒有錄音、沒有模型也能演練按鍵：合成的句子與替身讀者（數字沒有意義）
#   ./present.sh selftest      不需要模型、麥克風、錄音：字的時間、對齊、決策規則、整條流程
#   ./present.sh export        runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w12/w12-metrics.json（demo2）
#
# 環境：demo.py 用共用的 ../.venv（Silero VAD、文字 LLM、Whisper、畫圖）；只聽聲音的兩個讀者與壓平音高住在 ../.venv-turn
#       （./setup.sh 建），demo.py 用子程序叫它（turn_worker.py）。replay／fake／selftest／export 不需要 ../.venv-turn。
# 錄音與手標是 Demo 1 的：先在 ../w12_d1_threshold_curve 做完 record 與 label。
# 課堂上的講法與按鍵順序寫在投影片 p47 講稿的【操作】。
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
PY="../.venv/bin/python"   # 所有 demo 共用 speech_ai/demos/.venv
[[ -x "$PY" ]] || { echo "還沒有共用環境，先跑 ../setup.sh、../w03_d3_blank_heatmap/setup.sh（torch、transformers）、../w10_d1_echo_nlms/setup.sh（silero-vad）" >&2; exit 1; }
need() { [[ -x "../.venv-turn/bin/python" ]] || { echo "還沒有 ../.venv-turn：先跑 ./setup.sh" >&2; exit 1; }; }

cmd="${1:-show}"; shift || true
case "$cmd" in
  replay|fake|selftest|export|align) exec "$PY" demo.py "$cmd" "$@" ;;
  show|rehearse|check) need; exec "$PY" demo.py "$cmd" "$@" ;;
  fetch) need; HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 exec "$PY" demo.py fetch "$@" ;;
  *) echo "不認得的子命令：${cmd}" >&2; sed -n '2,23p' "$0" >&2; exit 2 ;;
esac
