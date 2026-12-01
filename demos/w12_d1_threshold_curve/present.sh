#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W12 demo 1 課堂與課前的入口。
#
#   ./present.sh               上課用：讀 audio/ 與 data/labels.json，Silero VAD 跑過每一句，算好全部，視窗裡單鍵操作：
#                              1 一句話（再按：三個門檻各在哪裡開口）、] [ 下一句／上一句、w W1 那一句、p 再播、
#                              2 掃門檻的曲線（再按：疊停頓長度的統計）、3 疊手標的邊界、x 換橫軸、4 依停頓數分組、l 依語言、t 表、h 選單、q 離開
#                              （離開時存 runs/live/<時間>/，不進版控；--no-plot 鍵在終端機按）
#   ./present.sh list          錄音清單（sentences.toml）：每一句的字、停在哪裡、錄了沒、標了沒
#   ./present.sh record        錄音，接著錄還沒錄的（record <id> 重錄一句、record all 全部重錄）→ audio/<id>.wav
#   ./present.sh label         手標語音邊界，接著標還沒標的（label <id>、label all）→ data/labels.json
#   ./present.sh check         課前體檢：版本、Silero VAD、錄音與標記齊不齊、句尾之後的安靜夠不夠、音訊裝置 → runs/check.json
#   ./present.sh rehearse      課前彩排：不互動，算一遍，存 runs/rehearsal/（進版控 = 現場的退路），並匯出 w12-metrics.json（demo1）
#   ./present.sh replay        現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵，不算、不碰 torch
#   ./present.sh fake          沒有錄音也能演練按鍵：合成的句子與替身偵測器（數字沒有意義）
#   ./present.sh selftest      不需要模型、麥克風、錄音：規則、切分、恆等式、整條流程
#   ./present.sh export        runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w12/w12-metrics.json（demo1）
#
# 沒有新套件：Silero VAD 是 W10 demo 1 的 ./setup.sh 裝進共用 .venv 的那一個（權重在 pip 套件裡，不必下載、不必上網）。
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"   # 所有 demo 共用 speech_ai/demos/.venv
[[ -x "$PY" ]] || { echo "還沒有共用環境，先跑 ../setup.sh、../w03_d3_blank_heatmap/setup.sh（torch）、../w10_d1_echo_nlms/setup.sh（silero-vad）" >&2; exit 1; }

cmd="${1:-show}"; shift || true
case "$cmd" in
  show|rehearse|replay|list|record|label|check|fake|selftest|export) exec "$PY" demo.py "$cmd" "$@" ;;
  *) echo "不認得的子命令：${cmd}" >&2; sed -n '2,18p' "$0" >&2; exit 2 ;;
esac
