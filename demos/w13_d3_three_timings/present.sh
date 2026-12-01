#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W13 demo 3 課堂與課前的入口。三種時序、一把尺：腳本合成的對話、一個全雙工模型的錄音、文獻裡人的數字。
#
#   ./present.sh               上課用：把兩版腳本對話拼起來量一遍（幾秒），視窗裡單鍵操作：
#                              1 腳本的（固定 200 ms）：播、畫兩條聲道、2 三個分布、3 短回應與重疊、
#                              r 腳本的（隨機抽的那一版）、m 模型的一筆、n 每分鐘幾次（對 dGSLM 的表）、k 模型依錄音的類別、
#                              b base ↔ 後訓練、f 換家族、t 表、g 現場重量、p 再播、h 選單、q 離開
#                              播放不擋鍵盤，按任何一個鍵就停
#                              （離開時存 runs/live/<時間>/，不進版控；--no-plot 鍵在終端機按）
#   ./present.sh fetch         確認 Kokoro 的權重與兩個 voice 在快取裡，沒有就下載（要網路）
#   ./present.sh tts           合成十八句（兩個聲音輪流；一兩分鐘）→ audio/utt/（進版控）
#   ./present.sh check         課前體檢：版本、十八句齊不齊、W12 demo 3 的語音段在不在、拼起來量到的空隙對腳本給的、音訊裝置 → runs/check.json
#   ./present.sh rehearse      課前彩排：不互動，量一遍，存 runs/rehearsal/（進版控 = 現場的退路），並匯出 w13-metrics.json（demo3）
#                              （--preview 寫到 runs/preview/、不匯出）
#   ./present.sh replay        現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵，不重量（audio/utt/ 還在就照樣播）
#   ./present.sh measure <雙軌.wav>    用同一把尺量任何一個雙軌的 WAV（channel 0、channel 1 各一個人）
#   ./present.sh fake          沒有合成的聲音也能演練按鍵：替身（數字沒有意義）
#   ./present.sh selftest      不需要聲音：尺的定義、拼接、文獻的數字、整條流程
#   ./present.sh export        runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w13/w13-metrics.json（demo3）
#
# 沒有新套件、沒有 setup.sh：numpy 與 matplotlib；合成那一步用 W8 demo 2 的 worker（共用 .venv 的 mlx-audio）。
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"   # 所有 demo 共用 speech_ai/demos/.venv
[[ -x "$PY" ]] || { echo "還沒有共用環境，先跑 ../setup.sh" >&2; exit 1; }

cmd="${1:-show}"; shift || true
[[ "$cmd" == "fetch" ]] || export HF_HUB_OFFLINE=1
case "$cmd" in
  show|rehearse|replay|fetch|tts|check|measure|fake|selftest|export) exec "$PY" demo.py "$cmd" "$@" ;;
  *) echo "不認得的子命令：${cmd}" >&2; sed -n '2,21p' "$0" >&2; exit 2 ;;
esac
