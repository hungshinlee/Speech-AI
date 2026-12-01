#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W12 demo 3 課堂與課前的入口。不跑模型：量 slides/_media/ 裡已經錄好的雙軌錄音。
#
#   ./present.sh               上課用：把找得到的錄音全部量一遍（幾秒），視窗裡單鍵操作：
#                              1 句中停頓、2 使用者講完、3 打斷、4 使用者講一長段（各按兩次：base → 後訓練）、
#                              n 表、d 分布、f 換家族、] [ 下一筆／上一筆、p 再播、g 現場重量這一筆、h 選單、q 離開
#                              （離開時存 runs/live/<時間>/，不進版控；--no-plot 鍵在終端機按）
#   ./present.sh fetch         把 manifest.toml 上缺的錄音抓到 slides/_media/（約 4 GB；--family personaplex｜moshi 只抓一半；--verify 連 md5 一起對）
#   ./present.sh check         課前體檢：版本、錄音齊不齊、能量偵測器對 Silero VAD（--all 每個檔都對）、量一遍幾秒、音訊裝置 → runs/check.json
#   ./present.sh rehearse      課前彩排：不互動，量一遍，存 runs/rehearsal/（進版控 = 現場的退路），並匯出 w12-metrics.json（demo3）
#   ./present.sh replay        現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵，不重量（錄音還在就照樣播）
#   ./present.sh measure <檔> --kind pause|interruption|listening    量任何一個雙軌的 WAV（channel 0 = 使用者、channel 1 = 系統）
#   ./present.sh fake          沒有錄音也能演練按鍵：合成的兩條聲道（數字沒有意義）
#   ./present.sh selftest      不需要錄音：偵測器、四種時刻的定義、統計、整條流程
#   ./present.sh export        runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w12/w12-metrics.json（demo3）
#
# 沒有新套件、沒有模型：numpy 與 matplotlib。Silero VAD 只在 check 用（W10 demo 1 的 ./setup.sh 裝進共用 .venv 的那一個）。
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"   # 所有 demo 共用 speech_ai/demos/.venv
[[ -x "$PY" ]] || { echo "還沒有共用環境，先跑 ../setup.sh" >&2; exit 1; }

cmd="${1:-show}"; shift || true
case "$cmd" in
  show|rehearse|replay|fetch|check|measure|fake|selftest|export) exec "$PY" demo.py "$cmd" "$@" ;;
  *) echo "不認得的子命令：${cmd}" >&2; sed -n '2,17p' "$0" >&2; exit 2 ;;
esac
