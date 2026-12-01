#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W14 demo 2 課堂與課前的入口。同一段對話、四條時間軸、四個裁判：只讀逐字稿的裁判看不看得到時間。
#
#   ./present.sh               上課用：讀彩排的結果（runs/rehearsal/），四個版本的聲音從句子重新拼。視窗裡單鍵操作：
#                              1 2 3 4 播一個版本、0 四條時間軸、w 四份逐字稿、p 裁判讀到的東西、
#                              a 文字 LLM 只讀逐字稿、b 加起訖時間、c 會聽的模型、d 規則、
#                              m 混成一條再辨識、g 現場再問一次文字 LLM、v 教室的舉手、t 表、h 選單、q 離開
#                              播放不擋鍵盤，按任何一個鍵就停
#                              （--live：不讀彩排，現場全部重跑；--no-plot：鍵在終端機按）
#   ./present.sh fetch         文字 LLM 的權重（W1 demo 2 抓過就只是確認）→ model.lock；確認 Whisper 與會聽的模型在快取裡（要網路）
#   ./present.sh check         課前體檢：句子、四條時間軸、辨識器、文字 LLM、會聽的模型（吃不吃得下重疊的兩個聲音）、音訊裝置 → runs/check.json
#   ./present.sh rehearse      課前彩排：不互動，全部跑一遍 → runs/rehearsal/（進版控 = 現場的退路），並匯出 w14-metrics.json（demo2）
#                              （--preview 寫到 runs/preview/、不匯出；--llm <repo> 換一個文字 LLM、不匯出；--no-audio-lm 不跑 c）
#   ./present.sh replay        現場出狀況時：同上課用的那一個，但保證不載任何模型
#   ./present.sh fake          沒有模型也能演練按鍵：替身（數字沒有意義）
#   ./present.sh selftest      不需要模型：拼接、規則、逐字稿與 prompt、讀分數、整條流程
#   ./present.sh export        runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w14/w14-metrics.json（demo2）
#
# 環境：共用的 ../.venv（辨識器、文字 LLM、畫面）；會聽的模型住在 ../.venv-sts（W11 demo 2 的 ./setup.sh 建的），
#       由 audio_judge_worker.py 當子程序跑——沒有那個環境時 c 那一列寫「沒有跑」，其餘照常。沒有新套件、沒有 setup.sh。
# 句子是 W13 demo 3 合成好的（../w13_d3_three_timings/audio/utt/，進了版控）；這裡不合成任何聲音。
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"   # 所有 demo 共用 speech_ai/demos/.venv
[[ -x "$PY" ]] || { echo "還沒有共用環境，先跑 ../setup.sh" >&2; exit 1; }
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

cmd="${1:-show}"
if [[ "$cmd" == --* ]]; then cmd="show"; else shift || true; fi
if [[ "$cmd" != "fetch" ]]; then export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1; fi
case "$cmd" in
  show|rehearse|replay|fetch|check|fake|selftest|export) exec "$PY" demo.py "$cmd" "$@" ;;
  *) echo "不認得的子命令：${cmd}" >&2; sed -n '2,20p' "$0" >&2; exit 2 ;;
esac
