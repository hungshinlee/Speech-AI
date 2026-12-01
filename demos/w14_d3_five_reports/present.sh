#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W14 demo 3 課堂與課前的入口。同一個系統（W1 demo 2 的 cascade）、同一批輪次，延遲的五種報法。
#
#   ./present.sh               上課用：讀彩排的結果（runs/rehearsal/），單鍵操作，都在終端機：
#                              1 2 3 4 5 五種報法、d 拆解與最大的一格、q 4 bit 對 8 bit（再按一次：回答並排）、
#                              t 加工具呼叫、l 現場補跑幾輪（第一次按才載模型；那一輪就是冷的）、p 圖、s 投影片的表、h 選單、x 離開
#                              （--no-audio：按 l 時不播錄）
#   ./present.sh fetch         8 bit 的權重（要網路；二十幾 GB）→ model.lock；確認 4 bit 的與 Kokoro 在快取裡
#   ./present.sh check         課前體檢：輸入、播錄來回延遲（播三次噪音）、cascade 冷熱各一輪、8 bit 載不載得起來 → runs/check.json
#   ./present.sh rehearse      課前彩排：三批都跑（十幾分鐘，喇叭會一直播問題與回答）→ runs/rehearsal/（進版控 = 現場的退路），並匯出 w14-metrics.json（demo3）
#                              （--preview 寫到 runs/preview/、不匯出；--rounds N 每批最多 N 輪；--only main,tool,q8；--no-audio 不播錄）
#   ./present.sh replay        現場出狀況時：同上課用的那一個，但保證不載任何模型
#   ./present.sh fake          沒有模型、沒有音訊裝置也能演練按鍵：替身（數字沒有意義）
#   ./present.sh selftest      不需要模型：算術、在錄音裡找一段聲音、替身的整條流程
#   ./present.sh export        runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w14/w14-metrics.json（demo3）
#
# 環境：共用的 ../.venv（W1 demo 2 的 setup.sh 裝過 pywhispercpp、mlx-lm、mlx-audio）。沒有新套件、沒有 setup.sh。
# 問題的聲音是 W13 demo 3 合成好的（../w13_d3_three_timings/audio/utt/，進了版控）；W1 那一句在這台機器上有的話也用。
# 彩排與現場補跑時：喇叭開著、不要戴耳機（麥克風要聽得到喇叭），教室安靜一點。
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"   # 所有 demo 共用 speech_ai/demos/.venv
[[ -x "$PY" ]] || { echo "還沒有共用環境，先跑 ../setup.sh" >&2; exit 1; }
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

cmd="${1:-show}"
if [[ "$cmd" == --* ]]; then cmd="show"; else shift || true; fi
if [[ "$cmd" != "fetch" ]]; then export HF_HUB_OFFLINE=1; export TRANSFORMERS_OFFLINE=1; else unset HF_HUB_DISABLE_PROGRESS_BARS; fi
case "$cmd" in
  show|rehearse|replay|fetch|check|fake|selftest|export) exec "$PY" demo.py "$cmd" "$@" ;;
  *) echo "不認得的子命令：${cmd}" >&2; sed -n '2,19p' "$0" >&2; exit 2 ;;
esac
