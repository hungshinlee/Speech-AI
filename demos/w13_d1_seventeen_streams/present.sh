#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W13 demo 1 課堂與課前的入口。一律離線（HF_HUB_OFFLINE=1），避免教室網路出狀況時卡在連線。
#
#   ./present.sh               上課用：載 Mimi、Whisper small、Moshi 的文字 tokenizer，把三段錄音算一遍（幾秒），開視窗。鍵在視窗裡按：
#                              1 格子一組一組上色   2 三個數   3 系統不出聲的格放大   4 這一段的帳
#                              p 播（左使用者、右模型）   w 詞、時間與 token   d acoustic delay 0 ↔ 1   z 全零過 Mimi
#                              c 換一段錄音   t 表   h 選單   q 離開
#   ./present.sh rehearse      課前彩排：同樣算一遍 → runs/rehearsal/（進版控 = 現場的退路），寫 w13-metrics.json → demo1
#                              --preview 寫到 runs/preview/、不寫 metrics
#   ./present.sh replay        現場出狀況時：只讀 runs/rehearsal/，同樣的鍵，不載任何模型
#   ./present.sh check         課前體檢：三樣東西載不載得起來、Mimi 在 cpu／mps 上的 token 一不一樣、詞的時間、輸出裝置 → runs/check.json
#   ./present.sh fetch         課前一週：下載 Moshi 的文字 tokenizer（一個檔，不到 1 MB），確認 Mimi 與 Whisper small 在快取裡（要網路）
#   ./present.sh fake          沒有模型也能演練按鍵（畫面標明 FAKE，數字沒有意義）
#   ./present.sh selftest      不需要模型：排法、delay、活動偵測、帳的算術、fake 整條流程
#   ./present.sh export        只重寫 w13-metrics.json → demo1
#
# 環境：共用的 ../.venv（torch、transformers、sentencepiece 都在裡面）。這個 demo 不裝新套件、沒有 setup.sh。
# 課堂上的講法與按鍵順序寫在投影片 p31 講稿的【操作】。
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
PY="../.venv/bin/python"
[[ -x "${PY}" ]] || { echo "還沒有 ../.venv：先跑 ../setup.sh" >&2; exit 1; }

cmd="${1:-show}"; shift || true
case "${cmd}" in
  show|replay|fake|selftest|export|rehearse)
    exec "${PY}" demo.py "${cmd}" "$@" ;;
  check)
    # 體檢要嚴格：關掉 MPS 的 CPU fallback（殼層裡設了 1 也蓋掉），不支援的運算直接報錯
    PYTORCH_ENABLE_MPS_FALLBACK=0 exec "${PY}" demo.py check "$@" ;;
  fetch)
    # 只有這一步要網路
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 exec "${PY}" demo.py fetch "$@" ;;
  *) echo "不認得的子命令：${cmd}" >&2; sed -n '2,19p' "$0" >&2; exit 2 ;;
esac
