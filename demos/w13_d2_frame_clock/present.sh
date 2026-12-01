#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W13 demo 2 課堂與課前的入口。一律離線（HF_HUB_OFFLINE=1），避免教室網路出狀況時卡在連線。
#
#   ./present.sh               上課用：兩份權重（4 bit、8 bit）先載好等著，開視窗。鍵在視窗裡按：
#                              1 對話（4 bit；戴耳機）   2 對話（8 bit）   再按一次停
#                              s 一格裡面   m 算術   3 整段彩排（跑到它停）   4 過了四分鐘   a b c 聽彩排的三小段
#                              t 表   h 選單   q 離開
#   ./present.sh rehearse      課前彩排：每一份權重餵同一段錄音，照現場的步調跑到程式自己停為止（這一版停在 5:27.7；兩份共約 11 分鐘）
#                              → runs/rehearsal/（進版控 = 現場的退路；三小段聲音除外），寫 w13-metrics.json → demo2。
#                              --minutes N（預設 6）、--only q4、--fast、--preview（寫到 runs/preview/、不寫 metrics）
#   ./present.sh replay        現場出狀況時：只讀 runs/rehearsal/，同樣的鍵，不載任何模型
#   ./present.sh check         課前體檢：moshi-mlx 的環境、注意力看得到哪幾步（小尺寸實測）、每一份權重一格幾毫秒、音訊裝置 → runs/check.json
#   ./present.sh fetch         課前一週：下載 8 bit 的權重（8.2 GB；4 bit 的 W1 抓過）。--also bf16 多抓不量化的（15 GB）（要網路）
#   ./present.sh fake          沒有模型也能演練按鍵（畫面標明 FAKE，數字沒有意義）
#   ./present.sh selftest      不需要權重：算術、紀錄的讀寫、fake 整條流程
#   ./present.sh export        只重寫 w13-metrics.json → demo2
#
# 環境：畫面與統計用共用的 ../.venv；Moshi 跑在 moshi-mlx 自己的環境（uv tool 的獨立環境，W1 Demo 2 的 setup.sh 裝的；
# 它釘 mlx<0.27，與共用環境的 mlx 不相容），由 moshi_worker.py 當子程序。這個 demo 不裝新套件、沒有 setup.sh。
# 課堂上的講法與按鍵順序寫在投影片 p55 講稿的【操作】。
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
PY="../.venv/bin/python"
[[ -x "${PY}" ]] || { echo "還沒有 ../.venv：先跑 ../setup.sh" >&2; exit 1; }
if [[ -z "${MOSHI_PY:-}" ]] && command -v uv >/dev/null 2>&1; then
  cand="$(uv tool dir 2>/dev/null)/moshi-mlx/bin/python"
  [[ -x "${cand}" ]] && export MOSHI_PY="${cand}"
fi

cmd="${1:-show}"; shift || true
case "${cmd}" in
  selftest|fake|replay|export)
    exec "${PY}" demo.py "${cmd}" "$@" ;;
  show|rehearse|check)
    [[ -n "${MOSHI_PY:-}" ]] || { echo "找不到 moshi-mlx 的環境：uv tool install moshi-mlx==0.3.0（W1 Demo 2 的 setup.sh 會裝）" >&2; exit 1; }
    exec "${PY}" demo.py "${cmd}" "$@" ;;
  fetch)
    # 只有這一步要網路
    HF_HUB_OFFLINE=0 exec "${PY}" demo.py fetch "$@" ;;
  *) echo "不認得的子命令：${cmd}" >&2; sed -n '2,20p' "$0" >&2; exit 2 ;;
esac
