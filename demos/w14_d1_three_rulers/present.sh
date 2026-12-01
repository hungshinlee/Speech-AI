#!/usr/bin/env bash
# 此檔由 bin/publish_demos.py 從 private repo 的 <course>/demos/ 複製而來，請勿在公開 repo 直接編輯。
# W14 demo 1 課堂與課前的入口。不跑模型：在 W12 demo 3 的那一批雙軌錄音上放三把尺。
#
#   ./present.sh               上課用：把錄音讀一遍（十幾秒），視窗裡單鍵操作：
#                              a b c 播第 1／2／3 段（工作坊）、1 三段與三把尺、2 名次（再按：全部錄音）、v 再按 1／2／3 教室選的、
#                              3 動門檻（再按：一秒那條線）、4 兩個造出來的系統、5 四個系統（再按：表）、r 換參考分布、t 投影片的表、h 選單、q 離開
#                              （離開時存 runs/live/<時間>/，不進版控；--no-plot 鍵在終端機按）
#   ./present.sh fetch         把缺的錄音抓到 slides/_media/（W12 demo 3 的同一份清單，約 4 GB；那邊抓過就不必再抓）
#   ./present.sh check         課前體檢：版本、錄音齊不齊、切法與 W12 demo 3 相同、挑的三段在不在 → runs/check.json
#   ./present.sh rehearse      課前彩排：不互動，量一遍，存 runs/rehearsal/（進版控 = 現場的退路），並匯出 w14-metrics.json（demo1）
#   ./present.sh replay        現場出狀況時：從 runs/rehearsal/ 讀回，同樣的鍵，不重量（錄音還在就照樣播）
#   ./present.sh candidates    換工作坊的三段時用：列出每一型有哪些錄音
#   ./present.sh fake          沒有錄音也能演練按鍵：合成的兩條聲道（數字沒有意義）
#   ./present.sh selftest      不需要錄音：三把尺的算術、名次、整條流程
#   ./present.sh export        runs/rehearsal/rehearsal.json 的摘要 → slides/assets/w14/w14-metrics.json（demo1）
#
# 沒有新套件、沒有模型：numpy 與 matplotlib。要有 ../w12_d3_four_moments/（清單、偵測器、fetch 都是它的）。
set -euo pipefail
cd "$(dirname "$0")"
PY="../.venv/bin/python"   # 所有 demo 共用 speech_ai/demos/.venv
[[ -x "$PY" ]] || { echo "還沒有共用環境，先跑 ../setup.sh" >&2; exit 1; }

cmd="${1:-show}"; shift || true
case "$cmd" in
  show|rehearse|replay|fetch|check|candidates|fake|selftest|export) exec "$PY" demo.py "$cmd" "$@" ;;
  *) echo "不認得的子命令：${cmd}" >&2; sed -n '2,17p' "$0" >&2; exit 2 ;;
esac
