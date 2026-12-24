# Speech-AI — 語音處理與人機互動

**Speech Processing and Human-Machine Interaction** · English version: [README.md](README.md)

碩士班／博士班課程：14 週 × 3 小時，全為 lectures，中文授課；投影片與課程網站為英文。評量是期中報告（40%）與期末論文（60%），兩份都用 INTERSPEECH long paper 的格式寫，1–4 人一組。

**課程網站：**<https://hungshinlee.github.io/Speech-AI/>

**授課教師：**[李鴻欣 Hung-Shin Lee](https://web.ntnu.edu.tw/~hslee/)

**開課學期：**115 學年度第 1 學期（Fall 2026）· 最後更新：2026 年 12 月 23 日

這個 repo 放的是課程**對外公開**的部分——網站原始碼、投影片、課堂 demo 程式、補充教材與報告範本。產生這些內容的教學材料（完整課程大綱、講稿、題目與 rubric）在另一個 private repo，不在這裡；見〈[刻意不放在這裡的東西](#刻意不放在這裡的東西)〉。

## 一句話說這門課

整門課從一個問題倒推回來：**怎麼建一個能邊說邊聽、能被打斷、知道什麼時候輪到自己說話的語音對話系統？** 以「半雙工／全雙工語音對話 AI 系統」為終點，倒推所需的訊號處理、表徵學習、生成模型與互動建模知識，只教那些，對齊 2025–2026 的技術狀態。深度設定在研究所：含推導骨架、每個想法背後的文獻脈絡與 open problems。

三條主軸貫穿十四週，對每一層都問一次：**表徵**（這一層用什麼表徵——waveform、spectrogram、continuous SSL feature、discrete token——誰決定 frame rate）、**延遲**（這個模組吃掉多少 latency budget，是 lookahead 造成的演算法延遲還是計算延遲）、**監督**（這個能力從哪來——標註資料、自監督、合成資料，還是人類偏好）。

## 課程地圖

| Part I — 基礎 | Part II — 模組 | Part III — 對話系統 |
|---|---|---|
| W1 語音對話系統的系統觀與延遲預算 | W7 語音辨識：先驗放在哪裡——三種範式、解碼、biasing 與 LLM 化 | W11 Audio-Native 語言模型：文字留在哪裡——半雙工語音對話的建成 |
| W2 語音訊號、聽覺前端與表徵的物理基礎 | W8 語音合成 I：從一行字到一段聲音——長度、變異、波形、延遲各放在哪裡 | W12 全雙工 I：他講完了沒——Turn-Taking 從偵測到預測 |
| W3 對齊問題：從 HMM 到 CTC | W9 語音合成 II：裁判是誰——可控性、後訓練、評估與濫用防範 | W13 全雙工 II：每一格都在聽、每一格都在說——架構、每一格的帳與資料 |
| W4 序列模型與 streaming 架構：Transformer、Conformer、RNN-T | W10 全雙工的物理層：麥克風聽到的不只是使用者——VAD、AEC、增強、分離與說話人 | W14 收束：你怎麼知道它好——評估、後訓練、落地與還沒解的題 |
| W5 自監督表徵學習（SSL）：語音基礎模型的來源 | | |
| W6 Neural Audio Codec 與離散化：語音成為「語言」的關鍵一步 | | |

**W6 是全課樞紐。** Part III 的一切都建立在那一週定下的三件事上——frame rate、token budget、語意與聲學資訊的分離——所以這一週不能缺席。W3、W6、W8 是三個數學高峰。

## 已公開的內容

115 學年度第 1 學期的課已經上完，**十四週全部開放**：每一週的頁面（定位、learning objectives、demos、參考資料）、投影片（`slides/wNN.qmd`，reveal.js）與 demo 程式（`demos/wNN_dK_*/`）——Part I、II、III 全部。

有幾個 demo 還沒做完，每週頁面與各自的 README 都照實寫：W12 demo 2 還沒有彩排、W12 demo 1 的手標邊界還要修正、W13 demo 2 的逐格紀錄要等第二次長跑。有些錄音不公開——授課者自己的聲音，以及 CANDOR 語料的聲音（條款不允許再散布）；README 寫了怎麼用自己的錄音跑那幾個 demo。

每週頁面之外：

- **Syllabus** 有課程設定、三段式結構，以及**延遲預算**——全課共用的座標系，每一週都拿它來量。
- **Slides** 是投影片索引；每份 deck 在每個現場 demo 之前有一張說明頁，之後用 fragment 揭露實測結果。彩排結果與課堂預測相反時（W6 demo 1：Mimi 只留第一個 codebook，字與聲音都不在），投影片照實寫，不留預測。
- **Resources** 列核心教科書、每週一篇論文、demo 跑在上面的工具鏈，以及示範硬體上做不到的事。
- **Supplements** 共六項：兩頁的**數學前置清單**（前四週用到的數學），以及支撐兩份評量的五項——**26 張選題問題卡**（臺灣本土語言、語音對話、codec 與 SSL、評估、強健性；資源於 2026-10-16 逐一對官方頁面查過；方法留給你決定）、**期中報告**指南（從一張問題卡走到一個 proof of concept）、**期末論文**指南（從 MVP 到 conference-ready paper）、**語音論文的寫作與敘事邏輯**，以及兩份報告共用的 **LaTeX 報告範本**（INTERSPEECH 2026 long-paper kit 加上寫作與研究的提示框；下載 ZIP，在 Overleaf 或自己的電腦上寫）。五份指南是中文，範本是英文。
- **Special Topics** 列正式十四週之外的專題，不在課程地圖上、不進評量；每一個都有英文投影片與一頁英文說明。**S1 是 Zipformer 家族**：把一個 ASR encoder 讀到程式碼——Zipformer（2022）、ICLR 2024 的論文版（程式裡叫 Zipformer2）與 Zapformer 預覽版；說明頁有一份六階的階梯，用 coding agent 把各個零件重新實作出來。**S2 是機率模型的年代**：問神經網路接手之前那些系統的想法後來去了哪裡——九站，從 Baum–Welch 到去殘響與波束成形，每一站回頭指主線教過的一個問題；說明頁列了四個可以在筆電上自己試的題目。

## 給修課同學

- **你不需要跑任何東西。** 本課全為 lectures，所有 demo 由授課者現場執行；投影片上的每個數字都來自 `demos/*/runs/rehearsal/` 裡進版控的彩排紀錄。程式公開是讓你能讀、能重跑、能改。
- **每週頁面有 Demos 區塊**——每個 demo 一列，寫 *Why*、*What you see*、*Result*，連到該 demo 的資料夾與學生版 README。投影片 footer 上的 `Demo K` 與這裡的編號一致。
- **投影片沒有講稿。** 在 deck 裡按 `S` 打開的講稿欄是空的——那是刻意的，不是壞掉：中文講稿屬於教學材料，不公開。
- **Demo 只在一台機器上測過**——MacBook Pro M5 Max（64 GB 統一記憶體、無 CUDA），Python 3.12。`demos/README.md` 說明哪些 demo 可攜（純標準函式庫，或純 CPU 的 numpy／scipy／PyTorch）、哪些需要 Apple silicon（`mlx`）；所有套件版本釘在 `demos/versions.lock`，模型版本釘在各 demo 的 `model.lock`。幾個 demo 用到的授課者錄音不公開，那幾份 README 寫明怎麼自己錄。
- **引用上站前會先過濾。** 大綱裡標為未查證的條目直接不上站，而不是附一句但書放上去；W2 起每一週改寫時新增的引用都已對 arXiv 摘要頁、ACL Anthology、ISCA archive、PMLR 或 Crossref 比對過 title 與第一作者。來源若是 blog、model card 或規格文件而非同儕審查論文，句子本身會寫明。
- 網站有**展示模式**（按 `z` 或點 navbar 的按鈕），會收起兩側欄位方便投影。

## Repo 結構

這個 repo 大部分是**產物**。標 ⚙︎ 的檔案在下次發佈時會被覆蓋，不要手改；每個這類檔案的第一行都寫著正本在哪裡。

| 路徑 | 說明 |
|---|---|
| `index.qmd`、`syllabus.qmd`、`resources.qmd` | 手寫的站台頁面（英文） |
| `docs/site-en.md` | Syllabus 與 Resources 引用的英文段落來源（延遲預算、教科書、每週一篇論文、工具鏈） |
| `docs/course-map-en.md` | 英文課程地圖，保留備查；首頁上的那份是產生的 |
| `weeks/w01.qmd` … `w14.qmd` | ⚙︎ 每週頁面，由 `scripts/build_weeks.py` 從 private 大綱過濾產生 |
| `_includes/*.md` | ⚙︎ 產生的片段：課程地圖、週次表、閱讀表、延遲預算、教科書、工具鏈 |
| `_includes/guides/*.md`、`guides/*.qmd` | ⚙︎ 每週的中文導讀，從 private 正本刪掉 private 區塊後發佈；`build_weeks.py` 把它做成自己一頁 `guides/wNN.qmd`，從那一週的頁面、投影片連結的下面連過去 |
| `slides.qmd`、`supplements.qmd`、`special-topics.qmd` | ⚙︎ 投影片索引、補充教材索引與專題索引（專題的說明頁是 `supplements/Special_SN_*.md`） |
| `slides/wNN.qmd`、`slides/sNN.qmd`、`slides/theme.scss`、`slides/assets/` | ⚙︎ **剝除講稿**後的投影片，從 private 正本發佈；`assets/wNN/` 放圖，以及投影片上每個數字的來源 `wNN-data.json`／`wNN-metrics.json` |
| `slides/scripts/` | ⚙︎ W1 投影片引用的分析腳本（雙聲道錄音的 energy VAD 與 overlap／response／stop latency、雙軌時間軸圖） |
| `demos/` | ⚙︎ 課堂 demo 程式、彩排紀錄與學生版 README，白名單制發佈；入口是 `demos/README.md`，`common.py`／`dsp.py`／`selftest.py` 是共用模組，`setup.sh` 依 `versions.lock` 建共用的 `.venv` |
| `supplements/*.md` | ⚙︎ 補充教材（中文），從 private 正本刪掉 private 區塊後發佈 |
| `supplements/Speech_AI_Report_Template.md`、`supplements/speech-ai-report-template.zip` | ⚙︎ 報告範本的一頁說明與 LaTeX 專案 ZIP，都從 private 的 `report-template/` 產生 |
| `supplements/*.qmd` | ⚙︎ 各指南的 Quarto 包裝，由 `build_weeks.py` 產生 |
| `scripts/build_weeks.py`、`scripts/visibility.py` | 過濾器：大綱哪些區塊公開（預設不公開、白名單制）、引用標記怎麼處理、哪些週次已開放、Demos 表的版面 |
| `styles.scss`、`_present-mode.html`、`_quarto.yml` | 站台主題、展示模式、Quarto 設定 |
| `.github/workflows/publish.yml` | CI：洩漏檢查加 `quarto render`，部署到 GitHub Pages |
| `CLAUDE.md` | 在這個 repo 工作的須知：哪些是產物、哪些可以手改 |

## 刻意不放在這裡的東西

課程大綱（`course-outline.md`）是這門課唯一的真相來源，只存在於 private repo。站上的每週頁面是從它經**預設不公開的過濾器**產生的：每週只有三個區塊公開——*定位*、*Learning objectives*、*參考資料*——加上連到已公開程式的學生版 *Demos* 區塊。課堂時間分配、學生誤解清單、給授課者的 demo 腳本與教學設計備註都不公開。投影片裡的中文講稿、授課者版的 demo README（彩排筆記與退路）、授課者自己的錄音、補充教材裡的 private 區塊、所有評量材料（題目與 rubric）亦同。

若這個 repo 裡出現 `docs/course-outline.md`，那是回歸 bug，不是功能。

## 網站怎麼建

正常入口是 private repo 的 `bin/publish.py`。它一次依序做：

1. 從投影片正本重抽講稿（授課者的可列印講稿才不會與 deck 漂移）；
2. 發佈**剝除講稿**的投影片，連同 `theme.scss` 與 `assets/`；
3. 走五條白名單通道複製，名單都在 private 的 `sites.json`：demo 資料夾（`public_demos`，授課者的錄音擋掉、彩排紀錄裡的絕對路徑換掉）、補充教材（`public_supplements`，刪掉 private 區塊）、每週的中文導讀（`public_guides`，刪掉 private 區塊，並檢查每一張圖與投影片連結都在）、報告範本（`public_report_template`，打包成 ZIP 加一頁說明），以及課程若有講義 PDF 也在這一步；
4. 用 `course-outline.md` 跑每週頁面與 `_includes/` 片段的過濾建置；
5. 對 `weeks/`、`_includes/`、`guides/`、`slides/`、`demos/`、`supplements/` 做洩漏檢查——只要殘留一個 `::: {.notes}` 區塊就中止發佈。

它**不會**自動 commit 或 push，那兩步手動做，這樣一定看得到 diff。

```bash
cd ~/Course-Hub && python3 bin/publish.py speech_ai
```

只要從大綱重建每週頁面時（這條路不更新投影片、demo 與補充教材）：

```bash
export COURSE_OUTLINE=~/Course-Hub/speech_ai/course-outline.md
python3 scripts/build_weeks.py   # 改完大綱後必跑
quarto preview                   # 本機預覽（brew install --cask quarto）
quarto render                    # 產出 _site/
```

Push 到 `main` 觸發 GitHub Actions，但 CI **不重建**每週頁面（它讀不到大綱），只做洩漏檢查與 `quarto render`。這個設計的代價是：忘記在本機重跑建置，網站就會漂移。

開放新的一週要同時改兩處：`scripts/build_weeks.py` 的 `PUBLISHED_WEEKS` 加上該週（控制首頁、課程地圖與 resources 是否給連結），以及 `_quarto.yml` 的 `render` 清單與 sidebar 加上該頁（控制頁面是否存在）。投影片索引要該週在 `PUBLISHED_WEEKS` 裡、而且 `slides/wNN.qmd` 存在，才會連到 deck **和該週頁面**，所以 deck 可以比該週先發佈到這裡、不會出現連結。但 `slides/*.qmd` 在 render 清單裡：該週開放之前不要 commit 它。

補充教材寫在 private repo、登錄在 `sites.json`；每份 H1 下方有 `en`／`order`／`summary` 三行註解，用來產生 Supplements 索引。每週的英文標題寫在大綱週次標題的下一行（`<!-- en: ... -->`），缺了建置會報錯。

## 語言

站台骨架與已公開每週頁的內文都是英文。每週的英文版寫在大綱裡與中文並列，建置時抽出；沒有英文區塊的週次退回中文而不會壞掉，建置結束會印出尚待翻譯的週次清單。三處刻意保留中文：每週頁的 `subtitle`（中文週次標題，供對照）、`guides/` 的每週導讀（一週一週補，W12 先有）、`supplements/` 的五份指南；後兩者對齊授課語言（同一個資料夾裡的專題說明頁是英文）。報告範本是英文，跟你要寫的論文一樣。
