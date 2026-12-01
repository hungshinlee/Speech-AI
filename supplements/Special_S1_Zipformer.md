# 專題 S1：Zipformer 家族——每個零件憑什麼留下來
<!-- en: Special Topic S1: The Zipformer Family — What Earned Each Piece Its Place -->
<!-- order: 7 -->
<!-- summary: A lecture outside the 14 weeks that reads one ASR encoder down to its code: Zipformer (2022), the ICLR 2024 paper version (Zipformer2 in the code) and the Zapformer preview. Includes a six-step build-it-yourself ladder with acceptance tests for re-implementing the pieces with a coding agent. -->
<!-- 此檔由 bin/publish_supplements.py 從 private repo 的 <course>/supplements/ 過濾產生，請勿在公開 repo 直接編輯。 -->

這是正式 14 週之外的專題，不在課程地圖上、不進評量。它接在第四週（Conformer、RNN-T、streaming）之後讀；會用到第三、六、七週的幾個詞，但不依賴那幾週的推導。

投影片：[Special Topic S1](../slides/s01.qmd)（英文投影片、中文授課，與每週的投影片相同）。

## 這一份在講什麼

主線在第四週用一行帶過 Zipformer。這一份把它打開：一個已經夠好的 encoder（Conformer），還能從哪裡改；每一個改動是先觀察到什麼問題才加的、論文用什麼證據留下它；三年後作者自己又把哪些拿掉。

先分清楚三個名字：

| 名字 | 是什麼 | 有沒有論文 |
|:---|:------------------------|:-------------|
| **Zipformer**（2022） | `k2-fsa/icefall` 裡的初代實作（`pruned_transducer_stateless7/`） | 沒有 |
| **Zipformer2** | 程式裡的類別名（`zipformer/`）；ICLR 2024 那篇題為 Zipformer 的論文描述的就是這一版 | 有（arXiv:2310.11230） |
| **Zapformer** | 預覽實作（icefall 的 `zapformer/`；Pull Request #2082，2026 年 11 月 25 日合併，標題仍是 preview） | 到 2026 年 11 月底沒有 |

所以這不是「三個模型各講一遍」。主角是論文版，因為它有消融表可以對；前後兩個版本是程式，用來看論文之前丟掉了什麼、論文之後又丟掉了什麼。

## 學完之後你應該能

1. 畫出 Zipformer2 的六段 U-Net 與每段的 frame rate，並說明為什麼中間幾段降到 6.25 Hz 不會丟掉輸出需要的時間解析度。
2. 說明一個 block 裡，一次算出的 attention 權重被哪三個模組重用、省下的是哪一部分的計算。
3. 從「觀察到的失效」推到「修法」：LayerNorm 被一個大常數通道繞過 → BiasNorm；Swish 在負半邊斜率消失 → Swoosh；Adam 的更新量不隨參數尺度變 → ScaledAdam。
4. 讀一張消融表：分辨哪些差距大於訓練的隨機性、哪些不是；說出這張表沒有回答的問題。
5. 對一個沒有論文的架構，分出三層證據（作者的說法、程式、第三方的採用），並指出各層之間對不上的地方。
6. 替「用 coding agent 重新實作一個零件」寫出驗收條件。

## Build it yourself：六階，每一階都有驗收條件

這一份沒有課堂 demo。取而代之的是一道階梯：用 coding agent（或自己寫）把零件重新實作出來。**每一階給的不是提示詞，是規格與驗收條件**——vibe coding 最大的風險是程式能跑但是錯的，而這個題目剛好有參考實作可以對答案。

全部不需要訓練語音辨識模型，一張 16 GB 的 GPU 綽綽有餘（多數階在 CPU 上就能做）。

**開始之前**：對答案的那一側要讓參考實作跑得起來。icefall 的 `zipformer/scaling.py` 一開頭就 `import k2`，所以那一側需要在 Linux 加 CUDA 的機器上裝 k2。你自己的實作不應該依賴 k2。

| 階 | 做什麼 | 驗收條件 | 預期會犯的錯 |
|:--|:--------------|:--------------------|:----------------|
| 1 | BiasNorm、SwooshR、SwooshL（各約二十行） | 隨機輸入下與參考實作的輸出逐元素一致（自己訂容差並寫下來）；SwooshR(0) = 0 | 把 BiasNorm 寫成「減掉 bias 的 LayerNorm」；把純量的 scale 做成逐通道 |
| 2 | Downsample、Upsample、Bypass，以及把一段包起來 | 形狀測試，要含長度不是倍數的情形；Bypass 的係數為 0 時輸出等於這一段的輸入、為 1 時等於模組的輸出 | 長度不整除時直接截斷；Upsample 寫成內插 |
| 3 | 一個完整的 block：attention 權重算一次，三個模組重用 | 把參考實作那一層的權重載進來，`eval()` 下輸出一致；**另外**驗證權重真的只算了一次 | 每個模組各算一次權重——輸出是對的，重用卻沒做到 |
| 4 | 整個 encoder | 自己的類別能載入官方 checkpoint 的 encoder 權重，同一段音訊的輸出一致 | 只在訓練時存在的機制漏掉了也會通過——請在報告裡列出「這個測試測不到什麼」 |
| 5（選做） | ScaledAdam 的核心兩步：乘上參數的尺度、把尺度當成要學的量 | 玩具迴歸問題上，把某一層的初始權重放大一百倍，畫出 Adam 與 ScaledAdam 的收斂曲線 | 把尺度當常數只算一次；漏掉 bias correction |
| 6 | 請 agent 列出 Zapformer 與 Zipformer2 的差異 | 每一條都回到程式指出行號；標出 agent 說錯、或說不出依據的 | 把演講或報導裡的說法當成程式的事實；把「還定義著」說成「還在用」 |

第 3、4 階要用的官方權重在 Hugging Face：`Zengwei/icefall-asr-librispeech-zipformer-2023-05-15`（中型，約 6,555 萬個參數；`exp/pretrained.pt`）。它的設定就是 icefall `zipformer/train.py` 的預設值。小型與大型分別是同一個帳號下的 `…-zipformer-small-2023-05-16` 與 `…-zipformer-large-2023-05-16`。

第 4 階是核心：**載入別人的權重、輸出對得上**，是重新實作唯一不能作弊的驗收。它也有限度——前向一致不代表訓練得出同樣的結果，因為有些機制只在訓練時存在；知道一個測試測不到什麼，和通過它一樣重要。

第 6 階練的是另一件事：不要相信摘要。請 agent 讀程式再整理是合理的用法，但它整理出來的每一句都要能指回某一行。

## 讀一個還沒有論文的東西

Zapformer 那一段的來源有三層，可信的方式不同：

- **作者的說法**：演講與報導。說的是設計的意圖與整體的結果，通常沒有條件（哪個資料集、哪個指標）。
- **程式**：某一個 commit 的實作。它不會說錯自己做了什麼，但它還在變——所以要釘版本、標日期。投影片釘在 2026-11-28 的那一版（合併進主線三天之後；那三天裡它又被修了兩次）。
- **第三方的採用**：別的團隊拿去訓練並公開了模型。這是「在作者以外的地方也行得通」的證據，但它同時換了資料量與訓練配方，不能歸因到架構。

三層之間有對不上的地方（例如優化器的名字、各段的 frame rate），課堂上會逐項看。對不上不一定是誰寫錯了，常常是同一個東西在不同時間、不同設定下的樣子。

## 參考資料

- Yao, Guo, Yang, Kang, Kuang, Yang, Jin, Lin & Povey, **Zipformer: A Faster and Better Encoder for Automatic Speech Recognition**, ICLR 2024（arXiv:2310.11230）— 主角；程式裡對應的類別是 `Zipformer2`
- Gulati et al., **Conformer: Convolution-augmented Transformer for Speech Recognition**, Interspeech 2020（arXiv:2005.08100）— 起點
- Kuang, Guo, Kang, Lin, Luo, Yao & Povey, **Pruned RNN-T for fast, memory-efficient ASR training**, Interspeech 2022（arXiv:2206.13236）— 這個 encoder 預設搭配的 loss（第四週）
- `k2-fsa/icefall` 的程式（原始碼，不是論文）：`egs/librispeech/ASR/zipformer/`（論文版）與 `egs/librispeech/ASR/pruned_transducer_stateless7/`（2022 的初代）
- `k2-fsa/icefall` 的 `egs/librispeech/ASR/zapformer/`（Daniel Povey；Pull Request #2082 "Zapformer preview"，2026-11-25 合併）— 預覽實作的原始碼，不是論文
- Sber, GigaAM-v4 的模型卡（Hugging Face `ai-sage/GigaAM-v4`）與 2026-11-27 的技術文章 — 廠商自己的說明，不是同儕審查的文獻
