# Paperazzi 📸 資工論文翻譯

> Paparazzi（狗仔隊）→ **Paperazzi**：緊追最新論文，第一時間翻成中文。

Paperazzi 是一個**完全在本機執行**的英文資工論文翻譯工具，把英文論文翻成**台灣繁體中文**。論文內容不會上傳到任何雲端服務。

- **Paperazzi-9B 模型**：以 Qwen3.5-9B 為基礎，使用 LoRA 微調蒸餾出的資工論文專用翻譯模型，量化成 Q4_K_M（5.8 GB），用 llama.cpp 執行。
- **網頁介面**：可以貼上文字翻譯，也可以上傳 PDF，產生**保留原排版**的中英對照 PDF。

模型下載：[huggingface.co/junjun421/Paperazzi-9B-GGUF](https://huggingface.co/junjun421/Paperazzi-9B-GGUF)（目前版本 **v2.0**，2026-12-26）

**v2.0 更新**：以 8,969 段資工論文重新訓練。和 v1.0 雙盲評比，兩位評審都偏好 v2.0（Claude 每段扣分 2.18 → 1.69，Codex 3.07 → 2.90），屬於小幅改善。詳見 [Hugging Face 模型頁](https://huggingface.co/junjun421/Paperazzi-9B-GGUF)。

## 功能

**貼上文字**
- 自動切段、套用術語表，可以平行翻譯。
- 輸出 Markdown 與中英對照 Word（.docx）。
- 術語可選「只寫中文」，或第一次出現時寫成「中文（English）」。
- 參考文獻可選擇保留英文不翻。

**PDF（保留原排版）**
- 透過 [BabelDOC](https://github.com/funstory-ai/BabelDOC) 分析版面，再交給 Paperazzi 逐段翻譯。
- 輸出左右並排或逐頁交替的雙語 PDF。
- 翻完會自動檢查排版：公式散開、文字重疊、字體縮小、殘留英文。
- 排版有問題的頁面會自動重翻修復。

**翻譯品質檢查（每段都會做，沒過就自動重翻）**
- 數字、公式、引用標號、引用括號不能遺失或改動。
- 術語表裡的術語必須照表翻譯。
- 不能出現簡體字或大陸用語（例如「哈希」「散列」「移動網絡」）。
- 標題裡不能殘留應該翻譯的英文字。
- 譯文長度異常、英文殘留過多時會重翻。

## 系統需求

- Windows 10 / 11
- NVIDIA 顯示卡，顯示記憶體 8 GB 以上（實際使用約 6.7 GB）。顯示卡驅動程式需支援 CUDA 13。
- 約 15 GB 硬碟空間。
- 網路：只有第一次安裝時需要下載（約 7 GB）。

## 安裝

```bat
git clone https://github.com/JunJun0421/Paperazzi.git
cd Paperazzi
setup.bat
```

`setup.bat` 會自動完成以下步驟：
1. 安裝 [uv](https://github.com/astral-sh/uv) 與 Python 套件。
2. 下載 llama.cpp（b13435，CUDA 13.5 版）到 `tools\llama.cpp`。
3. 安裝 BabelDOC 0.8.2 到 `tools\babeldoc`。
4. 從 Hugging Face 下載模型到 `models\`。

**從 v1.0 更新到 v2.0**：刪除 `models\paperazzi-9b-Q4_K_M.gguf`，再執行一次 `setup.bat`，它只會重新下載模型。

> 顯示卡驅動程式較舊、不支援 CUDA 13 的話，請把 `setup.bat` 裡的 `LLAMA_CUDA=13.5` 改成 `12.4` 再執行。

## 使用

雙擊 **`start_webui.bat`**。它會先在背景啟動翻譯伺服器（127.0.0.1:8080），再自動用瀏覽器開啟網頁介面（http://127.0.0.1:7860）。

- 翻譯結果存在 `outputs\`。
- 第一次翻 PDF 時，BabelDOC 會先下載版面分析模型，需要多等一下。

**自訂術語**：在網頁的「額外術語」欄位填寫，一行一條，例如：
```
bank = 庫
attention = 原文
```
右邊寫「原文」或跟英文相同，代表這個字保留英文不翻。

要永久修改術語表，請編輯 `glossary/cs_terms.tsv`。

## 效能

在 RTX 5070 Ti 上的實測結果：
- 生成速度約每秒 124 token。
- 一份約 6,000 個英文字的測試集約 43 秒翻完。
- 9 頁的 PDF 約 1 分鐘。

v1.0 在保留的測試集上（訓練與調整都沒有用到）：
- 兩位盲評評審都評為 0 個嚴重錯誤。
- 數字、公式、引用的保留率 99.8%。
- 術語表命中率 100%，大陸用語 0 個。

## 已知限制

- **一詞多義**：遇到一詞多義時可能選錯，例如資料投毒論文裡的「bank」被翻成「銀行」，這時請用額外術語指定。
- **邏輯關係**：範圍、否定、比較這類邏輯偶爾會譯錯，重要段落建議對照原文。
- **PDF 排版**：版面分析由 BabelDOC 處理。很密的段落或表格可能字體縮小，少數公式可能被拆散，這些是 BabelDOC 本身的限制。
- **思考模式**：模型以不思考的方式訓練，伺服器預設關閉思考模式（`enable_thinking: false`）。

## 專案結構

```
app/
  webui.py       網頁介面（Gradio）
  translator.py  切段、術語表、提示詞、品質檢查與重翻
  pdf_proxy.py   BabelDOC 與翻譯模型之間的轉接（OpenAI 相容 API，port 8090）
  pdf_check.py   PDF 排版檢查
glossary/
  cs_terms.tsv           資工術語表
  translated_words.json  標題殘留英文的檢查字表
setup.bat         一鍵安裝
start_server.bat  只啟動翻譯伺服器
start_webui.bat   啟動伺服器與網頁介面
```

## 授權

- 本專案程式碼：Apache License 2.0
- Paperazzi-9B 模型：Apache License 2.0（沿用 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 的授權）
- 外部工具（由 `setup.bat` 另外下載，不包含在本 repo 內）：
  - [llama.cpp](https://github.com/ggml-org/llama.cpp)：MIT
  - [BabelDOC](https://github.com/funstory-ai/BabelDOC)：AGPL-3.0
