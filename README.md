# AI 線上客服系統

使用 Streamlit 查詢室內裝修問答。輸入問題後，系統會找出語義最接近的既有問答。此模型僅供教學展示。

## 在 Windows 啟動

以下指令在專案目錄的 PowerShell 執行。已建立 `.venv` 時，可略過建立環境的指令。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run main.py --server.address=127.0.0.1
```

開啟 [客服頁面](http://127.0.0.1:8501/)。第一次查詢會載入 `BAAI/bge-small-zh-v1.5`，首次下載模型需要網路。已快取模型時可使用本機資料離線查詢。

## 問答資料

優先使用 Supabase 的 `public.qa_512`。在專案根目錄的 `.env` 設定以下兩個變數，或使用同名環境變數。

```dotenv
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SECRET_KEY=your-server-secret-key
```

金鑰只供後端使用，請勿提交 `.env` 至版本控制。系統每五分鐘更新一次 Supabase 問答快取。未設定連線或遠端讀取失敗時，會改讀同一目錄的 `qa_512.csv`，並在回答下方顯示來源。

資料表與 CSV 都使用 `id`、`question`、`answer`、`embedding` 四欄。每筆向量須由相同模型產生，CSV 的向量欄位使用 JSON 陣列。

## 查詢方式

1. 輸入問題並按「送出查詢」，或點選範例問題。
2. 系統將問題轉為 512 維單位向量，在後端計算與各筆問題向量的餘弦相似度。
3. 頁面顯示最相似的問題及原始回答。展開「查看相關問題」可閱讀另外兩筆結果。

每次查詢獨立比對。若問題超出室內裝修範圍，最相似的回答仍可能與需求無關。對話記錄只保留在當前工作階段，可按「清除對話」重新開始。
