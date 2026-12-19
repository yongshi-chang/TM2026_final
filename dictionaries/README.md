# 情緒字典來源

這個資料夾放研究用到的兩本情緒字典（原始檔，未經修改），以及字典檢查的結果。
對字典的所有修改（排除哪些詞、為什麼）都由 `06a_dictionary_review.ipynb` 產生，記錄在 `dictionary_review.csv`，原始檔不動。

## 1. 黃裕烈（2025）台灣財經情緒字典（主字典）

| 項目 | 內容 |
|---|---|
| 檔案 | `huang2025/RemiDictionary.xlsx` |
| 來源 | https://github.com/RemiMFB/Taiwan-Financial-Sentiment-Dictionary ，`data/Source Up to 2025/RemiDictionary.xlsx` |
| 版本 | 2026.03.20（GitHub commit 2c17c45）；2026 年 3 月新增否定詞表 |
| 內容 | 工作表 Positive（3,438）、Negative（4,145）、Negation of a Negative（9）、Negation of a Positive（164）、Added、Deprecated |
| 授權 | 資料：CC BY 4.0（`huang2025/LICENSE-DATA.txt`），使用時須標註出處 |
| 引用 | 黃裕烈（2025），〈台灣財經情緒字典與議題分類字詞之編製與應用：大型語言模型之協作與分類評估〉，《經濟論文》。DOI: 10.5281/zenodo.17076771 |

## 2. NTUSD 台灣大學情緒字典（通用字典，對照組）

| 項目 | 內容 |
|---|---|
| 檔案 | `ntusd/正面詞無重複_9365詞.txt`、`ntusd/負面詞無重複_11230詞.txt`（Big5 / cp950 編碼） |
| 來源 | 台大 NLP 實驗室官方 GitHub：https://github.com/ntunlplab/NTUSD （commit a25ab90） |
| 內容 | 正面詞 9,365、負面詞 11,230，繁體中文 |
| 授權 | MIT License（`ntusd/LICENSE.txt`） |
| 引用 | Ku, L.-W., & Chen, H.-H. (2007). Mining opinions from the web: Beyond relevance retrieval. *JASIST*, 58(12), 1838–1850. |
