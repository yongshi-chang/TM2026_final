# 新聞情緒量化與股價趨勢預測：以 0050 為例

文字探勘初論 期末專案。我們爬取 2020-03 ～ 2026-11 約 20 萬篇鉅亨網財經新聞，用財經情緒字典與 BERT 量化新聞情緒，嘗試預測元大台灣 50（0050）與其成分股的隔日漲跌。

## 結論

**在嚴格的時間序列驗證下，新聞情緒無法穩定預測 0050 的漲跌；加入股價特徵、換用非線性模型或神經網路、改用 BERT 向量，結果都一樣。這個結果與效率市場假說一致。**

- **驗證期**（2021-03 ～ 2026-05，1,250 個交易日）：0050 層級共 102 組「設定 × 特徵 × 模型」，**沒有任何一組的正確率顯著勝過「永遠猜同一邊」**（最小 p = 0.26）。個股層級 24 組也一樣。
- **預測力的上限**：最終流程 21 組模型的正確率，勝過 baseline 的 95% 信賴區間上界，最高 3.8 個百分點、中位數 2.3 個百分點。也就是說，就算有預測力，大概也不會超過這個幅度。
- **主要檢定**（設定 A，財經字典＋股價 vs 只用股價，MLP）：驗證期兩個模型意見不同的 377 天中，加入新聞的模型猜對 191 天、只用股價的猜對 186 天（p = 0.42）。
- **holdout**（2026-06 ～ 2026-11，124 個交易日，全程沒碰過，只跑一次）：21 組經 Holm 校正後都不顯著，主要檢定的方向甚至相反（p = 0.92）。
- **只在模型把握程度高的日子出手**（≥ 60%～90%）：驗證期沒有任何一組顯著，把握越高也沒有越準。

> 這不代表「證明市場有效率」：我們只能說，在這些常用方法、公開新聞與過去股價的資訊下，找不到可以穩定預測隔日方向的證據，此結果與半強式效率市場假說一致。

---

## 研究設計

### 三種預測設定

| 設定 | 使用的新聞 | 預測目標 | 角色 |
|---|---|---|---|
| **A** | t-1 日 13:30 ～ t 日 13:30 | t 日收盤 → t+1 日收盤，漲（1）或不漲（0） | 主要 |
| **overnight** | 同 A | t 日收盤 → t+1 日開盤（隔夜跳空） | 輔助 |
| **C** | t 日 09:00 ～ t+1 日 09:00 | t+1 日開盤 → t+1 日收盤（盤中） | 比較 |

- 13:30 是台股收盤時間：在收盤時決定隔天的部位，這是機構投資人實際能操作的時間點。
- 隔夜跳空佔 0050 日報酬變異的 59%，所以另外把「收盤 → 開盤」拆出來看。
- 平盤記為「不漲」（0）。

### 驗證方式

| 項目 | 做法 | 理由 |
|---|---|---|
| 切分 | **walk-forward**：每個測試日 T 只用 `date < T` 的資料訓練，訓練資料逐日累加 | 模擬真實情境，不會用到未來資料 |
| 重訓 | 每天重訓；每 20 個交易日在訓練窗內用 `TimeSeriesSplit(5)` 重新調參（評分用 log loss） | 驗證資料少，log loss 比正確率穩定 |
| 前處理 | 補空值 → 標準化 →（BERT 才有）PCA，都放在 Pipeline 裡，只用訓練窗資料計算 | 避免前處理偷看未來 |
| 期間 | 前 250 個交易日只訓練；驗證期 2021-03 ～ 2026-05；**holdout 2026-06-01 ～ 2026-11-30 在所有設定定案前完全不碰** | holdout 作為最終確認 |
| 評估 | 評估**全部**交易日，不篩選大漲大跌日；baseline 是「永遠猜比較多的那一邊」；多組比較用 **Holm 校正** | 只挑大波動日或只看最好的那一組，都會高估效果 |

---

## 流程

```
爬蟲 → 清理 → 字典檢查 → 每篇情緒分數 → 每日特徵 → 模型（0050 層級／個股層級／BERT）→ 最終流程（holdout）→ 有把握才出手
```

### 1. 成分股、權重與股價（`02_weights`、`02b_clean_prices.py`、`03_prices`）

- **研究期間** 2020-03-23 ～ 2026-11-30：起點是第一次有完整成分股資料的調整生效日。
- **成分股權重**：以 TEJ 每季末的 0050 完整持股為基準，季與季之間依各公司市值的變化推算每日權重：
  ```
  w(i,t) = V(i,q) × M(i,t) / M(i,q)，再除以當天所有成分股的總和
  ```
  V(i,q) 是季末的持股市值，M 是公司市值。和 TEJ 每月前十大的實際權重比對，平均絕對誤差 0.032 個百分點。
- **股價**：TEJ「調整股價（日）—除權息調整」，共 82 檔（81 家曾為成分股的公司＋0050）。
- **0050 分割**：2025-06-11 ～ 06-17 停止交易，2025-06-10 的標籤直接對到 06-18 的價格。

### 2. 新聞爬蟲（`04_crawl_news`）

- **來源：鉅亨網**的「台股新聞」與「美股雷達」兩個分類，用欄位 `in_tw_stock`、`in_us_stock` 標記來源。
- 選鉅亨網是因為它的 API 可以依日期取得完整的歷史新聞；Yahoo 股市每檔股票只保留最近約 200 篇，無法回溯。
- 共爬取 211,704 篇。

### 3. 新聞清理與對應成分股（`05_clean_news`）

- 去除重複與轉載稿，保留 **206,946 篇**。
- **新聞歸屬交易日**：`info_date`（13:30 切分，設定 A）與 `info_date_preopen`（09:00 切分，設定 C）。週末與假日的新聞歸到下一個交易日。
- **對應成分股**：優先使用新聞本身的股票標籤；沒有標籤的新聞才用標題比對公司名稱（排除「統一」「創意」等容易誤判的名稱，並先處理「長榮航」與「長榮」這類包含關係）。共 137,957 筆「新聞 × 成分股」。

### 4. 情緒字典與制式文字（`06a_dictionary_review`）

- **使用現成字典**：
  - 主字典：**黃裕烈（2025）台灣財經情緒字典**
  - 對照：**NTUSD**（通用情緒字典）
- **字典原版是起點，只排除在新聞中明顯是中性用法的詞**，判斷只看前後文、不看股價漲跌：

  | 字典 | 排除的詞 | 理由 |
  |---|---|---|
  | 黃裕烈 | 差、勝、壞、遲、開發、上市 | 在新聞裡多為中性用法（例如「價差」「上市公司」） |
  | 黃裕烈 | 獨霸、扳倒、壓倒性 | 同時列在正面與負面，方向不明 |
  | NTUSD | 告、妊、疥、尬 | 單字詞，在新聞裡幾乎都不是情緒用法 |

  排除後：黃裕烈正面 3,441、負面 4,294 詞；NTUSD 正面 9,362、負面 11,229 詞。完整紀錄在 `dictionaries/dictionary_review.csv`。
- **刪除制式文字**（免責聲明、投顧廣告、基金警語等）：在 20 篇以上文章中一字不差重複出現的句子列為候選，先用規則分類，規則判斷不了的人工決定。最後刪除 473 句（`dictionaries/boilerplate_review.csv`）。

### 5. 每篇新聞的情緒分數（`06b_sentiment`）

- 比對範圍：標題＋刪除制式文字後的內文；另外單獨算標題。由長到短比對，比對到的詞就遮掉，避免「虧損」又被算成「虧」。
- 分數：
  - **net** = (正面 − 負面) / (正面 + 負面)
  - 每千字負面詞數、每千字正面詞數（中文沒有斷詞，所以用字數當分母）
- 沒有命中任何情緒詞的文章（約 1%），net 記為空值，不當成中性的 0。

### 6. 每日特徵（`06c_daily_features`、`07a_model_data`）

- **台股新聞、美股新聞分開合成**：美股新聞的語氣本來就比較低（平均 net 約 0.1，台股約 0.45），而且美股新聞佔每天新聞的比例從約 18% 增加到 36%。混在一起平均，分數會因為比例改變而漂移。
- 每組特徵：net 平均、每千字負面詞數平均、標題 net 平均；台股另有**成分股權重加權**的 net。權重一律用**前一個交易日**的，避免設定 C 用到當天收盤才知道的市值。
- 其他特徵：log(1 + 篇數)、`gap_days`（距離上一個交易日幾天，處理週一新聞特別多的問題）、0050 過去 1／5／20 日報酬與 20 日波動度（**只用股價的對照組**）。
- 衰減的半衰期（0、2、5 天）當作超參數，在訓練窗內挑選。

### 7. 0050 層級模型（`07b`、`07c_run_all.py`、`07c_compare`）

- 模型：logistic regression、Gaussian NB、XGBoost、SVC、隨機森林、MLP。
- 特徵組：`price`、`huang`、`ntusd`、`huang+price`、`ntusd+price`，以及 BERT 的 `bert`、`bert+price`、`bge`、`bge+price`。
- `07b` 用「故意把明天的報酬當特徵」做正向對照，正確率 98.9%，確認特徵和標籤沒有錯位。
- 結果：102 組都沒有顯著勝過 baseline。

### 8. 個股層級模型（`08a_panel_data`、`08b_run_panel.py`、`08c_panel_compare`）

- 一列 = 一檔成分股 × 一天（約 8 萬列），用每檔股票自己的新聞預測它自己的報酬。
- **主要標籤 `y_ex`**：個股隔天報酬 − 0050 隔天報酬 > 0（扣掉大盤，看新聞能不能預測個股相對強弱）；`y_up`（個股隔天漲跌）作對照。
- 個股新聞只算「**聚焦新聞**」（一篇新聞標記 3 檔以下股票）：大盤新聞常一次標十幾檔，對個股來說不是它自己的消息。
- **顯著性以「天」為樣本**：同一天的股票會一起漲跌，不是獨立樣本。另外用多空組合（每天買機率最高的 1/5、放空最低的 1/5）檢驗排序能力。
- 結果：每日正確率都沒有勝過 baseline；多空組合最好的一組每天 12.3 bp，但只用股價就有 10.3 bp，而且經多重比較校正後不顯著。

### 9. BERT 向量（`09a_bert_embed.py`、`09b_bert_features.py`）

- 每篇新聞取「標題＋摘要」（沒有摘要的用內文前 150 字），轉成 768 維向量，BERT 本身不重新訓練：
  - `bert-base-chinese`：所有 token 的平均（mean pooling）
  - `BAAI/bge-base-zh-v1.5`：[CLS] 向量（此模型官方建議的用法）
- 同一天的向量取平均（台股、美股分開），在模型 Pipeline 裡用 PCA 降到 16 或 32 維（訓練窗內挑選），再接 logistic regression 或 MLP。
- 不微調整個 BERT：標籤是「隔天漲跌」，同一天上百篇新聞共用同一個標籤，雜訊很大，只有約 1,250 天的資料，微調很容易過度配適。

### 10. 最終流程（`10_holdout.py`、`10_holdout_compare`）

在看到 holdout 結果之前就先決定好：

- **模型**：三個設定都用**隨機森林與 MLP**。依驗證期 AUC 選擇，但各模型的差距都在抽樣誤差（約 ±0.016）以內，所以三個設定統一使用，不各自挑選。
- **特徵**：`price`、`huang+price`、`ntusd+price`（RF、MLP），以及 `bge+price`（MLP），共 7 組 × 3 個設定 = 21 組。新聞特徵都加上股價，才能回答「新聞在股價之外有沒有多提供資訊」。
- **主要檢定**：設定 A 的 `huang+price` × MLP vs `price` × MLP（McNemar 配對檢定）；其他結果用 Holm 校正。

**設定 A 的結果**（正確率；baseline = 永遠猜比較多的那一邊）

| 特徵 × 模型 | 驗證期（1,250 天） | holdout（124 天） |
|---|---|---|
| baseline | 0.517 | 0.524 |
| price × RF | 0.520 | 0.452 |
| price × MLP | 0.496 | 0.484 |
| huang+price × RF | **0.526** | 0.468 |
| huang+price × MLP | 0.500 | 0.411 |
| ntusd+price × RF | 0.498 | 0.597 |
| ntusd+price × MLP | 0.507 | 0.484 |
| bge+price × MLP | 0.506 | 0.508 |

- holdout 只有 124 天，正確率的誤差範圍約 ±9 個百分點，所以主要證據是驗證期；holdout 的角色是確認結論沒有被推翻。
- holdout 中原始 p 值最小的是 ntusd+price × RF（0.597，p = 0.063）。但它在驗證期只有 0.498，而且經 21 組的 Holm 校正後不顯著，比較像是運氣。
- overnight 與 C 的完整結果見 `10_holdout_compare.ipynb` 與 `results/10_final_summary.csv`。

### 11. 有把握才出手（`11_confidence`）

模型每天輸出「會漲」的機率，離 0.5 越遠代表越有把握，只在把握程度夠高的日子出手，看這些日子猜得準不準。

- **對象**：第 10 步的 21 組主要結果，以驗證期為主（holdout 出手日太少，只供參考）。
- **把握程度** = 模型對自己猜的方向給的機率 = max(機率, 1 − 機率)。例如機率 0.72 → 猜漲、把握 72%；機率 0.25 → 猜不漲、把握 75%。
- **固定門檻**：把握程度 ≥ 60%、70%、75%、80%、90% 才出手。
- **比較基準是出手那幾天自己的多數類**（那幾天都猜同一邊）：模型最有把握的日子，可能剛好集中在某段漲勢，那幾天本來就容易猜，所以不能和全期間的 baseline 比。
- 出手少於 20 天的不做檢定（正確率誤差會超過 ±20 個百分點）。各期間有做檢定的組合一起用 Holm 校正。

**結果一：各模型的「把握程度」差很多，而且不可靠**

| 模型 | 把握 ≥ 60% 的日子 | 把握 ≥ 70% 的日子 |
|---|---|---|
| RF（各特徵組） | 1～21% | 幾乎 0% |
| huang／ntusd+price × MLP | 27～41% | 5～12% |
| bge+price × MLP | 約 68% | 約 40% |

RF 是很多棵樹投票取平均，機率天生會往 0.5 靠攏，門檻一拉高就幾乎不會出手。bge+price × MLP 剛好相反：約 68% 的日子把握 ≥ 60%，但這些日子的正確率只有約 0.51。**模型說自己有把握，不代表真的比較準。**

**結果二：把握越高並沒有越準（驗證期）**

| 門檻 | ≥60% | ≥70% | ≥75% | ≥80% | ≥90% | 每天出手 |
|---|---|---|---|---|---|---|
| 有做檢定的組數 | 20 | 12 | 9 | 7 | 3 | 21 |
| 勝過 baseline 的平均幅度（百分點） | −1.0 | −3.0 | −2.4 | −0.4 | +2.3 | −0.9 |

- 51 個有做檢定的組合，**沒有任何一個 p < 0.05**，Holm 校正後也是。
- ≥90% 看起來是正的，但只剩 3 組 bge+price × MLP，每組 66～79 天，信賴區間很寬。最好的一組是 overnight（79 天正確率 0.557，baseline 0.506，p = 0.22），並不顯著。
- holdout：有做檢定的 16 組中，1 組原始 p < 0.05，Holm 校正後 0 組。

---

## 資料夾架構

```
TextMining2026/
├── config.py                  路徑、研究期間等共用設定
├── sentiment_utils.py         讀字典、切句、字典比對（06a、06b 共用）
├── model_utils.py             特徵組、模型與參數網格、walk-forward、評估（07、09、10 共用）
├── panel_utils.py             個股層級的 walk-forward 與評估（08 共用）
│
├── 02_weights.ipynb           TEJ 季持股 → 每段期間的成分股、曾為成分股的公司清單
├── 02b_clean_prices.py        TEJ 匯出的股價 → prices_daily.csv
├── 03_prices.ipynb            交易日、每日權重（含推算方法驗證）、0050 的三種標籤
├── 04_crawl_news.ipynb        爬鉅亨網新聞
├── 05_clean_news.ipynb        去重、歸屬交易日、對應成分股
├── 06a_dictionary_review.ipynb  字典檢查、制式文字判斷
├── 06b_sentiment.ipynb        每篇新聞的情緒分數
├── 06c_daily_features.ipynb   每日情緒特徵（台股／美股、權重加權）
├── 07a_model_data.ipynb       合併特徵、股價特徵、標籤 → 模型資料
├── 07b_walkforward_logit.ipynb  walk-forward 流程示範與正向對照
├── 07c_run_all.py             0050 層級：所有設定 × 模型 × 特徵組（可平行、可中斷續跑）
├── 07c_compare.ipynb          0050 層級結果比較
├── 08a_panel_data.ipynb       個股層級資料
├── 08b_run_panel.py           個股層級 walk-forward
├── 08c_panel_compare.ipynb    個股層級結果比較
├── 09a_bert_embed.py          每篇新聞 → BERT 向量（建議用 GPU）
├── 09b_bert_features.py       BERT 向量 → 每日特徵
├── 10_holdout.py              最終流程，在 holdout 上執行
├── 10_holdout_compare.ipynb   驗證期 vs holdout 最終結果
├── 11_confidence.ipynb        有把握才出手：把握程度 ≥ 門檻的日子的正確率
│
├── dictionaries/              兩本情緒字典原始檔（含授權）、字典與制式文字的檢查結果
├── data/                      資料（不放進 repo，見「資料」一節）
│   ├── raw/                   TEJ 匯出檔、爬下來的新聞
│   ├── interim/               中間檔
│   ├── processed/             清理後的資料、特徵、模型資料
│   └── vectors/               BERT 向量
├── results/
│   ├── walkforward/           0050 層級驗證期的每日預測
│   ├── holdout/               最終流程的 holdout 每日預測
│   ├── 07c_summary.csv        0050 層級結果總表
│   ├── 08c_summary.csv        個股層級結果總表
│   ├── 10_final_summary.csv   最終結果總表
│   └── 11_confidence_summary.csv  有把握才出手的結果
└── requirements.txt
```

### 主要的資料檔

| 檔案 | 產生自 | 內容 |
|---|---|---|
| `processed/prices_daily.csv` | 02b | 82 檔還原股價 |
| `processed/weights_daily.csv` | 03 | 每日成分股權重 |
| `processed/labels_0050.csv` | 03 | 0050 三種設定的報酬與標籤 |
| `processed/news_clean.csv.gz` | 05 | 清理後的新聞（206,946 篇） |
| `processed/article_stock_map.csv` | 05 | 新聞 × 成分股對應 |
| `processed/article_sentiment.csv.gz` | 06b | 每篇新聞的情緒分數 |
| `processed/features_daily_{A,C}.csv` | 06c | 每日情緒特徵 |
| `processed/model_data_{A,C}.csv` | 07a | 0050 層級模型資料 |
| `processed/panel_A.csv.gz` | 08a | 個股層級模型資料 |
| `processed/bert_daily_{bert,bge}_{A,C}.csv.gz` | 09b | BERT 每日特徵 |

---

## 如何重現

### 環境

```bash
pip install -r requirements.txt
```

`09a_bert_embed.py` 另外需要 `transformers` 與可以使用 GPU 的 PyTorch。只有 CPU 也能跑，但會慢很多；有 NVIDIA GPU 時，每個模型約 10 分鐘。

### 資料（不包含在 repo 中）

- **TEJ**（需要 TEJ 帳號）：
  - 0050 持股明細：`data/raw/tej_0050_holdings_202001_202611.xlsx`
  - 「調整股價（日）—除權息調整」：代碼用 `02_weights` 產生的 `data/processed/universe.csv`（81 家）再加上 0050，存成 `data/raw/tej_prices_daily_raw.csv`
- **新聞**：執行 `04_crawl_news.ipynb` 自行爬取。

### 執行順序

```bash
# 1. 資料
02_weights.ipynb → 02b_clean_prices.py → 03_prices.ipynb → 04_crawl_news.ipynb → 05_clean_news.ipynb

# 2. 情緒特徵
06a_dictionary_review.ipynb → 06b_sentiment.ipynb → 06c_daily_features.ipynb → 07a_model_data.ipynb

# 3. 0050 層級（字典特徵）
python 07c_run_all.py --jobs 6
python 07c_run_all.py --models rf mlp --feature-sets ntusd+price --jobs 6

# 4. 個股層級
08a_panel_data.ipynb
python 08b_run_panel.py --models logit nb xgb --jobs 6

# 5. BERT（09a 建議用 GPU）
python 09a_bert_embed.py --model bert-base-chinese
python 09a_bert_embed.py --model BAAI/bge-base-zh-v1.5
python 09b_bert_features.py --vec-dir data/vectors/bert-base-chinese --name bert
python 09b_bert_features.py --vec-dir data/vectors/BAAI__bge-base-zh-v1.5 --name bge
python 07c_run_all.py --models logit mlp --feature-sets bert bert+price bge bge+price --jobs 6

# 6. 最終流程
python 10_holdout.py --jobs 6

# 7. 看結果
07c_compare.ipynb、08c_panel_compare.ipynb、10_holdout_compare.ipynb、11_confidence.ipynb
```

- `.py` 程式都可以用 `--jobs` 指定同時跑幾組；中斷後重新執行，會自動跳過已經完成的組合。
- 0050 層級的 SVC、隨機森林與個股層級的模型比較耗時，建議在多核心的電腦上執行。

---

## 資料與授權

- **TEJ 資料與鉅亨網新聞內容受各自的使用條款保護，所以 `data/` 不放進 repo**；個股層級的逐日預測（`results/panel/`）含有由 TEJ 股價計算的報酬，也一併不放。
- 情緒字典：
  - 黃裕烈（2025），〈台灣財經情緒字典與議題分類字詞之編製與應用：大型語言模型之協作與分類評估〉，《經濟論文》。資料以 CC BY 4.0 授權。
  - Ku, L.-W., & Chen, H.-H. (2007). Mining opinions from the web: Beyond relevance retrieval. *JASIST*, 58(12), 1838–1850. NTUSD 以 MIT 授權。
  - 詳見 `dictionaries/README.md`。
