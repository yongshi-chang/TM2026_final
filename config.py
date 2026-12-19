"""
共用設定檔：所有 notebook 一開頭都會 `import config`。
把「會被很多支程式用到的參數」集中在這裡，之後要改期間或路徑只要改一個地方。
"""
from pathlib import Path

# ── 路徑 ─────────────────────────────────────────────
# __file__ 是這個 config.py 自己的位置，.parent 就是 TextMining2026 資料夾
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"              # 爬下來、未處理的原始資料
DATA_INTERIM = ROOT / "data" / "interim"      # 清理到一半的中間檔
DATA_PROCESSED = ROOT / "data" / "processed"  # 可以直接拿去建模的資料
for p in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED):
    p.mkdir(parents=True, exist_ok=True)      # 資料夾不存在就建立

# ── 研究設定 ─────────────────────────────────────────
TARGET_ETF = "0050"
TIMEZONE = "Asia/Taipei"
NEWS_CUTOFF = "13:30"   # T 日 13:30 前的新聞 → 用來預測 T+1 日漲跌
START_DATE = "2020-03-23"   # 第一個有完整成分股的調整生效日（2020 年 3 月定期審核）
END_DATE = "2026-11-30"

# ── 爬蟲禮貌設定 ─────────────────────────────────────
# 模擬一般瀏覽器；每次請求之間隨機停 1~2.5 秒，避免對網站造成負擔或被封鎖
REQUEST_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/131.0 Safari/537.36"),
    "Accept-Language": "zh-TW,zh;q=0.9",
}
REQUEST_SLEEP = (1.0, 2.5)
REQUEST_TIMEOUT = 20    # 秒
