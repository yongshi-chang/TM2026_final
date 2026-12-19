"""
02b 清理 TEJ 調整股價（日）

輸入：data/raw/tej_prices_daily_raw.csv
      TEJ「調整股價(日)-除權息調整」匯出檔，Big5（cp950）編碼、逗號分隔
輸出：data/processed/prices_daily.csv   長表，一列 = 一檔股票的一天
      data/interim/price_coverage.csv   每檔股票的資料起訖與筆數，用來檢查有沒有缺資料

執行方式（在 TextMining2026 資料夾）：python 02b_clean_prices.py
"""
import pandas as pd
import config

RAW = config.DATA_RAW / "tej_prices_daily_raw.csv"

# ── 1. 讀檔 ─────────────────────────────────────────────
# TEJ 匯出的中文是 Big5 編碼；cp950 是微軟版的 Big5，收錄的字更多，比較不會遇到讀不了的字。
# dtype=str：先全部當文字讀進來，避免代碼前面的 0 不見（例如 0050 變成 50），之後再自己轉型。
df = pd.read_csv(RAW, encoding="cp950", dtype=str)
df = df.apply(lambda s: s.str.strip())          # 去掉每格前後多餘的空白（TEJ 會補空白）

# ── 2. 「2330 台積電」拆成代碼與名稱 ──────────────────────
# split(" ", n=1)：只在第一個空白切一刀，名稱裡如果還有空白也不會被切壞
parts = df["證券代碼"].str.split(" ", n=1)
df["code"] = parts.str[0]
df["name"] = parts.str[1]

# ── 3. 挑欄位、改英文欄名、轉型 ───────────────────────────
# 刪掉的欄位：上市別、股價漲跌、高低價差%、次日開盤參考價／漲停價／跌停價
# 原因：這些欄位是用「未調整」的價格算的，和調整後股價放在一起容易混淆，研究也用不到。
num_cols = {
    "開盤價(元)": "open", "最高價(元)": "high", "最低價(元)": "low", "收盤價(元)": "close",
    "成交量(千股)": "volume_k", "成交值(千元)": "value_k", "市值(百萬元)": "mktcap_m",
}
out = pd.DataFrame({
    "code": df["code"],
    "name": df["name"],
    "date": pd.to_datetime(df["年月日"], format="%Y%m%d"),
    "market": df["市場別"],                 # TSE 上市、OTC 上櫃、REG 興櫃
})
for zh, en in num_cols.items():
    out[en] = pd.to_numeric(df[zh], errors="coerce")
out["limit_flag"] = df["漲跌停"].fillna("")                       # + 漲停、- 跌停
out["full_delivery"] = df["全額交割(Y)"].eq("Y")                  # 全額交割股
out["delist_date"] = pd.to_datetime(df["下市日期"], format="%Y%m%d", errors="coerce")
# 成交量 0 = 當天沒有交易（停止買賣，例如 0050 在 2025/6/11～6/17 因 1 拆 4 暫停交易），
# 收盤價只是沿用前一天，算報酬時要特別處理
out["no_trade"] = out["volume_k"].eq(0)

out = out.sort_values(["code", "date"]).reset_index(drop=True)

# ── 4. 品質檢查 ─────────────────────────────────────────
assert not out.duplicated(["code", "date"]).any(), "同一檔股票同一天出現兩筆"
assert out["close"].notna().all(), "有收盤價是空的"

coverage = (out.groupby("code")
            .agg(name=("name", "last"), n_days=("date", "size"),
                 first_date=("date", "min"), last_date=("date", "max"),
                 no_trade_days=("no_trade", "sum"),
                 markets=("market", lambda s: "→".join(dict.fromkeys(s))),   # 依序列出曾經的市場別
                 delist_date=("delist_date", "max"))
            .reset_index())

# ── 5. 存檔（utf-8-sig：Excel 打開中文才不會變亂碼）──────
out.to_csv(config.DATA_PROCESSED / "prices_daily.csv", index=False, encoding="utf-8-sig")
coverage.to_csv(config.DATA_INTERIM / "price_coverage.csv", index=False, encoding="utf-8-sig")

print(f"完成：{len(out):,} 列、{out['code'].nunique()} 檔、{out['date'].nunique()} 個交易日")
print(f"期間：{out['date'].min().date()} ～ {out['date'].max().date()}")
print("\n資料不是從頭到尾都有的股票：")
full_n = out["date"].nunique()
print(coverage[coverage["n_days"] < full_n].to_string(index=False))
print("\n曾經沒有交易的天數（前 8 名）：")
print(coverage.nlargest(8, "no_trade_days")[["code", "name", "no_trade_days"]].to_string(index=False))
