"""
09b：把每篇新聞的 BERT 向量合成「每天」的特徵（0050 層級，設定 A 和 C）。只用 CPU。

用法：
    python 09b_bert_features.py --vec-dir data/vectors/bert-base-chinese --name bert
    python 09b_bert_features.py --vec-dir data/vectors/BAAI__bge-base-zh-v1.5 --name bge

做法（和 06c 的字典特徵同一個邏輯）：
- 台股新聞、美股新聞分開平均（理由見決策紀錄 D15e：兩種新聞的語氣不同，而且比例逐年改變）
- 設定 A 用 info_date、設定 C 用 info_date_preopen 決定新聞算到哪一天
- 沒有新聞的日子是空值，模型階段的補值步驟會處理

輸出：data/processed/bert_daily_{name}_{A,C}.csv.gz
欄位：date、{name}_tw_0 … {name}_tw_767、{name}_us_0 … {name}_us_767
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT / "data" / "processed"
SETTINGS = {"A": "info_date", "C": "info_date_preopen"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vec-dir", required=True)
    ap.add_argument("--name", required=True, help="欄位前綴，例如 bert、bge")
    ap.add_argument("--news", default=str(P / "news_clean.csv.gz"))
    args = ap.parse_args()

    vdir = Path(args.vec_dir)
    assert (vdir / "DONE").exists(), "09a 還沒跑完（找不到 DONE 標記檔）"
    vec = np.concatenate([np.load(f) for f in sorted(vdir.glob("chunk_[0-9][0-9][0-9][0-9][0-9].npy"))]).astype(np.float32)
    ids = pd.read_csv(Path(args.vec_dir) / "ids.csv")["newsId"].values
    meta = pd.read_csv(args.news, usecols=["newsId", "info_date", "info_date_preopen", "in_tw_stock", "in_us_stock"])
    meta = meta.set_index("newsId").loc[ids].reset_index()   # 依向量的順序排好
    assert len(meta) == len(vec)
    print(f"向量 {vec.shape}，新聞 {len(meta):,} 篇")

    days = pd.read_csv(P / "model_data_A.csv", usecols=["date"])["date"]       # 研究期間的交易日
    dim = vec.shape[1]
    for s, col in SETTINGS.items():
        parts = []
        for grp, flag in [("tw", "in_tw_stock"), ("us", "in_us_stock")]:
            m = meta[flag].values
            # 依日期分組取平均：先用 DataFrame 把向量和日期放在一起，再 groupby().mean()
            df = pd.DataFrame(vec[m], columns=[f"{args.name}_{grp}_{i}" for i in range(dim)])
            df["date"] = meta.loc[m, col].values
            parts.append(df.groupby("date").mean())
        out = pd.concat(parts, axis=1).reindex(days.unique())
        out.index.name = "date"
        path = P / f"bert_daily_{args.name}_{s}.csv.gz"
        out.reset_index().to_csv(path, index=False, compression="gzip", float_format="%.5f")
        print(f"設定 {s}：{out.shape[0]} 天 × {out.shape[1]} 欄，空值天數 {out.isna().any(axis=1).sum()} → {path.name}")


if __name__ == "__main__":
    main()
