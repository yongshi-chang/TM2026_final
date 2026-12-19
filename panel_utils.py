"""
08 系列（個股層級）共用：特徵組、panel walk-forward、評估。
模型、Pipeline 沿用 model_utils.py，確保和 0050 層級用的是同一套設定。
"""
import time
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score
from model_utils import make_model, make_pipeline, HOLDOUT_START, MIN_TRAIN_DAYS

# ── 特徵 ─────────────────────────────────────────────
STOCK_NEWS = ["log_n_all", "log_n_focus", "has_news", "net_focus", "neg_k_focus", "tnet_focus", "net_all"]
MARKET_NEWS = ["tw_huang_net", "tw_huang_net_w", "us_huang_net", "us_huang_neg_k", "log_n_tw", "log_n_us"]
STOCK_PRICE = ["ret_1", "ret_5", "ret_20", "vol_20"]
CAL = ["gap_days"]
FEATURE_SETS = {
    "price": STOCK_PRICE + CAL,                                  # 對照組：只有個股股價
    "stock_news": STOCK_NEWS + CAL,                              # 只有個股自己的新聞
    "news": STOCK_NEWS + MARKET_NEWS + CAL,                      # 個股新聞＋市場新聞
    "news+price": STOCK_NEWS + MARKET_NEWS + STOCK_PRICE + CAL,  # 全部
}


# ── 依日期切的交叉驗證 ─────────────────────────────────
def date_block_cv(dates, n_splits=5):
    """
    和 TimeSeriesSplit 一樣「前面訓練、後面驗證」，但切點一定落在兩天之間。
    個股資料一天有 50 列，如果直接用 TimeSeriesSplit 按列切，同一天的股票可能一半在訓練、一半在驗證，
    同一天的股票會一起受大盤影響，這樣驗證分數會偏高。
    """
    udates = np.unique(dates)
    bounds = np.linspace(0, len(udates), n_splits + 2).astype(int)   # 把日期分成 n_splits+1 段
    for k in range(1, n_splits + 1):
        tr_end, va_end = udates[bounds[k] - 1], udates[bounds[k + 1] - 1]
        tr = np.where(dates <= tr_end)[0]
        va = np.where((dates > tr_end) & (dates <= va_end))[0]
        yield tr, va


# ── panel walk-forward ────────────────────────────────
def walk_forward_panel(panel, label, feature_set, model_name, retune_every=20, test_end=HOLDOUT_START,
                       min_train_days=MIN_TRAIN_DAYS, n_jobs=-1, verbose=True):
    """
    每個測試日 T：用所有 date < T 的「股票 × 日」訓練，一次預測 T 這天的每一檔股票。
    每 retune_every 個測試日重新調一次參數，中間每天用同一組參數重新訓練。
    """
    keep = ["date", "code", "weight", "ret_next", "ex_next", label] + FEATURE_SETS[feature_set]
    p = panel.dropna(subset=[label])[list(dict.fromkeys(keep))].sort_values(["date", "code"]).reset_index(drop=True)
    cols = FEATURE_SETS[feature_set]
    dates = p["date"].values
    udates = np.unique(dates)
    test_dates = [d for d in udates[min_train_days:] if d < test_end]

    out, best, t0 = [], None, time.time()
    for i, T in enumerate(test_dates):
        lo = np.searchsorted(dates, T, side="left")       # 資料已依日期排序：date < T 的列就是前 lo 列
        hi = np.searchsorted(dates, T, side="right")
        X_tr, y_tr = p[cols].iloc[:lo], p[label].iloc[:lo]
        if i % retune_every == 0:
            clf, grid = make_model(model_name, n_jobs)
            inner = n_jobs if model_name in ("logit", "nb", "svc", "mlp") else 1
            gs = GridSearchCV(make_pipeline(clf), grid, cv=list(date_block_cv(dates[:lo])),
                              scoring="neg_log_loss", n_jobs=inner).fit(X_tr, y_tr)
            best = gs.best_params_
        clf, _ = make_model(model_name, n_jobs)
        model = make_pipeline(clf).set_params(**best).fit(X_tr, y_tr)
        test = p.iloc[lo:hi]
        prob = model.predict_proba(test[cols])[:, 1]
        out.append(pd.DataFrame({"date": T, "code": test["code"].values, "weight": test["weight"].values,
                                 "y": test[label].values.astype(int), "prob": prob, "pred": (prob > 0.5).astype(int),
                                 "train_up_rate": y_tr.mean(), "ret_next": test["ret_next"].values,
                                 "ex_next": test["ex_next"].values, "params": str(best)}))
        if verbose and (i + 1) % 100 == 0:
            print(f"  {i + 1:>5}/{len(test_dates)} 天，經過 {time.time() - t0:5.0f} 秒", flush=True)
    return pd.concat(out, ignore_index=True)


# ── 評估 ─────────────────────────────────────────────
def daily_stats(pred, q=0.2):
    """每天一列：當天的正確率、baseline 正確率、當天的 AUC、多空組合報酬。"""
    rows = []
    for d, g in pred.groupby("date"):
        base_pred = int(g["train_up_rate"].iloc[0] > 0.5)               # 訓練窗多數類：全部猜同一邊
        n = len(g)
        k = max(1, int(round(n * q)))
        ranked = g.sort_values("prob")
        rows.append({
            "date": d, "n": n,
            "acc": (g["y"] == g["pred"]).mean(),
            "base_acc": (g["y"] == base_pred).mean(),
            "auc": roc_auc_score(g["y"], g["prob"]) if g["y"].nunique() == 2 else np.nan,
            "long_short": ranked["ret_next"].iloc[-k:].mean() - ranked["ret_next"].iloc[:k].mean(),
        })
    return pd.DataFrame(rows)


def evaluate_panel(pred):
    """
    顯著性一律用「天」當樣本（約 1,250 個），不是用「股票 × 日」（約 6 萬列），
    因為同一天的股票會一起受大盤、產業影響，不是彼此獨立的觀察值。
    """
    ds = daily_stats(pred)
    diff = ds["acc"] - ds["base_acc"]
    ls = ds["long_short"]
    return {
        "天數": len(ds),
        "股票日數": len(pred),
        "正確率(每日平均)": ds["acc"].mean(),
        "baseline(每日平均)": ds["base_acc"].mean(),
        "差距": diff.mean(),
        "差距 t 值": ttest_1samp(diff, 0).statistic,
        "差距 p 值": ttest_1samp(diff, 0, alternative="greater").pvalue,
        "每日 AUC 平均": ds["auc"].mean(),
        "多空每日報酬(bp)": ls.mean() * 1e4,
        "多空 t 值": ttest_1samp(ls, 0).statistic,
        "多空年化報酬": ls.mean() * 250,
        "多空 Sharpe(年化)": ls.mean() / ls.std() * np.sqrt(250),
    }
