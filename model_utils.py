"""
07 系列共用：特徵組、模型、walk-forward、評估。

07b、07c、07d 都 import 這個檔案，保證每支 notebook 用的是同一套規則（同 sentiment_utils.py 的理由）。
"""
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning

# 神經網路訓練到 max_iter 次還沒「完全收斂」時會跳 ConvergenceWarning。
# 我們刻意把 max_iter 設得不大（加上 L2 正則化），效果類似提早停止訓練、避免過度配適，所以這個警告可以忽略，
# 不關掉的話每次訓練都會印一次，會像之前 SVC 那樣洗版。
warnings.filterwarnings("ignore", category=ConvergenceWarning)
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, matthews_corrcoef

# ── 期間 ─────────────────────────────────────────────
HOLDOUT_START = "2026-06-01"   # 這天以後是 holdout，所有設定定案以前不碰
MIN_TRAIN_DAYS = 250           # 至少累積 250 個交易日（約 1 年）才開始預測

# ── 特徵 ─────────────────────────────────────────────
HALF_LIVES = [0, 2, 5]         # 衰減半衰期（交易日）；0 = 不衰減
PRICE_COLS = ["ret_1", "ret_5", "ret_20", "vol_20"]
COUNT_COLS = ["log_n_tw", "log_n_us"]
CAL_COLS = ["gap_days"]
EMB_PARTS = ("bert", "bge")    # 09b 產生的 BERT 向量特徵
EMB_DIM = 768
PCA_GRID = [16, 32]            # BERT 向量先用 PCA 降到幾維（在訓練窗內挑）


def news_cols(k):
    """字典 k（huang / ntusd）的情緒特徵。這些欄位會做衰減。"""
    return [f"tw_{k}_net", f"tw_{k}_net_w", f"tw_{k}_neg_k", f"tw_{k}_tnet",
            f"us_{k}_net", f"us_{k}_neg_k", f"us_{k}_tnet"]


def decayed_name(col, h):
    return col if h == 0 else f"{col}_h{h}"


def feature_cols(feature_set, h=0):
    """
    feature_set 用 + 組合：'price'、'huang'、'ntusd'、'huang+price' …
    h 是半衰期，只套用在情緒特徵上（篇數、股價、日曆特徵不衰減）。
    """
    cols = []
    for part in feature_set.split("+"):
        if part == "price":
            cols += PRICE_COLS
        elif part in ("huang", "ntusd"):
            cols += [decayed_name(c, h) for c in news_cols(part)] + COUNT_COLS
        elif part in EMB_PARTS:
            cols += [f"{part}_{g}_{i}" for g in ("tw", "us") for i in range(EMB_DIM)] + COUNT_COLS
        else:
            raise ValueError(f"不認得的特徵組：{part}")
    return list(dict.fromkeys(cols + CAL_COLS))      # 去掉重複、保留順序


def uses_embeddings(feature_set):
    return any(p in EMB_PARTS for p in feature_set.split("+"))


def load_model_data(data_name, feature_set):
    """讀 model_data_{A,C}.csv；特徵組有 BERT 向量時，再接上 09b 產生的 bert_daily 檔。"""
    import config
    data = pd.read_csv(config.DATA_PROCESSED / f"model_data_{data_name}.csv")
    for part in feature_set.split("+"):
        if part in EMB_PARTS:
            emb = pd.read_csv(config.DATA_PROCESSED / f"bert_daily_{part}_{data_name}.csv.gz")
            data = data.merge(emb, on="date", how="left", validate="one_to_one")
    return data


def half_lives_for(feature_set):
    """沒有情緒特徵的特徵組（例如只有股價），半衰期沒有意義，只試 0。"""
    has_news = any(p in ("huang", "ntusd") for p in feature_set.split("+"))
    return HALF_LIVES if has_news else [0]


# ── 模型與參數網格 ─────────────────────────────────────
def make_model(name, n_jobs=-1):
    """
    回傳（分類器, 參數網格）。網格裡的 key 要加 'clf__'，因為分類器在 Pipeline 裡叫做 clf。
    n_jobs：隨機森林、XGBoost 自己要用幾個核心（-1 = 全部）。07c 同時跑很多組合時設成 1，改成「一個核心跑一組」。
    """
    if name == "logit":
        return LogisticRegression(max_iter=2000), {"clf__C": [0.01, 0.1, 1, 10]}
    if name == "nb":
        return GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]}
    if name == "rf":
        return (RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=n_jobs),
                {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [10, 30]})
    if name == "svc":
        # SVC 本身只會輸出「離分隔線多遠」，不是機率；CalibratedClassifierCV 用交叉驗證把它轉換成機率（Platt scaling）。
        # 舊寫法 SVC(probability=True) 做的是同一件事，但 scikit-learn 1.9 起被淘汰，改用官方建議的寫法。
        # SVC 被包在 CalibratedClassifierCV 裡面，所以參數名稱多一層：clf__estimator__C。
        return (CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False),
                {"clf__estimator__C": [0.1, 1, 10], "clf__estimator__gamma": ["scale", 0.01]})
    if name == "mlp":
        # 前饋神經網路（feed-forward neural network）：輸入層 → 一層隱藏層（ReLU）→ 輸出層（sigmoid 機率）。
        # alpha 是 L2 正則化強度，作用和 logistic regression 的 1/C 一樣，數字越大越不容易過度配適。
        return (MLPClassifier(max_iter=300, random_state=0),
                {"clf__hidden_layer_sizes": [(16,), (64,)], "clf__alpha": [1e-2, 1.0]})
    if name == "xgb":
        from xgboost import XGBClassifier            # 只有用到時才 import，沒裝 xgboost 也能跑其他模型
        return (XGBClassifier(n_estimators=200, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              tree_method="hist", random_state=0, n_jobs=n_jobs, verbosity=0),
                {"clf__max_depth": [2, 3], "clf__min_child_weight": [5, 20]})
    raise ValueError(f"不認得的模型：{name}")


def make_pipeline(clf, pca=False):
    """
    補空值 → 標準化 →（BERT 向量才有：PCA 降維）→ 分類器。全部包在同一個 Pipeline 裡，
    fit 的時候只用訓練資料算平均數、標準差和主成分，所以預測測試日時不會用到未來的資訊。
    """
    steps = [("impute", SimpleImputer(strategy="mean")), ("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(random_state=0)))
    return Pipeline(steps + [("clf", clf)])


# ── walk-forward ─────────────────────────────────────
def tune(train, label, feature_set, model_name, n_splits=5, n_jobs=-1):
    """在訓練窗內用 TimeSeriesSplit 一起挑半衰期 h 和模型參數，評分標準是 log loss。"""
    best = None
    for h in half_lives_for(feature_set):
        clf, grid = make_model(model_name, n_jobs)
        pca = uses_embeddings(feature_set)
        if pca:
            grid = {**grid, "pca__n_components": PCA_GRID}
        inner = n_jobs if model_name in ("logit", "nb", "svc", "mlp") else 1   # 樹模型自己已經平行，GridSearch 就不再平行
        gs = GridSearchCV(make_pipeline(clf, pca), grid, cv=TimeSeriesSplit(n_splits=n_splits),
                          scoring="neg_log_loss", n_jobs=inner)
        gs.fit(train[feature_cols(feature_set, h)], train[label])
        if best is None or gs.best_score_ > best["score"]:
            best = {"h": h, "params": gs.best_params_, "score": gs.best_score_}
    return best


def walk_forward(data, label, feature_set, model_name, retune_every=20, test_end=HOLDOUT_START,
                 min_train=MIN_TRAIN_DAYS, verbose=True, n_jobs=-1, test_start=None):
    """
    每個測試日 T：只用 date < T 的資料訓練，預測 T 那一列。
    每 retune_every 個測試日重新調一次參數，中間每天用同一組參數重新訓練。
    回傳每個測試日一列的預測結果。
    test_start：只預測這天以後的日子（holdout 用：test_start = HOLDOUT_START、test_end = "9999"）。
    訓練資料不受影響，一樣是 date < T 的全部資料。
    """
    data = data.dropna(subset=[label]).sort_values("date").reset_index(drop=True)
    test_dates = data["date"].iloc[min_train:]
    test_dates = test_dates[test_dates < test_end]
    if test_start is not None:
        test_dates = test_dates[test_dates >= test_start]
    test_dates = test_dates.tolist()

    rows, best, t0 = [], None, time.time()
    for i, T in enumerate(test_dates):
        train = data[data["date"] < T]
        test = data[data["date"] == T]
        if i % retune_every == 0:
            best = tune(train, label, feature_set, model_name, n_jobs=n_jobs)
        cols = feature_cols(feature_set, best["h"])
        clf, _ = make_model(model_name, n_jobs)
        model = make_pipeline(clf, uses_embeddings(feature_set)).set_params(**best["params"])
        model.fit(train[cols], train[label])
        prob = model.predict_proba(test[cols])[0, 1]
        rows.append({"date": T, "y": int(test[label].iloc[0]), "prob": prob, "pred": int(prob > 0.5),
                     "train_up_rate": train[label].mean(), "n_train": len(train),
                     "h": best["h"], "params": str(best["params"])})
        if verbose and (i + 1) % 100 == 0:
            print(f"  {i + 1:>5}/{len(test_dates)} 天，經過 {time.time() - t0:5.0f} 秒")
    return pd.DataFrame(rows)


# ── 評估 ─────────────────────────────────────────────
def evaluate(pred):
    """
    比較對象有兩個 baseline：
    - 事後多數類：測試期間「漲」和「不漲」哪一邊比較多，永遠猜那一邊的正確率（事後才知道，偏寬鬆）
    - 訓練窗多數類：每天猜「訓練資料裡比較多的那一邊」，這是當下真的做得到的 baseline
    二項檢定：如果模型其實沒有預測力（每天猜對的機率 = 事後多數類的正確率），猜對這麼多天的機率是多少。
    """
    y, p, yhat = pred["y"], pred["prob"], pred["pred"]
    n, correct = len(y), int((y == yhat).sum())
    base = max(y.mean(), 1 - y.mean())
    base_train = ((pred["train_up_rate"] > 0.5).astype(int) == y).mean()
    return {
        "天數": n,
        "正確率": correct / n,
        "事後多數類": base,
        "訓練窗多數類": base_train,
        "balanced_acc": balanced_accuracy_score(y, yhat),
        "AUC": roc_auc_score(y, p),
        "MCC": matthews_corrcoef(y, yhat),
        "猜漲比例": yhat.mean(),
        "p值(vs 事後多數類)": binomtest(correct, n, base, alternative="greater").pvalue,
    }
