"""
07c：一次跑完所有 walk-forward 組合（3 種設定 × 5 種模型 × 4 組特徵 = 60 組）。

為什麼是 .py 而不是 notebook？
全部跑完要好幾個小時（主要是隨機森林和 SVC），適合在終端機長時間執行；
notebook 一旦關掉或斷線就會中斷。跑完的結果再用 07c_compare.ipynb 讀進來比較。

用法（在 TextMining2026 資料夾的終端機執行）：
    python 07c_run_all.py                       # 用全部 CPU 核心
    python 07c_run_all.py --jobs 4              # 只用 4 個核心（想同時用電腦做別的事時）
    python 07c_run_all.py --models logit nb xgb # 只跑部分模型
    python 07c_run_all.py --settings A          # 只跑部分設定

可以隨時中斷（Ctrl+C）：已經跑完的組合會存成檔案，重新執行時自動跳過，從沒跑完的地方繼續。
"""
import os
# 每個組合只用一個核心，改成「很多組合同時跑」。要在 import numpy、sklearn 之前設定才有效。
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(v, "1")

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import config
import model_utils as mu

# 設定名稱 → (用哪個 model_data 檔, 標籤欄)
SETTINGS = {"A": ("A", "y_up"), "overnight": ("A", "y_up_overnight"), "C": ("C", "y_up_intraday")}
MODELS = ["logit", "nb", "xgb", "svc", "rf", "mlp"]   # 快的放前面，比較早有結果可以看
FEATURE_SETS = ["price", "huang", "ntusd", "huang+price"]
EMB_SETS = ["bert", "bert+price", "bge", "bge+price"]   # 需要先跑 09b；不在預設清單裡，要用 --feature-sets 指定
EXTRA_SETS = ["ntusd+price"]                             # 最終流程（10）用到的組合，驗證期也要有一份才能對照
OUT_DIR = config.ROOT / "results" / "walkforward"


def out_path(data_name, label, model, fs):
    """檔名規則和 07b 相同，所以 07b 跑過的 A × logit 會直接沿用。"""
    return OUT_DIR / f"{data_name}_{label}_{model}_{fs.replace('+', '_')}.csv"


def run_one(data_name, label, model, fs):
    t = time.time()
    data = mu.load_model_data(data_name, fs)
    pred = mu.walk_forward(data, label, fs, model, verbose=False, n_jobs=1)
    path = out_path(data_name, label, model, fs)
    tmp = path.with_suffix(".tmp")
    pred.to_csv(tmp, index=False)
    os.replace(tmp, path)        # 先寫暫存檔再改名：中途被中斷不會留下只寫一半的結果檔
    return path.name, (time.time() - t) / 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="同時跑幾組（預設 = CPU 核心數）")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--feature-sets", nargs="+", default=FEATURE_SETS, choices=FEATURE_SETS + EMB_SETS + EXTRA_SETS)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(*SETTINGS[s], m, fs) for m in args.models for s in args.settings for fs in args.feature_sets]
    todo = [t for t in tasks if not out_path(*t).exists()]
    print(f"共 {len(tasks)} 組，已完成 {len(tasks) - len(todo)} 組，這次要跑 {len(todo)} 組，同時跑 {args.jobs} 組")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futures = {ex.submit(run_one, *t): t for t in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                name, minutes = fut.result()
                print(f"[{i:>2}/{len(todo)}] {time.strftime('%H:%M')}  {name}（{minutes:.1f} 分鐘）", flush=True)
            except Exception as e:                       # 一組出錯不影響其他組
                print(f"[{i:>2}/{len(todo)}] 失敗：{futures[fut]}：{e!r}", flush=True)
    print(f"全部完成，共 {(time.time() - t0) / 60:.0f} 分鐘")


if __name__ == "__main__":       # Windows 開新的 process 時會重新 import 這個檔案，一定要有這行，否則會無限開 process
    main()
