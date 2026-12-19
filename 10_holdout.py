"""
10：最終流程，在 holdout（2026-06-01 以後，約 120 個交易日）上跑一次。

設計（決策紀錄 D25，執行前就決定好）：
- 3 種設定（A、overnight、C）都跑同一組模型與特徵
- 主要結果（放進報告）：price × {RF, MLP}、huang+price × {RF, MLP}、ntusd+price × {RF, MLP}、bge+price × MLP
- 輔助結果（自己參考，先不放報告）：huang × {RF, MLP}、ntusd × {RF, MLP}、bge × MLP
- 主要檢定：設定 A 的 huang+price × MLP vs price × MLP

walk-forward 規則和 07c 完全相同，只差在「只預測 holdout 的日子」：
每個 holdout 日 T 都用 date < T 的全部資料（含驗證期）重新訓練，每 20 天重新調參。

用法（在 TextMining2026 資料夾）：
    python 10_holdout.py --jobs 6
需要的檔案：model_data_A.csv、model_data_C.csv、bert_daily_bge_A.csv.gz、bert_daily_bge_C.csv.gz
已完成的組合會自動跳過。
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(v, "1")

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import config
import model_utils as mu

SETTINGS = {"A": ("A", "y_up"), "overnight": ("A", "y_up_overnight"), "C": ("C", "y_up_intraday")}
MAIN = [("price", "rf"), ("price", "mlp"),
        ("huang+price", "rf"), ("huang+price", "mlp"),
        ("ntusd+price", "rf"), ("ntusd+price", "mlp"),
        ("bge+price", "mlp")]
AUX = [("huang", "rf"), ("huang", "mlp"), ("ntusd", "rf"), ("ntusd", "mlp"), ("bge", "mlp")]
OUT_DIR = config.ROOT / "results" / "holdout"


def out_path(data_name, label, model, fs):
    return OUT_DIR / f"{data_name}_{label}_{model}_{fs.replace('+', '_')}.csv"


def run_one(data_name, label, model, fs):
    t = time.time()
    data = mu.load_model_data(data_name, fs)
    pred = mu.walk_forward(data, label, fs, model, verbose=False, n_jobs=1,
                           test_start=mu.HOLDOUT_START, test_end="9999-12-31")
    path = out_path(data_name, label, model, fs)
    tmp = path.with_suffix(".tmp")
    pred.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path.name, (time.time() - t) / 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--only-main", action="store_true", help="只跑主要結果的 21 組")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    combos = MAIN + ([] if args.only_main else AUX)
    tasks = [(*SETTINGS[s], m, fs) for (fs, m) in combos for s in SETTINGS]
    todo = [t for t in tasks if not out_path(*t).exists()]
    print(f"共 {len(tasks)} 組，已完成 {len(tasks) - len(todo)} 組，這次要跑 {len(todo)} 組，同時跑 {args.jobs} 組", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futures = {ex.submit(run_one, *t): t for t in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                name, minutes = fut.result()
                print(f"[{i:>2}/{len(todo)}] {time.strftime('%H:%M')}  {name}（{minutes:.1f} 分鐘）", flush=True)
            except Exception as e:
                print(f"[{i:>2}/{len(todo)}] 失敗：{futures[fut]}：{e!r}", flush=True)
    print(f"全部完成，共 {(time.time() - t0) / 60:.0f} 分鐘")


if __name__ == "__main__":
    main()
