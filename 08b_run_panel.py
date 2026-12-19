"""
08b：個股層級的 walk-forward，一次跑完所有組合（2 種標籤 × 模型 × 4 組特徵）。
用法和 07c_run_all.py 一樣（在 TextMining2026 資料夾的終端機執行）：
    python 08b_run_panel.py                         # 預設只跑 logit、nb（每組數分鐘）
    python 08b_run_panel.py --models xgb rf         # 樹模型，個股層級資料大，每組可能要數小時
    python 08b_run_panel.py --jobs 4 --labels y_ex  # 只用 4 個核心、只跑超額報酬標籤
可以隨時中斷，已完成的組合會自動跳過。

SVC 不放在個股層級：訓練資料約 6 萬列，SVC 的計算量大約跟資料筆數的平方成正比，每天重訓會跑好幾天。
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(v, "1")

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import config
import panel_utils as pu

LABELS = ["y_ex", "y_up"]
MODELS = ["logit", "nb", "xgb", "rf", "mlp"]
FEATURE_SETS = list(pu.FEATURE_SETS)
OUT_DIR = config.ROOT / "results" / "panel"


def out_path(label, model, fs):
    return OUT_DIR / f"A_{label}_{model}_{fs.replace('+', '_')}.csv.gz"


def run_one(label, model, fs):
    t = time.time()
    panel = pd.read_csv(config.DATA_PROCESSED / "panel_A.csv.gz", dtype={"code": str})
    pred = pu.walk_forward_panel(panel, label, fs, model, verbose=False, n_jobs=1)
    path = out_path(label, model, fs)
    tmp = path.with_name(path.name + ".tmp")
    pred.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, path)
    return path.name, (time.time() - t) / 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--models", nargs="+", default=["logit", "nb"], choices=MODELS)
    ap.add_argument("--labels", nargs="+", default=LABELS, choices=LABELS)
    ap.add_argument("--feature-sets", nargs="+", default=FEATURE_SETS, choices=FEATURE_SETS)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(lb, m, fs) for m in args.models for lb in args.labels for fs in args.feature_sets]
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
