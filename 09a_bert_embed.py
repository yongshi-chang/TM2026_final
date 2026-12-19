"""
09a：用 BERT 把每篇新聞（標題＋摘要）轉成一個向量。建議用有 NVIDIA GPU 的電腦執行（約 10 分鐘／模型）；只有 CPU 也能跑，但會慢很多。

用法：
    python 09a_bert_embed.py --model bert-base-chinese
    python 09a_bert_embed.py --model BAAI/bge-base-zh-v1.5
    python 09a_bert_embed.py --model bert-base-chinese --limit 2000   # 先試跑 2,000 篇，看速度

常用參數：
    --news      05 清理好的新聞（預設 data/processed/news_clean.csv.gz）
    --out-dir   向量存放位置（預設 data/vectors）
    --batch     一次丟幾篇進 GPU（預設 256；GPU 記憶體不夠時改小）

輸出（在 data/vectors/模型名稱/ 底下，每個模型約 320 MB）：
    chunk_00000.npy …   每 5,000 篇一個檔（float16）；中斷後重跑會跳過已存在的檔
    ids.csv             每一列向量對應的 newsId（順序和 chunk 檔一致）
    DONE                全部跑完才會出現的標記檔（09b 會檢查）

為什麼一篇只取一個向量？
BERT 會替每個字（token）各算一個 768 維向量。我們要的是「整篇」的向量，有兩種常見取法：
- mean pooling：把所有 token 的向量平均（bert-base-chinese 用這個）
- CLS pooling：取開頭特殊符號 [CLS] 的向量（bge 模型就是這樣訓練的，官方建議用這個，並把長度標準化成 1）
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK = 5000
ROOT = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--news", default=str(ROOT / "data" / "processed" / "news_clean.csv.gz"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "vectors"))
    ap.add_argument("--max-len", type=int, default=256)   # 標題＋摘要最長約 240 字，中文 BERT 一個字約一個 token
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 篇（試跑用，結果另存到 _test 資料夾）")
    ap.add_argument("--pooling", choices=["auto", "mean", "cls"], default="auto")
    return ap.parse_args()


def load_texts(path, limit=None):
    """
    每篇新聞的輸入文字 = 標題 ＋「。」＋ 摘要。約 18% 的新聞沒有摘要，改用內文前 150 字。
    只用標題＋摘要，是因為 BERT 一次最多只能讀 512 個 token，而摘要通常就是新聞的重點。
    """
    cols = ["newsId", "title", "summary", "content_text"]
    parts = []
    for ch in pd.read_csv(path, usecols=cols, chunksize=50000, nrows=limit):
        ch["summary"] = ch["summary"].fillna(ch["content_text"].fillna("").str[:150])
        parts.append(ch[["newsId", "title", "summary"]])
    return pd.concat(parts, ignore_index=True)


def main():
    args = parse_args()
    # 模型第一次執行時會自動從 Hugging Face 下載（約 400 MB），存在 Hugging Face 的預設快取資料夾
    import torch
    from transformers import AutoTokenizer, AutoModel

    pooling = args.pooling
    if pooling == "auto":
        pooling = "cls" if "bge" in args.model.lower() else "mean"

    name = args.model.replace("/", "__") + ("_test" if args.limit else "")
    out = Path(args.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    news = load_texts(args.news, args.limit)
    texts = (news["title"].fillna("") + "。" + news["summary"].fillna("")).tolist()
    news[["newsId"]].to_csv(out / "ids.csv", index=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"模型 {args.model}｜pooling = {pooling}｜裝置 {device}｜{len(texts):,} 篇｜輸出到 {out}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32     # GPU 上用半精度，速度快、佔記憶體少

    n_chunks = (len(texts) + CHUNK - 1) // CHUNK
    t0, done = time.time(), 0
    for c in range(n_chunks):
        path = out / f"chunk_{c:05d}.npy"
        if path.exists():
            continue
        lo, hi = c * CHUNK, min((c + 1) * CHUNK, len(texts))
        chunk = texts[lo:hi]
        order = np.argsort([len(t) for t in chunk])   # 長度相近的放同一批，減少補 0（padding），比較快
        vecs = np.zeros((len(chunk), model.config.hidden_size), dtype=np.float16)
        with torch.inference_mode(), torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
            for b in range(0, len(chunk), args.batch):
                idx = order[b:b + args.batch]
                enc = tok([chunk[i] for i in idx], padding=True, truncation=True,
                          max_length=args.max_len, return_tensors="pt").to(device)
                h = model(**enc).last_hidden_state                       # (批次, token 數, 768)
                if pooling == "cls":
                    v = h[:, 0]
                    v = torch.nn.functional.normalize(v.float(), dim=-1)
                else:
                    m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)    # 只平均真正的字，不含補的 0
                    v = (h * m).sum(1) / m.sum(1)
                vecs[idx] = v.float().cpu().numpy().astype(np.float16)
        tmp = path.with_name(path.stem + "_tmp.npy")
        np.save(tmp, vecs)
        os.replace(tmp, path)                                            # 寫完才改名：中斷不會留下壞掉的檔
        done += hi - lo
        el = time.time() - t0
        left = sum(1 for k in range(c + 1, n_chunks) if not (out / f"chunk_{k:05d}.npy").exists())
        print(f"[{c + 1}/{n_chunks}] {time.strftime('%H:%M')}  本次已完成 {done:,} 篇，"
              f"{done / el:,.0f} 篇/秒，預計還要 {left * CHUNK / (done / el) / 60:.1f} 分鐘", flush=True)

    # 不另外合併成一個大檔（那樣會多佔一倍空間），09b 直接依序讀 chunk 檔
    n = sum(len(np.load(out / f"chunk_{c:05d}.npy", mmap_mode="r")) for c in range(n_chunks))
    assert n == len(news)
    (out / "DONE").write_text(f"{n} 篇 × {model.config.hidden_size} 維\n")
    print(f"完成：{out}（{n_chunks} 個 chunk 檔，共 {n:,} 篇），共 {(time.time() - t0) / 60:.1f} 分鐘", flush=True)


if __name__ == "__main__":
    main()
