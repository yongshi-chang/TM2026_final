"""
06a、06b 共用的函式：讀字典、切句子、字典比對。

為什麼要獨立成一個檔案？
06a（檢查字典與制式文字）和 06b（正式計算情緒分數）必須用「完全一樣」的規則讀字典、切句子、比對詞，
否則 06a 檢查出來要刪的句子，06b 可能因為切法不同而對不上。把共用的函式放在同一個檔案，兩邊都 import，
就保證規則只有一份（這個原則叫做 DRY：Don't Repeat Yourself）。
"""
import re
import pandas as pd


# ── 讀字典 ────────────────────────────────────────────────

def load_huang(path):
    """
    讀黃裕烈台灣財經情緒字典（Excel）。
    正面詞 = Positive ＋ Negation of a Negative（否定一個負面詞，例如「未違反」）
    負面詞 = Negative ＋ Negation of a Positive（否定一個正面詞，例如「未改善」）
    同時列在正面與負面的詞（方向矛盾）兩邊都拿掉，另外回傳。
    """
    x = pd.read_excel(path, sheet_name=None)            # 一次讀進所有工作表：{工作表名稱: DataFrame}
    col = lambda sheet: set(x[sheet]["word"].astype(str).str.strip())
    pos, neg = col("Positive"), col("Negative")
    conflict = pos & neg                                 # 交集：兩邊都有的詞
    pos = (pos - conflict) | col("Negation of a Negative")
    neg = (neg - conflict) | col("Negation of a Positive")
    return pos, neg, conflict


def read_big5_lines(path):
    """NTUSD 的 txt 是舊式 Big5 編碼，用 cp950（微軟版 Big5，收錄字較多）解碼，一行一個詞。"""
    return {line.strip() for line in path.read_bytes().decode("cp950").splitlines() if line.strip()}


def load_ntusd(folder):
    pos = read_big5_lines(next(folder.glob("正面*.txt")))
    neg = read_big5_lines(next(folder.glob("負面*.txt")))
    conflict = pos & neg
    return pos - conflict, neg - conflict, conflict


def load_dictionaries(dict_dir, apply_review=True):
    """
    讀兩本字典；apply_review=True 時，拿掉 dictionary_review.csv 中「結果 = 刪除」的詞。
    回傳 {"黃裕烈": {"pos": set, "neg": set, "conflict": set}, "NTUSD": {...}}
    """
    dicts = {}
    for name, (pos, neg, conflict) in {
        "黃裕烈": load_huang(dict_dir / "huang2025" / "RemiDictionary.xlsx"),
        "NTUSD": load_ntusd(dict_dir / "ntusd"),
    }.items():
        dicts[name] = {"pos": pos, "neg": neg, "conflict": conflict}
    if apply_review:
        review = pd.read_csv(dict_dir / "dictionary_review.csv")
        for name, d in dicts.items():
            drop = set(review.loc[(review["字典"] == name) & (review["結果"] == "刪除"), "詞"])
            d["pos"] = d["pos"] - drop
            d["neg"] = d["neg"] - drop
    return dicts


# ── 切句子 ────────────────────────────────────────────────

SENTENCE_SPLIT = re.compile(r"[。！？!?\n]")    # 用句號、驚嘆號、問號（全形與半形）和換行切句
MIN_SENTENCE_LEN = 10                           # 制式文字檢查只看 10 個字以上的句子，太短的句子（例如「台股收盤」）很容易自然重複


def split_sentences(text):
    """把一篇文章切成句子，去掉頭尾空白，空句子不要。"""
    return [s.strip() for s in SENTENCE_SPLIT.split(str(text)) if s.strip()]


def remove_sentences(text, drop_set):
    """刪掉 drop_set 裡的句子，剩下的句子用「。」接回去（句號不在任何情緒詞裡，不影響比對）。"""
    return "。".join(s for s in split_sentences(text) if s not in drop_set)


# ── 字典比對 ──────────────────────────────────────────────

def make_matcher(pos, neg):
    """
    回傳一個比對函式 match(text) → (正面詞數, 負面詞數, 命中清單)。
    規則：所有詞由長到短比對，比對到就換成 □ 遮掉（□ 的個數 = 詞長，字串長度不變），
    所以「虧損」先被比對並遮掉後，裡面的「虧」不會再被算一次；「未違反」也不會再被算成「違反」。
    一樣長的詞依字典順序比對，確保每次執行結果完全相同。

    加速方法：字典有 7,000～20,000 個詞，但一篇文章通常只出現其中幾十個。
    所以先把文章裡「所有長度跟字典詞一樣的片段」切出來，和字典取交集，
    只對真的出現的詞做「由長到短、遮掉」的比對。結果和逐詞檢查完全相同，但快 2～4 倍。
    """
    sign = {w: -1 for w in neg}
    sign.update({w: 1 for w in pos})                     # 同一個詞若同時在正負面，以正面為準（目前兩本字典都沒有這種詞）
    order = sorted(sign, key=lambda w: (-len(w), w))     # 先比長度（長的在前），一樣長再依字典順序
    rank = {w: i for i, w in enumerate(order)}
    keys = frozenset(sign)
    lengths = sorted({len(w) for w in keys})

    def match(text):
        t = str(text)
        n = len(t)
        found = {t[i:i + L] for L in lengths for i in range(n - L + 1)} & keys   # 文章裡出現過的字典詞
        n_pos = n_neg = 0
        hits = []
        for w in sorted(found, key=rank.__getitem__):    # 由長到短
            if w in t:                                   # 可能已經被更長的詞遮掉了
                k = t.count(w)
                if sign[w] > 0:
                    n_pos += k
                else:
                    n_neg += k
                hits.append((w, sign[w], k))
                t = t.replace(w, "□" * len(w))
        return n_pos, n_neg, hits

    return match
