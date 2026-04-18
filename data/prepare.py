"""Download Tiny Shakespeare and produce data/train.npy and data/val.npy."""
import os
import sys
import pickle
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nano_llm.tokenizer import CharTokenizer

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = os.path.dirname(__file__)


def main():
    txt_path = os.path.join(DATA_DIR, "input.txt")
    if not os.path.exists(txt_path):
        import urllib.request
        print(f"Downloading Tiny Shakespeare → {txt_path}")
        urllib.request.urlretrieve(URL, txt_path)

    with open(txt_path, "r") as f:
        text = f.read()

    print(f"Dataset: {len(text):,} characters")

    tok = CharTokenizer(text)
    print(f"Vocab size: {tok.vocab_size}")

    ids = np.array(tok.encode(text), dtype=np.uint16)
    n = int(0.9 * len(ids))
    train_ids, val_ids = ids[:n], ids[n:]

    np.save(os.path.join(DATA_DIR, "train.npy"), train_ids)
    np.save(os.path.join(DATA_DIR, "val.npy"), val_ids)

    with open(os.path.join(DATA_DIR, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tok, f)

    print(f"train: {len(train_ids):,}  val: {len(val_ids):,}")
    print("Saved train.npy, val.npy, tokenizer.pkl")


if __name__ == "__main__":
    main()
