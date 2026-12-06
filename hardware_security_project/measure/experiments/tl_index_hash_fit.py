"""Fit the hidden L3 set-index bit from tl_index_hash.npz: for every XOR mask over the PA bits that vary,
split each trial's lines into two sets and count gone lines that sit in a set of <= 12 lines
(impossible for the true mask, apart from noise). Masks constant within a trial (bit 17 and the slice
hash, since all lines share a slice) are skipped. Prints the best masks.

    python tl_index_hash_fit.py [tl_index_hash.npz]
"""
import sys

import numpy as np


def main():
    d = np.load(sys.argv[1] if len(sys.argv) > 1 else "tl_index_hash.npz")
    pa, gone = d["pa"].astype(np.uint64), d["gone"]
    bits = [b for b in range(17, 40) if len(np.unique((pa >> np.uint64(b)) & np.uint64(1))) > 1]
    B = np.stack([((pa >> np.uint64(b)) & np.uint64(1)).astype(np.uint8) for b in bits], -1)   # trials, K, nb
    print(f"{len(pa)} trials, mean gone {gone.sum(1).mean():.2f}; bits varying: {bits}")
    res = []
    for m in range(1, 1 << len(bits)):
        sel = np.array([(m >> j) & 1 for j in range(len(bits))], dtype=np.uint8)
        h = (B @ sel) & 1                                           # trials, K
        n1 = h.sum(1, keepdims=True); size = np.where(h == 1, n1, h.shape[1] - n1)
        if np.minimum(n1, h.shape[1] - n1).mean() < 8:              # constant within trials (bit 17, slice-hash masks)
            continue
        bad = (gone & (size <= 12)).sum()
        good = (gone & (size > 12)).sum()
        res.append((bad, -good, m))
    res.sort()
    for bad, ng, m in res[:8]:
        print(f"mask bits {[bits[j] for j in range(len(bits)) if (m >> j) & 1]}: gone in sets <=12 lines {bad}, in sets >12 {-ng}")


if __name__ == "__main__":
    main()
