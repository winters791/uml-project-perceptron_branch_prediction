"""Parse CBP2025 (AArch64) instruction traces into per-conditional-branch arrays.

Record layout (little-endian), see execution-plan.md step 3:
    pc(8) type(1)
    [load/store: addr(8) size(1) base_update(1)]  [store: reg_offset(1)]
    [any branch: taken(1) [target(8) if taken]]
    n_in(1) in_regs(n_in)  n_out(1) out_regs(n_out)
    one value per out reg: 16 bytes if reg id in 32..63 else 8 bytes

Only conditional branches (type 3) are saved.
"""
import argparse
import gzip
import os
import sys

import numpy as np
from numba import njit

CHUNK = 32 * 1024 * 1024
T_LOAD, T_STORE, T_COND = 1, 2, 3


@njit(cache=True)
def _parse_chunk(buf, n, max_instr, pc_out, taken_out, idx_out, base_idx):
    """Parse whole records from buf[:n]. Returns (pos, n_instr, n_branches).

    Stops at the first incomplete record (pos then points at its start) or after
    max_instr records.
    """
    pos = 0
    n_instr = 0
    n_br = 0
    while pos < n and n_instr < max_instr:
        p = pos
        if p + 9 > n:
            break
        pc = np.uint64(0)
        for k in range(8):
            pc |= np.uint64(buf[p + k]) << np.uint64(8 * k)
        t = buf[p + 8]
        p += 9
        if t == 1 or t == 2:
            p += 10
            if t == 2:
                p += 1
        taken = 0
        if t == 3 or t == 4 or t == 5 or t == 9 or t == 10 or t == 11:
            if p + 1 > n:
                break
            taken = buf[p]
            p += 1
            if taken == 1:
                p += 8
        if p + 1 > n:
            break
        n_in = np.int64(buf[p])
        p += 1 + n_in
        if p + 1 > n:
            break
        n_out = np.int64(buf[p])
        p += 1
        if p + n_out > n:
            break
        vals = 0
        for k in range(n_out):
            r = buf[p + k]
            if r >= 32 and r <= 63:
                vals += 16
            else:
                vals += 8
        p += n_out + vals
        if p > n:
            break
        if t == 3:
            pc_out[n_br] = pc
            taken_out[n_br] = taken
            idx_out[n_br] = base_idx + n_instr
            n_br += 1
        n_instr += 1
        pos = p
    return pos, n_instr, n_br


def parse_trace(path, max_instr=20_000_000):
    """Return dict(pc, taken, instr_idx, n_instr, hit_eof)."""
    pcs, takens, idxs = [], [], []
    total = 0
    tail = b""
    hit_eof = False
    with gzip.open(path, "rb") as f:
        while total < max_instr:
            data = f.read(CHUNK)
            if not data:
                hit_eof = True
            buf = np.frombuffer(tail + data, dtype=np.uint8)
            cap = len(buf) // 12 + 1  # we store only cond. branches; the shortest one is 12 bytes (pc 8, type 1, taken 1, n_in 1, n_out 1)
            pc_o = np.empty(cap, np.uint64)
            tk_o = np.empty(cap, np.uint8)
            ix_o = np.empty(cap, np.uint64)
            pos, ni, nb = _parse_chunk(buf, len(buf), max_instr - total, pc_o, tk_o, ix_o, np.uint64(total))
            pcs.append(pc_o[:nb].copy())
            takens.append(tk_o[:nb].copy())
            idxs.append(ix_o[:nb].copy())
            total += ni
            tail = bytes(buf[pos:])
            if hit_eof:
                if tail:
                    raise ValueError(f"{path}: {len(tail)} trailing bytes do not form a record (misaligned parse?)")
                break
    return dict(
        pc=np.concatenate(pcs),
        taken=np.concatenate(takens),
        instr_idx=np.concatenate(idxs),
        n_instr=np.int64(total),
        hit_eof=np.bool_(hit_eof),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("traces", nargs="+", help=".gz trace files")
    ap.add_argument("-o", "--outdir", default="data/parsed")
    ap.add_argument("--max-instr", type=int, default=20_000_000)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for path in a.traces:
        name = os.path.basename(path)
        for suf in (".gz",):
            if name.endswith(suf):
                name = name[: -len(suf)]
        r = parse_trace(path, a.max_instr)
        out = os.path.join(a.outdir, name + ".npz")
        np.savez_compressed(out, **r)
        print(
            f"{name}: instr={int(r['n_instr']):,} eof={bool(r['hit_eof'])} "
            f"cond_br={len(r['pc']):,} static={len(np.unique(r['pc'])):,} "
            f"taken={r['taken'].mean() * 100:.1f}% -> {out}"
        )


if __name__ == "__main__":
    sys.exit(main())
