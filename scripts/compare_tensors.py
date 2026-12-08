#!/usr/bin/env python3
"""Zero-dependency binary tensor oracle comparator for custom kernel and bare-metal engine verification.

Compares a golden reference binary tensor dump against a candidate dump (f32, f16, or bf16),
checking NaN/Inf, max/mean abs error, RMSE, relative L2, cosine similarity, and optional top-k match.
Exits 0 on PASS, 1 on FAIL.
"""
import argparse
import array
import heapq
import json
import math
import struct
import sys
from pathlib import Path


def read_floats(path: Path, dtype: str, chunk_elems: int = 65536):
    raw_size = path.stat().st_size
    elem_size = 4 if dtype == "f32" else 2
    if raw_size % elem_size != 0:
        raise ValueError(f"{path} size ({raw_size}) is not a multiple of {elem_size} bytes for {dtype}")
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_elems * elem_size)
            if not buf:
                break
            if dtype == "f32":
                arr = array.array("f")
                arr.frombytes(buf)
                if sys.byteorder != "little":
                    arr.byteswap()
                yield arr
            elif dtype == "f16":
                n = len(buf) // 2
                yield struct.unpack(f"<{n}e", buf)
            elif dtype == "bf16":
                n = len(buf) // 2
                u16 = struct.unpack(f"<{n}H", buf)
                # Convert bf16 to f32 by shifting left 16 bits
                u32 = struct.pack(f"<{n}I", *(x << 16 for x in u16))
                arr = array.array("f")
                arr.frombytes(u32)
                if sys.byteorder != "little":
                    arr.byteswap()
                yield arr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("golden", type=Path, help="Golden reference binary tensor dump")
    p.add_argument("candidate", type=Path, help="Candidate engine binary tensor dump")
    p.add_argument("--dtype", choices=("f32", "f16", "bf16"), default="f32")
    p.add_argument("--candidate-dtype", choices=("f32", "f16", "bf16"), default=None,
                   help="Optional distinct dtype for candidate dump")
    p.add_argument("--max-abs", type=float, default=None, help="Fail if max_abs_err exceeds threshold")
    p.add_argument("--min-cos", type=float, default=None, help="Fail if cosine_sim is below threshold")
    p.add_argument("--max-rel-l2", type=float, default=None, help="Fail if rel_l2_err exceeds threshold")
    p.add_argument("--topk", type=int, default=0, help="Compare top-K indices/values (useful for logits)")
    p.add_argument("--require-top1", action="store_true", help="Fail if argmax differs (implies --topk >= 1)")
    a = p.parse_args()

    cdtype = a.candidate_dtype or a.dtype
    topk = max(a.topk, 1 if a.require_top1 else 0)

    g_size = a.golden.stat().st_size // (4 if a.dtype == "f32" else 2)
    c_size = a.candidate.stat().st_size // (4 if cdtype == "f32" else 2)
    if g_size != c_size:
        print(json.dumps({"passed": False, "error": f"Element count mismatch: golden={g_size}, candidate={c_size}"}, indent=2))
        return 1
    if g_size == 0:
        print(json.dumps({"passed": False, "error": "Empty tensor"}, indent=2))
        return 1

    max_abs = 0.0
    max_abs_idx = -1
    sum_abs = 0.0
    sum_sq_diff = 0.0
    dot = 0.0
    norm_g = 0.0
    norm_c = 0.0
    g_nonfinite = 0
    c_nonfinite = 0

    g_top = []
    c_top = []
    idx = 0

    for g_chunk, c_chunk in zip(read_floats(a.golden, a.dtype), read_floats(a.candidate, cdtype)):
        for gv, cv in zip(g_chunk, c_chunk):
            if not math.isfinite(gv):
                g_nonfinite += 1
            if not math.isfinite(cv):
                c_nonfinite += 1
            if math.isfinite(gv) and math.isfinite(cv):
                d = abs(gv - cv)
                if d > max_abs:
                    max_abs = d
                    max_abs_idx = idx
                sum_abs += d
                sum_sq_diff += d * d
                dot += gv * cv
                norm_g += gv * gv
                norm_c += cv * cv
            if topk > 0:
                if math.isfinite(gv):
                    if len(g_top) < topk:
                        heapq.heappush(g_top, (gv, idx))
                    elif gv > g_top[0][0]:
                        heapq.heapreplace(g_top, (gv, idx))
                if math.isfinite(cv):
                    if len(c_top) < topk:
                        heapq.heappush(c_top, (cv, idx))
                    elif cv > c_top[0][0]:
                        heapq.heapreplace(c_top, (cv, idx))
            idx += 1

    finite_count = idx - max(g_nonfinite, c_nonfinite)
    mean_abs = sum_abs / finite_count if finite_count > 0 else float("inf")
    rmse = math.sqrt(sum_sq_diff / finite_count) if finite_count > 0 else float("inf")
    denom = math.sqrt(norm_g) * math.sqrt(norm_c)
    cos_sim = (dot / denom) if denom > 0 else (1.0 if norm_g == 0 and norm_c == 0 else 0.0)
    rel_l2 = (math.sqrt(sum_sq_diff) / math.sqrt(norm_g)) if norm_g > 0 else math.sqrt(sum_sq_diff)

    reasons = []
    if c_nonfinite > 0:
        reasons.append(f"candidate has {c_nonfinite} NaN/Inf values")
    if g_nonfinite > 0:
        reasons.append(f"golden has {g_nonfinite} NaN/Inf values")
    if a.max_abs is not None and max_abs > a.max_abs:
        reasons.append(f"max_abs_err {max_abs:.6g} > {a.max_abs:.6g}")
    if a.min_cos is not None and cos_sim < a.min_cos:
        reasons.append(f"cosine_sim {cos_sim:.8f} < {a.min_cos:.8f}")
    if a.max_rel_l2 is not None and rel_l2 > a.max_rel_l2:
        reasons.append(f"rel_l2_err {rel_l2:.6g} > {a.max_rel_l2:.6g}")

    topk_info = None
    if topk > 0:
        g_sorted = sorted(g_top, reverse=True)
        c_sorted = sorted(c_top, reverse=True)
        g_ids = [i for _, i in g_sorted]
        c_ids = [i for _, i in c_sorted]
        top1_match = bool(g_ids and c_ids and g_ids[0] == c_ids[0])
        overlap = len(set(g_ids) & set(c_ids))
        topk_info = {
            "k": topk,
            "top1_match": top1_match,
            "topk_overlap": overlap,
            "golden_topk": [{"idx": i, "val": round(v, 6)} for v, i in g_sorted],
            "candidate_topk": [{"idx": i, "val": round(v, 6)} for v, i in c_sorted],
        }
        if a.require_top1 and not top1_match:
            reasons.append(f"top1 mismatch: golden={g_ids[0] if g_ids else None}, candidate={c_ids[0] if c_ids else None}")

    passed = len(reasons) == 0
    out = {
        "passed": passed,
        "elements": idx,
        "golden_nonfinite": g_nonfinite,
        "candidate_nonfinite": c_nonfinite,
        "max_abs_err": max_abs,
        "max_abs_idx": max_abs_idx,
        "mean_abs_err": mean_abs,
        "rmse": rmse,
        "rel_l2_err": rel_l2,
        "cosine_sim": cos_sim,
        "topk": topk_info,
        "failures": reasons,
    }
    print(json.dumps(out, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
