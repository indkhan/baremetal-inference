#!/usr/bin/env python3
"""Binary / NumPy (.npy) tensor oracle comparator for custom kernel and bare-metal engine verification.

Supports raw binary dumps (f32, f16, bf16, i32, i64) and standard .npy files (zero third-party dependencies,
with an automatic numpy fast path when installed).
Enforces strict default numerical thresholds unless explicit thresholds or `--no-thresholds` are given.
Exits 0 on PASS, 1 on FAIL.
"""
import argparse
import array
import ast
import heapq
import json
import math
import struct
import sys
from pathlib import Path

try:
    import numpy as _np  # optional fast path
except Exception:
    _np = None

DEFAULT_THRESHOLDS = {
    "f32": (1e-3, 0.9999),
    "f16": (1e-2, 0.999),
    "bf16": (2e-2, 0.998),
    "i32": (0.0, 1.0),
    "i64": (0.0, 1.0),
}

NPY_DESCR_MAP = {
    "<f4": "f32", "|f4": "f32",
    "<f2": "f16", "|f2": "f16",
    "<i4": "i32", "|i4": "i32",
    "<i8": "i64", "|i8": "i64",
}


def inspect_file_header(path: Path, fallback_dtype: str):
    """Return (dtype, data_offset_bytes, shape_or_None). Parses .npy headers without requiring numpy."""
    with path.open("rb") as f:
        magic = f.read(6)
        if magic == b"\x93NUMPY":
            major, minor = struct.unpack("<BB", f.read(2))
            hdr_len = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
            hdr_text = f.read(hdr_len).decode("latin1")
            hdr = ast.literal_eval(hdr_text)
            if hdr.get("fortran_order"):
                raise ValueError(f"{path}: Fortran-ordered .npy arrays are not supported")
            descr = hdr.get("descr")
            dtype = NPY_DESCR_MAP.get(descr)
            if not dtype:
                raise ValueError(f"{path}: unsupported .npy dtype {descr!r}")
            return dtype, f.tell(), tuple(hdr.get("shape", ()))
    return fallback_dtype, 0, None


def elem_size_of(dtype: str) -> int:
    return {"f32": 4, "f16": 2, "bf16": 2, "i32": 4, "i64": 8}[dtype]


def read_values(path: Path, dtype: str, offset: int = 0, chunk_elems: int = 65536):
    es = elem_size_of(dtype)
    raw_size = path.stat().st_size - offset
    if raw_size < 0 or raw_size % es != 0:
        raise ValueError(f"{path} payload ({raw_size} B) is not a multiple of {es} bytes for {dtype}")
    with path.open("rb") as f:
        f.seek(offset)
        while True:
            buf = f.read(chunk_elems * es)
            if not buf:
                break
            n = len(buf) // es
            if dtype == "f32":
                arr = array.array("f")
                arr.frombytes(buf)
                if sys.byteorder != "little":
                    arr.byteswap()
                yield arr
            elif dtype == "f16":
                yield struct.unpack(f"<{n}e", buf)
            elif dtype == "bf16":
                u16 = struct.unpack(f"<{n}H", buf)
                u32 = struct.pack(f"<{n}I", *(x << 16 for x in u16))
                arr = array.array("f")
                arr.frombytes(u32)
                if sys.byteorder != "little":
                    arr.byteswap()
                yield arr
            elif dtype == "i32":
                yield struct.unpack(f"<{n}i", buf)
            elif dtype == "i64":
                yield struct.unpack(f"<{n}q", buf)


def load_numpy_f64(path: Path, dtype: str, offset: int):
    if _np is None or dtype == "bf16":
        return None
    np_dt = {"f32": _np.float32, "f16": _np.float16, "i32": _np.int32, "i64": _np.int64}[dtype]
    return _np.fromfile(path, dtype=np_dt, offset=offset).astype(_np.float64)


def compare_pair(golden: Path, candidate: Path, dtype: str, cdtype: str | None,
                 max_abs_thr, min_cos_thr, max_rel_l2_thr, no_thresholds: bool,
                 topk: int, require_top1: bool, rows: int | None):
    gdtype, goff, gshape = inspect_file_header(golden, dtype)
    cdtype_eff, coff, cshape = inspect_file_header(candidate, cdtype or gdtype)
    topk = max(topk, 1 if require_top1 else 0)

    default_used = False
    if not no_thresholds and max_abs_thr is None and min_cos_thr is None and max_rel_l2_thr is None:
        max_abs_thr, min_cos_thr = DEFAULT_THRESHOLDS[gdtype]
        default_used = True

    g_size = (golden.stat().st_size - goff) // elem_size_of(gdtype)
    c_size = (candidate.stat().st_size - coff) // elem_size_of(cdtype_eff)
    if g_size != c_size:
        return {"passed": False, "error": f"Element count mismatch: golden={g_size}, candidate={c_size}"}
    if g_size == 0:
        return {"passed": False, "error": "Empty tensor"}

    if rows is None and gshape and len(gshape) == 2 and gshape[0] > 1:
        rows = gshape[0]
    if rows is not None and (rows < 1 or g_size % rows != 0):
        return {"passed": False, "error": f"--rows {rows} does not evenly divide {g_size} elements"}

    # Fast numpy path when available (10-100x faster on >10M elements)
    g_arr = load_numpy_f64(golden, gdtype, goff)
    c_arr = load_numpy_f64(candidate, cdtype_eff, coff)
    g_nonfinite = c_nonfinite = matching_neginf = mismatch_nonfinite = 0

    if g_arr is not None and c_arr is not None:
        g_fin = _np.isfinite(g_arr)
        c_fin = _np.isfinite(c_arr)
        both_neginf = _np.isneginf(g_arr) & _np.isneginf(c_arr)
        matching_neginf = int(_np.sum(both_neginf))
        g_nonfinite = int(_np.sum(~g_fin & ~both_neginf))
        c_nonfinite = int(_np.sum(~c_fin & ~both_neginf))
        both_fin = g_fin & c_fin
        mismatch_nonfinite = int(_np.sum((g_fin != c_fin) & ~both_neginf))
        finite_pairs = int(_np.sum(both_fin))
        if finite_pairs > 0:
            diff = _np.abs(g_arr[both_fin] - c_arr[both_fin])
            max_abs = float(_np.max(diff))
            fin_indices = _np.flatnonzero(both_fin)
            max_abs_idx = int(fin_indices[int(_np.argmax(diff))])
            mean_abs = float(_np.mean(diff))
            sum_sq_diff = float(_np.sum(diff * diff))
            rmse = math.sqrt(sum_sq_diff / finite_pairs)
            gv_f, cv_f = g_arr[both_fin], c_arr[both_fin]
            dot = float(_np.dot(gv_f, cv_f))
            norm_g = float(_np.dot(gv_f, gv_f))
            norm_c = float(_np.dot(cv_f, cv_f))
        else:
            max_abs, max_abs_idx, mean_abs, rmse, sum_sq_diff, dot, norm_g, norm_c = 0.0, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        idx = g_size
    else:
        max_abs = 0.0
        max_abs_idx = -1
        sum_abs = sum_sq_diff = dot = norm_g = norm_c = 0.0
        finite_pairs = 0
        idx = 0
        for g_chunk, c_chunk in zip(read_values(golden, gdtype, goff), read_values(candidate, cdtype_eff, coff)):
            for gv, cv in zip(g_chunk, c_chunk):
                gvf, cvf = float(gv), float(cv)
                if math.isinf(gvf) and gvf < 0 and math.isinf(cvf) and cvf < 0:
                    matching_neginf += 1
                    idx += 1
                    continue
                gf, cf = math.isfinite(gvf), math.isfinite(cvf)
                if not gf:
                    g_nonfinite += 1
                if not cf:
                    c_nonfinite += 1
                if gf and cf:
                    finite_pairs += 1
                    d = abs(gvf - cvf)
                    if d > max_abs:
                        max_abs = d
                        max_abs_idx = idx
                    sum_abs += d
                    sum_sq_diff += d * d
                    dot += gvf * cvf
                    norm_g += gvf * gvf
                    norm_c += cvf * cvf
                else:
                    mismatch_nonfinite += 1
                idx += 1
        mean_abs = sum_abs / finite_pairs if finite_pairs > 0 else (0.0 if matching_neginf == idx else float("inf"))
        rmse = math.sqrt(sum_sq_diff / finite_pairs) if finite_pairs > 0 else (0.0 if matching_neginf == idx else float("inf"))

    denom = math.sqrt(norm_g) * math.sqrt(norm_c)
    cos_sim = (dot / denom) if denom > 0 else (1.0 if norm_g == 0 and norm_c == 0 else 0.0)
    rel_l2 = (math.sqrt(sum_sq_diff) / math.sqrt(norm_g)) if norm_g > 0 else math.sqrt(sum_sq_diff)

    reasons = []
    if c_nonfinite > 0:
        reasons.append(f"candidate has {c_nonfinite} unmatched NaN/Inf values")
    if g_nonfinite > 0:
        reasons.append(f"golden has {g_nonfinite} unmatched NaN/Inf values")
    if mismatch_nonfinite > 0:
        reasons.append(f"{mismatch_nonfinite} positions have finite vs non-finite mismatch")
    if max_abs_thr is not None and max_abs > max_abs_thr:
        reasons.append(f"max_abs_err {max_abs:.6g} > {max_abs_thr:.6g}")
    if min_cos_thr is not None and cos_sim < min_cos_thr:
        reasons.append(f"cosine_sim {cos_sim:.8f} < {min_cos_thr:.8f}")
    if max_rel_l2_thr is not None and rel_l2 > max_rel_l2_thr:
        reasons.append(f"rel_l2_err {rel_l2:.6g} > {max_rel_l2_thr:.6g}")

    topk_info = None
    if topk > 0:
        nrows = rows or 1
        cols = idx // nrows
        row_matches = 0
        first_mismatch = None
        sample_g = sample_c = None
        if g_arr is not None and c_arr is not None:
            gm = g_arr.reshape(nrows, cols)
            cm = c_arr.reshape(nrows, cols)
            for r in range(nrows):
                g_ids = list(_np.argsort(-_np.where(_np.isfinite(gm[r]), gm[r], -_np.inf))[:topk].astype(int))
                c_ids = list(_np.argsort(-_np.where(_np.isfinite(cm[r]), cm[r], -_np.inf))[:topk].astype(int))
                if r == 0:
                    sample_g = [{"idx": int(i), "val": round(float(gm[r, i]), 6)} for i in g_ids]
                    sample_c = [{"idx": int(i), "val": round(float(cm[r, i]), 6)} for i in c_ids]
                if g_ids[0] == c_ids[0]:
                    row_matches += 1
                elif first_mismatch is None:
                    first_mismatch = {"row": r, "golden_top1": int(g_ids[0]), "candidate_top1": int(c_ids[0])}
        else:
            # Pure-Python per-row streaming top-k
            g_flat = [float(v) for ch in read_values(golden, gdtype, goff) for v in ch]
            c_flat = [float(v) for ch in read_values(candidate, cdtype_eff, coff) for v in ch]
            for r in range(nrows):
                off = r * cols
                g_top = heapq.nlargest(topk, ((g_flat[off + j], j) for j in range(cols) if math.isfinite(g_flat[off + j])))
                c_top = heapq.nlargest(topk, ((c_flat[off + j], j) for j in range(cols) if math.isfinite(c_flat[off + j])))
                if r == 0:
                    sample_g = [{"idx": i, "val": round(v, 6)} for v, i in g_top]
                    sample_c = [{"idx": i, "val": round(v, 6)} for v, i in c_top]
                if g_top and c_top and g_top[0][1] == c_top[0][1]:
                    row_matches += 1
                elif first_mismatch is None:
                    first_mismatch = {"row": r, "golden_top1": g_top[0][1] if g_top else None, "candidate_top1": c_top[0][1] if c_top else None}

        top1_match = row_matches == nrows
        topk_info = {
            "k": topk,
            "rows": nrows,
            "top1_matches": row_matches,
            "top1_match": top1_match,
            "first_mismatch": first_mismatch,
            "row0_golden_topk": sample_g,
            "row0_candidate_topk": sample_c,
        }
        if require_top1 and not top1_match:
            reasons.append(f"top1 mismatch on {nrows - row_matches}/{nrows} rows (first: {first_mismatch})")

    return {
        "passed": len(reasons) == 0,
        "dtype": gdtype,
        "candidate_dtype": cdtype_eff,
        "elements": idx,
        "finite_pairs": finite_pairs,
        "matching_neginf_mask": matching_neginf,
        "golden_nonfinite": g_nonfinite,
        "candidate_nonfinite": c_nonfinite,
        "max_abs_err": max_abs,
        "max_abs_idx": max_abs_idx,
        "mean_abs_err": mean_abs,
        "rmse": rmse,
        "rel_l2_err": rel_l2,
        "cosine_sim": cos_sim,
        "default_thresholds_used": default_used,
        "thresholds": {"max_abs": max_abs_thr, "min_cos": min_cos_thr, "max_rel_l2": max_rel_l2_thr},
        "topk": topk_info,
        "failures": reasons,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("golden", type=Path, help="Golden reference file (.bin/.npy) or directory of checkpoint files")
    p.add_argument("candidate", type=Path, help="Candidate file (.bin/.npy) or directory of checkpoint files")
    p.add_argument("--dtype", choices=("f32", "f16", "bf16", "i32", "i64"), default="f32")
    p.add_argument("--candidate-dtype", choices=("f32", "f16", "bf16", "i32", "i64"), default=None)
    p.add_argument("--max-abs", type=float, default=None, help="Fail if max_abs_err exceeds threshold")
    p.add_argument("--min-cos", type=float, default=None, help="Fail if cosine_sim is below threshold")
    p.add_argument("--max-rel-l2", type=float, default=None, help="Fail if rel_l2_err exceeds threshold")
    p.add_argument("--no-thresholds", action="store_true", help="Report stats only without applying default error thresholds")
    p.add_argument("--topk", type=int, default=0, help="Compare top-K indices/values per row")
    p.add_argument("--rows", type=int, default=None, help="Number of rows for per-row top-K (e.g. T tokens for [T, V] prefill logits)")
    p.add_argument("--require-top1", action="store_true", help="Fail if argmax differs on any row")
    a = p.parse_args()

    # Directory mode: compare matching checkpoints in sorted order and flag first diverging checkpoint
    if a.golden.is_dir() and a.candidate.is_dir():
        g_files = sorted(f for f in a.golden.iterdir() if f.is_file() and f.suffix in (".bin", ".npy"))
        results = {}
        first_div = None
        for gf in g_files:
            cf = a.candidate / gf.name
            if not cf.exists():
                results[gf.name] = {"passed": False, "error": f"missing candidate checkpoint {cf}"}
            else:
                results[gf.name] = compare_pair(
                    gf, cf, a.dtype, a.candidate_dtype,
                    a.max_abs, a.min_cos, a.max_rel_l2, a.no_thresholds,
                    a.topk, a.require_top1, a.rows,
                )
            if not results[gf.name]["passed"] and first_div is None:
                first_div = gf.name
        summary = {"passed": first_div is None, "first_diverging_checkpoint": first_div, "checkpoints": results}
        print(json.dumps(summary, indent=2))
        return 0 if first_div is None else 1

    out = compare_pair(
        a.golden, a.candidate, a.dtype, a.candidate_dtype,
        a.max_abs, a.min_cos, a.max_rel_l2, a.no_thresholds,
        a.topk, a.require_top1, a.rows,
    )
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
