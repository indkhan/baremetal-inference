#!/usr/bin/env python3
"""Zero-dependency, zero-RAM-overhead model tensor auditor for safetensors, GGUF, and HF config.json.

Reads only file headers/metadata (never materializes multi-GB weights into RAM), classifies tensors
into Hot-Resident vs Cold-Streamable buckets, and computes exact memory budgets at multiple bit widths.
"""
import argparse
import json
import math
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

# (name, block_elements, block_bytes) for common GGML types
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
}

GGUF_VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def classify_tensor(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("engram", "ngram", "lookup_table", "memory_table")):
        return "cold_engram_or_table"
    if any(k in n for k in ("shared_expert", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")):
        return "hot_moe_shared_experts"
    if any(k in n for k in ("experts.", ".exps.", "_exps.", "ffn_gate_exp", "ffn_up_exp", "ffn_down_exp", "block_sparse_moe.experts")):
        return "cold_moe_routed_experts"
    if any(k in n for k in ("router", "ffn_gate_inp", "mlp.gate.weight", "block_sparse_moe.gate")):
        return "hot_moe_router"
    if any(k in n for k in ("lm_head", "output.weight")):
        return "hot_lm_head"
    if any(k in n for k in ("embed_tokens", "token_embd", "wte", "word_embeddings")):
        return "hot_embeddings"
    if any(k in n for k in ("vision", "visual", "audio", "encoder.conv", "patch_embed")):
        return "modality_frontend"
    if any(k in n for k in ("norm", "ln_", "layernorm", "rmsnorm")) or n.endswith(".bias"):
        return "hot_norms_and_bias"
    if any(k in n for k in ("attn", "attention", "deltanet", "linear_attn", "ssm", "mamba", "conv1d", "q_proj", "k_proj", "v_proj", "o_proj", "qkv", "in_proj", "out_proj", "a_log", "dt_bias")):
        return "hot_attention_or_recurrent"
    if any(k in n for k in ("mlp.", "ffn_", "feed_forward", "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3")):
        return "hot_dense_ffn"
    return "other"


def read_safetensors_header(path: Path):
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Suspicious safetensors header length ({hdr_len}) in {path}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    tensors = []
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        shape = meta.get("shape", [])
        dtype = meta.get("dtype", "UNKNOWN")
        offsets = meta.get("data_offsets", [0, 0])
        nbytes = max(0, offsets[1] - offsets[0])
        numel = math.prod(shape) if shape else 0
        tensors.append({
            "name": name,
            "shape": shape,
            "dtype": dtype,
            "numel": numel,
            "nbytes": nbytes,
            "source": path.name,
        })
    return tensors


def _gguf_read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_skip_val(f, vtype):
    if vtype == 8:  # string
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:  # array
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in GGUF_VAL_SIZES:
            f.seek(GGUF_VAL_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                _gguf_skip_val(f, elem_type)
    elif vtype in GGUF_VAL_SIZES:
        f.seek(GGUF_VAL_SIZES[vtype], 1)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def read_gguf_header(path: Path):
    meta_summary = {}
    tensors = []
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        meta_summary["gguf_version"] = version
        meta_summary["tensor_count"] = tensor_count
        meta_summary["kv_count"] = kv_count
        interesting_keys = {
            "general.architecture", "general.name", "general.file_type",
        }
        for _ in range(kv_count):
            key = _gguf_read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            keep = (
                key in interesting_keys
                or key.endswith((".block_count", ".embedding_length", ".head_count", ".head_count_kv",
                                 ".expert_count", ".expert_used_count", ".context_length", ".feed_forward_length"))
            )
            if keep and vtype in (4, 5, 6, 8, 10, 11):
                if vtype == 8:
                    meta_summary[key] = _gguf_read_str(f)
                else:
                    fmt = {4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q"}[vtype]
                    meta_summary[key] = struct.unpack(fmt, f.read(GGUF_VAL_SIZES[vtype]))[0]
            else:
                _gguf_skip_val(f, vtype)

        for _ in range(tensor_count):
            name = _gguf_read_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            gtype, _offset = struct.unpack("<IQ", f.read(12))
            numel = math.prod(dims) if dims else 0
            tname, blk_elems, blk_bytes = GGML_TYPES.get(gtype, (f"GGML_{gtype}", 1, 2))
            nbytes = int(math.ceil(numel / blk_elems) * blk_bytes) if numel else 0
            tensors.append({
                "name": name,
                "shape": dims,
                "dtype": tname,
                "numel": numel,
                "nbytes": nbytes,
                "source": path.name,
            })
    return meta_summary, tensors


def parse_config(path: Path):
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    keys = [
        "model_type", "architectures", "hidden_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
        "moe_intermediate_size", "num_experts", "num_local_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "vocab_size", "max_position_embeddings",
        "tie_word_embeddings", "layer_types", "linear_num_key_heads", "linear_num_value_heads",
        "torch_dtype",
    ]
    return {k: cfg[k] for k in keys if k in cfg}


def gb(nbytes):
    return round(nbytes / (1024 ** 3), 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path, help="Model directory, .safetensors, .gguf, or config.json")
    p.add_argument("--out", type=Path, help="Optional JSON output path")
    a = p.parse_args()

    target = a.target
    if not target.exists():
        p.error(f"Target does not exist: {target}")

    config_info = None
    gguf_meta = None
    tensors = []
    files_inspected = []

    if target.is_dir():
        cfg_path = target / "config.json"
        if cfg_path.exists():
            config_info = parse_config(cfg_path)
            files_inspected.append(str(cfg_path))
        st_files = sorted(target.glob("*.safetensors"))
        gguf_files = sorted(target.glob("*.gguf"))
        for sf in st_files:
            tensors.extend(read_safetensors_header(sf))
            files_inspected.append(str(sf))
        if not st_files and gguf_files:
            gguf_meta, tensors = read_gguf_header(gguf_files[0])
            files_inspected.append(str(gguf_files[0]))
    elif target.suffix == ".safetensors":
        tensors = read_safetensors_header(target)
        files_inspected.append(str(target))
    elif target.suffix == ".gguf":
        gguf_meta, tensors = read_gguf_header(target)
        files_inspected.append(str(target))
    elif target.name.endswith(".json"):
        config_info = parse_config(target)
        files_inspected.append(str(target))
    else:
        p.error(f"Unsupported file type: {target}")

    buckets = defaultdict(lambda: {"tensor_count": 0, "params": 0, "stored_bytes": 0, "dtypes": defaultdict(int), "sample_shapes": []})
    total_params = 0
    total_bytes = 0
    layer_indices = set()
    layer_re = re.compile(r"(?:layers|blk)\.(\d+)\.")

    for t in tensors:
        b = classify_tensor(t["name"])
        entry = buckets[b]
        entry["tensor_count"] += 1
        entry["params"] += t["numel"]
        entry["stored_bytes"] += t["nbytes"]
        entry["dtypes"][t["dtype"]] += 1
        if len(entry["sample_shapes"]) < 4:
            entry["sample_shapes"].append({"name": t["name"], "shape": t["shape"], "dtype": t["dtype"]})
        total_params += t["numel"]
        total_bytes += t["nbytes"]
        m = layer_re.search(t["name"])
        if m:
            layer_indices.add(int(m.group(1)))

    hot_params = sum(v["params"] for k, v in buckets.items() if not k.startswith("cold_"))
    cold_params = sum(v["params"] for k, v in buckets.items() if k.startswith("cold_"))
    hot_bytes = sum(v["stored_bytes"] for k, v in buckets.items() if not k.startswith("cold_"))
    cold_bytes = sum(v["stored_bytes"] for k, v in buckets.items() if k.startswith("cold_"))

    def est_bytes(params, bpw):
        return int(params * bpw / 8.0)

    # Approximate effective bits/weight including block scales & alignment metadata
    projections = {
        "fp16_16bpw": {"total_gb": gb(est_bytes(total_params, 16.0)), "hot_gb": gb(est_bytes(hot_params, 16.0)), "cold_gb": gb(est_bytes(cold_params, 16.0))},
        "q8_8.5bpw": {"total_gb": gb(est_bytes(total_params, 8.5)), "hot_gb": gb(est_bytes(hot_params, 8.5)), "cold_gb": gb(est_bytes(cold_params, 8.5))},
        "q4_4.5bpw": {"total_gb": gb(est_bytes(total_params, 4.5)), "hot_gb": gb(est_bytes(hot_params, 4.5)), "cold_gb": gb(est_bytes(cold_params, 4.5))},
        "q3_3.5bpw": {"total_gb": gb(est_bytes(total_params, 3.5)), "hot_gb": gb(est_bytes(hot_params, 3.5)), "cold_gb": gb(est_bytes(cold_params, 3.5))},
        "q2_2.5bpw": {"total_gb": gb(est_bytes(total_params, 2.5)), "hot_gb": gb(est_bytes(hot_params, 2.5)), "cold_gb": gb(est_bytes(cold_params, 2.5))},
    }

    bucket_out = {}
    for k, v in sorted(buckets.items()):
        bucket_out[k] = {
            "tensor_count": v["tensor_count"],
            "params": v["params"],
            "params_billions": round(v["params"] / 1e9, 4),
            "stored_bytes": v["stored_bytes"],
            "stored_gb": gb(v["stored_bytes"]),
            "dtypes": dict(v["dtypes"]),
            "sample_tensors": v["sample_shapes"],
        }

    report = {
        "schema": 1,
        "target": str(target),
        "files_inspected": files_inspected,
        "config": config_info,
        "gguf_metadata": gguf_meta,
        "summary": {
            "total_tensors": len(tensors),
            "detected_layers": len(layer_indices),
            "total_params": total_params,
            "total_params_billions": round(total_params / 1e9, 4),
            "total_stored_gb": gb(total_bytes),
            "hot_resident_params_billions": round(hot_params / 1e9, 4),
            "hot_resident_stored_gb": gb(hot_bytes),
            "cold_streamable_params_billions": round(cold_params / 1e9, 4),
            "cold_streamable_stored_gb": gb(cold_bytes),
        },
        "quantized_footprint_estimates": projections,
        "buckets": bucket_out,
        "notes": [
            "Quantized estimates include approximate scale/block metadata overhead; add KV cache, recurrent states, activation arena, staging buffers, and OS overhead for true peak RAM.",
            "Verify tied weights (lm_head vs embed_tokens) and custom architecture tables against the pinned modeling source code.",
        ],
    }

    payload = json.dumps(report, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
