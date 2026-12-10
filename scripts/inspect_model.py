#!/usr/bin/env python3
"""Zero-dependency, zero-RAM-overhead model tensor auditor for safetensors, GGUF, and HF config.json.

Reads only file headers/metadata (never materializes multi-GB weights into RAM), classifies tensors
into Hot-Resident vs Cold-Streamable buckets, computes active parameters/bytes per token (for MoE),
context KV + recurrent state footprints (including sliding window and MLA), and memory budgets across bit widths.
"""
import argparse
import json
import math
import re
import struct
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
    39: ("MXFP4", 32, 17),
}

GGUF_VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def classify_tensor(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("engram", "ngram", "lookup_table", "memory_table", "per_layer_token_embd", ".ple.")):
        return "cold_engram_or_table"
    if any(k in n for k in ("mtp.", ".mtp.", "nextn")):
        return "hot_mtp_draft"
    if any(k in n for k in ("shared_expert", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")):
        return "hot_moe_shared_experts"
    if any(k in n for k in ("experts.", ".exps.", "_exps.", "ffn_gate_exp", "ffn_up_exp", "ffn_down_exp", "block_sparse_moe.experts")):
        return "cold_moe_routed_experts"
    if any(k in n for k in ("router", "ffn_gate_inp", "mlp.gate.weight", "block_sparse_moe.gate")):
        return "hot_moe_router"
    if any(k in n for k in ("vision", "visual", "audio", "encoder.conv", "patch_embed")):
        return "modality_frontend"
    if any(k in n for k in ("hyper_connection", "hc_norm", "norm", "ln_", "layernorm", "rmsnorm")) or n.endswith(".bias"):
        return "hot_norms_and_bias"
    if any(k in n for k in (
        "attn", "attention", "deltanet", "linear_attn", "indexer", "ssm", "mamba", "conv1d",
        "q_proj", "k_proj", "v_proj", "o_proj", "qkv", "in_proj", "out_proj", "a_log", "dt_bias",
        "kv_a_proj", "kv_b_proj", "q_a_proj", "q_b_proj",
    )):
        return "hot_attention_or_recurrent"
    # Anchor output.weight / lm_head checks so blk.0.attn_output.weight never matches lm_head
    if (
        "lm_head" in n
        or n in ("output.weight", "output.bias", "head.weight")
        or n.endswith((".lm_head.weight", ".output.weight", "model.output.weight"))
        and not any(k in n for k in ("blk.", "layers.", "blocks.", "attn", "mlp", "ffn"))
    ):
        return "hot_lm_head"
    if any(k in n for k in ("embed_tokens", "token_embd", "wte", "word_embeddings", "embed_positions")):
        return "hot_embeddings"
    if any(k in n for k in (
        "mlp.", "ffn_", "feed_forward", "gate_proj", "up_proj", "down_proj",
        "w1", "w2", "w3", ".fc1.", ".fc2.", "fc1.weight", "fc2.weight", "c_fc", "c_proj",
    )):
        return "hot_dense_ffn"
    return "other"


def read_safetensors_header(path: Path, source_label: str = None):
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Suspicious safetensors header length ({hdr_len}) in {path}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    tensors = []
    label = source_label or path.name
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
            "source": label,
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
    raw_tensors = []
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        meta_summary["gguf_version"] = version
        meta_summary["tensor_count"] = tensor_count
        meta_summary["kv_count"] = kv_count
        interesting_keys = {
            "general.architecture", "general.name", "general.file_type", "general.alignment",
        }
        for _ in range(kv_count):
            key = _gguf_read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            keep = (
                key in interesting_keys
                or key.endswith((
                    ".block_count", ".embedding_length", ".head_count", ".head_count_kv",
                    ".expert_count", ".expert_used_count", ".context_length", ".feed_forward_length",
                    ".attention.key_length", ".attention.value_length", ".attention.sliding_window",
                    ".kv_lora_rank", ".qk_rope_head_dim",
                ))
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
            gtype, offset = struct.unpack("<IQ", f.read(12))
            numel = math.prod(dims) if dims else 0
            raw_tensors.append((name, dims, gtype, offset, numel))

        header_end = f.tell()
        alignment = int(meta_summary.get("general.alignment") or 32)
        data_start = ((header_end + alignment - 1) // alignment) * alignment

    # Compute offset-derived stored byte spans for unknown/future GGML types
    order = sorted(range(len(raw_tensors)), key=lambda i: raw_tensors[i][3])
    offset_spans = {}
    for pos, idx in enumerate(order):
        off = raw_tensors[idx][3]
        if pos + 1 < len(order):
            next_off = raw_tensors[order[pos + 1]][3]
            span = max(0, next_off - off)
        else:
            span = max(0, file_size - (data_start + off))
        offset_spans[idx] = span

    tensors = []
    for idx, (name, dims, gtype, _offset, numel) in enumerate(raw_tensors):
        if gtype in GGML_TYPES:
            tname, blk_elems, blk_bytes = GGML_TYPES[gtype]
            nbytes = int(math.ceil(numel / blk_elems) * blk_bytes) if numel else 0
        else:
            tname = f"GGML_{gtype}"
            nbytes = offset_spans.get(idx, 0)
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
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    merged = dict(text_cfg)
    for k, v in cfg.items():
        if k != "text_config":
            merged.setdefault(k, v)
    keys = [
        "model_type", "architectures", "hidden_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
        "moe_intermediate_size", "num_experts", "num_local_experts", "num_experts_per_tok",
        "shared_expert_intermediate_size", "vocab_size", "max_position_embeddings",
        "sliding_window", "max_window_layers",
        "kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim",
        "tie_word_embeddings", "layer_types", "full_attention_interval",
        "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
        "linear_value_head_dim", "linear_conv_kernel_dim", "mamba_ssm_dtype",
        "indexer_budget", "indexer_compress_ratio", "indexer_head_dim",
        "indexer_kv_heads", "indexer_n_heads", "ple_layer_ids", "ple_embed_dim",
        "ngram_vocab_size_base", "ngram_size", "heads_per_ngram", "hc_count",
        "mtp_num_hidden_layers", "mtp", "torch_dtype", "dtype",
    ]
    out = {k: merged[k] for k in keys if k in merged}
    if "vision_config" in cfg:
        out["has_vision_encoder"] = True
    if "audio_config" in cfg:
        out["has_audio_encoder"] = True
    return out


def _gguf_meta_get_suffix(gguf_meta: dict, suffix: str):
    if not gguf_meta:
        return None
    for k, v in gguf_meta.items():
        if k.endswith(suffix):
            return v
    return None


def compute_context_state_estimates(cfg: dict, gguf_meta: dict = None):
    """Estimate KV cache + fixed recurrent state bytes across context lengths.

    Handles standard MHA/GQA, derived head_dim (hidden_size // num_attention_heads),
    sliding-window attention layers, hybrid linear/DeltaNet/Mamba recurrent layers, and DeepSeek MLA.
    """
    cfg = cfg or {}
    n_layers = cfg.get("num_hidden_layers") or _gguf_meta_get_suffix(gguf_meta, ".block_count")
    hidden_size = cfg.get("hidden_size") or _gguf_meta_get_suffix(gguf_meta, ".embedding_length")
    n_heads = cfg.get("num_attention_heads") or _gguf_meta_get_suffix(gguf_meta, ".head_count")
    kv_heads = cfg.get("num_key_value_heads") or _gguf_meta_get_suffix(gguf_meta, ".head_count_kv") or n_heads
    head_dim = (
        cfg.get("head_dim")
        or _gguf_meta_get_suffix(gguf_meta, ".attention.key_length")
        or (hidden_size // n_heads if (hidden_size and n_heads) else None)
    )
    kv_lora_rank = cfg.get("kv_lora_rank") or _gguf_meta_get_suffix(gguf_meta, ".kv_lora_rank")
    qk_rope_head_dim = cfg.get("qk_rope_head_dim") or _gguf_meta_get_suffix(gguf_meta, ".qk_rope_head_dim") or 0
    sliding_window = cfg.get("sliding_window") or _gguf_meta_get_suffix(gguf_meta, ".attention.sliding_window")

    if not n_layers:
        return None
    if not kv_lora_rank and not (kv_heads and head_dim):
        return None

    layer_types = cfg.get("layer_types") or []
    sliding_attn_layers = 0
    if layer_types:
        full_attn_layers = sum(1 for t in layer_types if "full" in str(t).lower())
        sliding_attn_layers = sum(1 for t in layer_types if "sliding" in str(t).lower())
        linear_layers = sum(1 for t in layer_types if any(k in str(t).lower() for k in ("linear", "deltanet", "mamba", "ssm")))
        # Fallback if layer_types used generic labels like "attention"
        if full_attn_layers == 0 and sliding_attn_layers == 0 and linear_layers == 0:
            full_attn_layers = n_layers
    elif sliding_window and cfg.get("max_window_layers"):
        full_attn_layers = int(cfg["max_window_layers"])
        sliding_attn_layers = max(0, n_layers - full_attn_layers)
        linear_layers = 0
    else:
        full_attn_layers = n_layers
        linear_layers = 0

    # Recurrent state is O(1) w.r.t. context length (e.g. Gated DeltaNet FP32 state + short conv)
    recurrent_bytes = 0
    if linear_layers:
        lv_heads = cfg.get("linear_num_value_heads") or kv_heads or 1
        lk_dim = cfg.get("linear_key_head_dim") or 128
        lv_dim = cfg.get("linear_value_head_dim") or 128
        lk_heads = cfg.get("linear_num_key_heads") or lv_heads
        conv_k = cfg.get("linear_conv_kernel_dim") or 4
        ssm_bytes = 4 if str(cfg.get("mamba_ssm_dtype", "float32")).lower() == "float32" else 2
        state_per_layer = lv_heads * lk_dim * lv_dim * ssm_bytes
        conv_per_layer = (lk_heads * lk_dim * 2 + lv_heads * lv_dim) * max(1, conv_k - 1) * 4
        recurrent_bytes = linear_layers * (state_per_layer + conv_per_layer)

    if kv_lora_rank:
        kv_elems_per_layer_tok = int(kv_lora_rank) + int(qk_rope_head_dim)
        kv_mode = "mla_latent"
    else:
        kv_elems_per_layer_tok = 2 * int(kv_heads) * int(head_dim)
        kv_mode = "standard_kv"

    kv_schemes = {"fp16": 2.0, "q8_0": 34.0 / 32.0, "q4_0": 18.0 / 32.0}
    by_ctx = {}
    for ctx in (8192, 32768, 65536, 131072, 262144):
        eff_sliding_ctx = min(ctx, int(sliding_window)) if sliding_window else ctx
        total_kv_elems = (
            full_attn_layers * ctx * kv_elems_per_layer_tok
            + sliding_attn_layers * eff_sliding_ctx * kv_elems_per_layer_tok
        )
        by_ctx[f"{ctx // 1024}k"] = {
            scheme: round((total_kv_elems * bpe + recurrent_bytes) / (1024 ** 2), 1)
            for scheme, bpe in kv_schemes.items()
        }
    return {
        "kv_mode": kv_mode,
        "head_dim_used": head_dim,
        "kv_heads_used": kv_heads,
        "full_attention_layers": full_attn_layers,
        "sliding_attention_layers": sliding_attn_layers,
        "sliding_window": sliding_window,
        "linear_recurrent_layers": linear_layers,
        "fixed_recurrent_state_mb": round(recurrent_bytes / (1024 ** 2), 2),
        "kv_kb_per_token_fp16_full_layers": round(full_attn_layers * kv_elems_per_layer_tok * 2.0 / 1024.0, 2),
        "total_state_mb_by_context": by_ctx,
    }


def gb(nbytes):
    return round(nbytes / (1024 ** 3), 4)


def _inspect_directory(target: Path):
    config_info = None
    gguf_meta = None
    tensors = []
    files_inspected = []
    warnings = []

    cfg_path = target / "config.json"
    if cfg_path.exists():
        config_info = parse_config(cfg_path)
        files_inspected.append(str(cfg_path))

    idx_path = target / "model.safetensors.index.json"
    st_files = sorted(target.glob("*.safetensors"))
    gguf_files = sorted(target.glob("*.gguf"))

    if idx_path.exists():
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = idx_data.get("weight_map") or {}
        files_inspected.append(str(idx_path))
        referenced_shards = sorted(set(weight_map.values()))
        present_shards = [target / s for s in referenced_shards if (target / s).exists()]
        if present_shards:
            # Inspect ONLY shards listed in weight_map to avoid double-counting consolidated.safetensors
            extra_st = set(p.name for p in st_files) - set(referenced_shards)
            if extra_st:
                warnings.append(
                    f"Skipped unindexed .safetensors files ({sorted(extra_st)}) because model.safetensors.index.json was present."
                )
            for sf in present_shards:
                tensors.extend(read_safetensors_header(sf))
                files_inspected.append(str(sf))
        else:
            total_idx_bytes = (idx_data.get("metadata") or {}).get("total_size", 0)
            warnings.append(
                f"Index-only inspection (shard files absent on disk; metadata.total_size={total_idx_bytes} bytes)."
            )
            for name, shard in weight_map.items():
                tensors.append({
                    "name": name, "shape": [], "dtype": "INDEX_ONLY",
                    "numel": 0, "nbytes": 0, "source": shard,
                })
    elif st_files:
        for sf in st_files:
            tensors.extend(read_safetensors_header(sf))
            files_inspected.append(str(sf))
    elif gguf_files:
        # Warn if multiple non-sharded GGUF files exist in the same directory (likely multiple quants)
        shard_re = re.compile(r"-\d{5}-of-\d{5}\.gguf$|shard\d+", re.IGNORECASE)
        if len(gguf_files) > 1 and not all(shard_re.search(g.name) for g in gguf_files):
            warnings.append(
                f"Multiple non-sharded GGUF files found ({[g.name for g in gguf_files]}). "
                "Inspecting all of them may double-count duplicate quantizations; pass a single .gguf path for an exact audit."
            )
        gguf_meta = {}
        for gf in gguf_files:
            m, ts = read_gguf_header(gf)
            if not gguf_meta:
                gguf_meta = m
            tensors.extend(ts)
            files_inspected.append(str(gf))
    else:
        # Check 1 level deep for diffusers-style pipelines (unet/, transformer/, vae/, text_encoder*/)
        sub_found = []
        for sub in sorted(p for p in target.iterdir() if p.is_dir() and not p.name.startswith(".")):
            sub_st = sorted(sub.glob("*.safetensors"))
            sub_cfg = sub / "config.json"
            if sub_st:
                sub_found.append(sub.name)
                for sf in sub_st:
                    tensors.extend(read_safetensors_header(sf, source_label=f"{sub.name}/{sf.name}"))
                    files_inspected.append(str(sf))
            if sub_cfg.exists() and not config_info:
                config_info = parse_config(sub_cfg)
                files_inspected.append(str(sub_cfg))
        if sub_found:
            warnings.append(f"Inspected multi-component subdirectories (diffusers/pipeline layout): {sub_found}")

    return config_info, gguf_meta, tensors, files_inspected, warnings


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
    warnings = []

    if target.is_dir():
        config_info, gguf_meta, tensors, files_inspected, warnings = _inspect_directory(target)
    elif target.suffix == ".safetensors":
        tensors = read_safetensors_header(target)
        files_inspected.append(str(target))
    elif target.suffix == ".gguf":
        gguf_meta, tensors = read_gguf_header(target)
        files_inspected.append(str(target))
        sibling_cfg = target.parent / "config.json"
        if sibling_cfg.exists():
            config_info = parse_config(sibling_cfg)
            files_inspected.append(str(sibling_cfg))
    elif target.name.endswith(".json"):
        config_info = parse_config(target)
        files_inspected.append(str(target))
    else:
        p.error(f"Unsupported file type: {target}")

    buckets = defaultdict(lambda: {"tensor_count": 0, "params": 0, "stored_bytes": 0, "dtypes": defaultdict(int), "sample_shapes": []})
    total_params = 0
    total_bytes = 0
    layer_indices = set()
    layer_re = re.compile(r"(?:layers|blk|blocks)\.(\d+)\.")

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

    # Active params & active bytes per decode token (crucial for MoE roofline bandwidth!)
    routed_params = buckets["cold_moe_routed_experts"]["params"]
    routed_bytes = buckets["cold_moe_routed_experts"]["stored_bytes"]
    num_experts = (
        (config_info or {}).get("num_experts")
        or (config_info or {}).get("num_local_experts")
        or _gguf_meta_get_suffix(gguf_meta, ".expert_count")
    )
    top_k = (
        (config_info or {}).get("num_experts_per_tok")
        or _gguf_meta_get_suffix(gguf_meta, ".expert_used_count")
    )
    if routed_params > 0 and num_experts and top_k:
        active_routed_frac = float(top_k) / float(num_experts)
        active_params = int(hot_params + routed_params * active_routed_frac)
        active_bytes = int(hot_bytes + routed_bytes * active_routed_frac)
    elif routed_params > 0:
        # MoE detected from tensor names without config metadata; flag active fraction unknown
        active_params = None
        active_bytes = None
        warnings.append("Routed MoE experts detected but num_experts/top_k metadata missing; pass directory with config.json or GGUF for active bytes/token.")
    else:
        active_params = hot_params
        active_bytes = hot_bytes

    def est_bytes(params, bpw):
        return int(params * bpw / 8.0)

    projections = {}
    for label, bpw in [("fp16_16bpw", 16.0), ("q8_8.5bpw", 8.5), ("q4_4.5bpw", 4.5), ("q3_3.5bpw", 3.5), ("q2_2.5bpw", 2.5)]:
        entry = {
            "total_gb": gb(est_bytes(total_params, bpw)),
            "hot_gb": gb(est_bytes(hot_params, bpw)),
            "cold_gb": gb(est_bytes(cold_params, bpw)),
        }
        if active_params is not None:
            entry["active_per_token_gb"] = gb(est_bytes(active_params, bpw))
        projections[label] = entry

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
        "schema": 2,
        "target": str(target),
        "files_inspected": files_inspected,
        "warnings": warnings,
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
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "active_params_billions": round(active_params / 1e9, 4) if active_params is not None else None,
            "active_stored_gb_per_tok": gb(active_bytes) if active_bytes is not None else None,
        },
        "context_state_estimates": compute_context_state_estimates(config_info, gguf_meta),
        "quantized_footprint_estimates": projections,
        "buckets": bucket_out,
        "notes": [
            "Quantized estimates include approximate scale/block metadata overhead; add KV cache, recurrent states, activation arena, staging buffers, and OS overhead for true peak RAM.",
            "For MoE decode rooflines, divide measured memory bandwidth by active_stored_gb_per_tok (not total_stored_gb).",
            "Verify tied weights (lm_head vs embed_tokens) and custom architecture tables against the pinned modeling source code.",
        ],
    }

    payload = json.dumps(report, indent=2)
    if a.out and str(a.out) != "-":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
