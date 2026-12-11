"""Native Apple Silicon (MLX) inference engine for Kokoro-82M.

Converts weights directly from the local verified kokoro-v1.0.onnx file into a
cached, channel-last safetensors artifact with weight_norm already folded.
Reuses kokoro_onnx's espeak-ng Tokenizer and voice embeddings for parity.
"""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
from typing import Any

import mlx.core as mx
import numpy as np

from .chunker import pause_after, split_phonemes
from .config import MAX_PHONEME_LENGTH, SAMPLE_RATE
from .tokenizer import Tokenizer
from .trim import trim as trim_audio

CACHE_VERSION = "1"
_RSQRT2 = 1.0 / math.sqrt(2.0)
_GELU_C = math.sqrt(2.0 / math.pi)
_TWO_PI = 2.0 * math.pi


def _read_varint(buf: memoryview, i: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7


def _iter_fields(buf: memoryview, start: int, end: int):
    i = start
    while i < end:
        tag, i = _read_varint(buf, i)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _read_varint(buf, i)
        elif wt == 1:
            v, i = bytes(buf[i : i + 8]), i + 8
        elif wt == 2:
            ln, i = _read_varint(buf, i)
            v, i = (i, i + ln), i + ln
        elif wt == 5:
            v, i = bytes(buf[i : i + 4]), i + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wt}")
        yield fn, wt, v


def _parse_tensor_proto(buf: memoryview, start: int, end: int) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    dtype = 0
    name = ""
    raw_span: tuple[int, int] | None = None
    float_vals: list[float] = []
    for fn, wt, v in _iter_fields(buf, start, end):
        if fn == 1 and wt == 0:
            dims.append(v)
        elif fn == 1 and wt == 2:
            j, j_end = v
            while j < j_end:
                d, j = _read_varint(buf, j)
                dims.append(d)
        elif fn == 2 and wt == 0:
            dtype = v
        elif fn == 4 and wt == 5:
            float_vals.append(struct.unpack("<f", v)[0])
        elif fn == 4 and wt == 2:
            arr = np.frombuffer(buf[v[0] : v[1]], dtype="<f4")
            float_vals.extend(arr.tolist())
        elif fn == 8 and wt == 2:
            name = bytes(buf[v[0] : v[1]]).decode("utf-8")
        elif fn == 9 and wt == 2:
            raw_span = v

    np_dtypes = {1: "<f4", 6: "<i4", 7: "<i8", 10: "<f2", 11: "<f8"}
    if dtype not in np_dtypes:
        return name, np.empty(0, dtype=np.float32)
    dt = np.dtype(np_dtypes[dtype])
    if raw_span is not None:
        arr = np.frombuffer(buf[raw_span[0] : raw_span[1]], dtype=dt).copy()
    elif float_vals:
        arr = np.asarray(float_vals, dtype=dt)
    else:
        arr = np.zeros(dims, dtype=dt)
    return name, arr.reshape(dims)


def extract_onnx_weights(onnx_path: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read folded weights and embedded kokoro_config directly from kokoro-v1.0.onnx."""
    with open(onnx_path, "rb") as f:
        data = memoryview(f.read())

    inits: dict[str, np.ndarray] = {}
    identities: dict[str, str] = {}
    nodes: dict[str, tuple[str, list[str]]] = {}
    meta: dict[str, str] = {}

    for fn, wt, v in _iter_fields(data, 0, len(data)):
        if fn == 14 and wt == 2:
            k = val = ""
            for mfn, _, mv in _iter_fields(data, *v):
                if mfn == 1:
                    k = bytes(data[mv[0] : mv[1]]).decode("utf-8")
                elif mfn == 2:
                    val = bytes(data[mv[0] : mv[1]]).decode("utf-8")
            meta[k] = val
        elif fn == 7 and wt == 2:
            for gfn, gwt, gv in _iter_fields(data, *v):
                if gfn == 5 and gwt == 2:
                    name, arr = _parse_tensor_proto(data, *gv)
                    if name:
                        inits[name] = arr
                elif gfn == 1 and gwt == 2:
                    ins: list[str] = []
                    outs: list[str] = []
                    name = op = ""
                    const_tensor: np.ndarray | None = None
                    for nfn, _, nv in _iter_fields(data, *gv):
                        if nfn == 1:
                            ins.append(bytes(data[nv[0] : nv[1]]).decode("utf-8"))
                        elif nfn == 2:
                            outs.append(bytes(data[nv[0] : nv[1]]).decode("utf-8"))
                        elif nfn == 3:
                            name = bytes(data[nv[0] : nv[1]]).decode("utf-8")
                        elif nfn == 4:
                            op = bytes(data[nv[0] : nv[1]]).decode("utf-8")
                        elif nfn == 5 and op == "Constant":
                            an = ""
                            tspan = None
                            for afn, awt, av in _iter_fields(data, *nv):
                                if afn == 1:
                                    an = bytes(data[av[0] : av[1]]).decode("utf-8")
                                elif afn == 5 and awt == 2:
                                    tspan = av
                            if an == "value" and tspan is not None:
                                _, const_tensor = _parse_tensor_proto(data, *tspan)
                    if op == "Identity" and ins and outs:
                        identities[outs[0]] = ins[0]
                    elif op == "Constant" and const_tensor is not None and outs:
                        inits[outs[0]] = const_tensor
                    if name:
                        nodes[name] = (op, ins)

    def resolve(tname: str) -> np.ndarray:
        seen = 0
        while tname in identities and seen < 16:
            tname = identities[tname]
            seen += 1
        return inits[tname].astype(np.float32, copy=False)

    out: dict[str, np.ndarray] = {}

    def put_init(dst: str, src: str) -> None:
        out[dst] = np.ascontiguousarray(resolve(src))

    def put_matmul(dst_prefix: str, node_name: str, bias_src: str) -> None:
        _, ins = nodes[node_name]
        out[f"{dst_prefix}.w"] = np.ascontiguousarray(resolve(ins[1]))
        out[f"{dst_prefix}.b"] = np.ascontiguousarray(resolve(bias_src))

    def put_gemm_fc(dst_prefix: str, kmodel_prefix: str) -> None:
        out[f"{dst_prefix}.w"] = np.ascontiguousarray(resolve(f"{kmodel_prefix}.weight").T)
        out[f"{dst_prefix}.b"] = np.ascontiguousarray(resolve(f"{kmodel_prefix}.bias"))

    def put_conv(dst_prefix: str, node_name: str, has_bias: bool = True) -> None:
        _, ins = nodes[node_name]
        # PyTorch/ONNX (Co, Ci, k) -> MLX (Co, k, Ci)
        out[f"{dst_prefix}.w"] = np.ascontiguousarray(resolve(ins[1]).transpose(0, 2, 1))
        if has_bias:
            out[f"{dst_prefix}.b"] = np.ascontiguousarray(resolve(ins[2]))

    def put_conv_t(dst_prefix: str, node_name: str, depthwise: bool = False) -> None:
        _, ins = nodes[node_name]
        w = resolve(ins[1])
        # Regular: (Ci, Co, k) -> (Co, k, Ci). Depthwise: (C, 1, k) -> (C, k, 1).
        out[f"{dst_prefix}.w"] = np.ascontiguousarray(
            w.transpose(0, 2, 1) if depthwise else w.transpose(1, 2, 0)
        )
        if len(ins) > 2:
            out[f"{dst_prefix}.b"] = np.ascontiguousarray(resolve(ins[2]))

    def put_lstm(dst_prefix: str, node_name: str) -> None:
        _, ins = nodes[node_name]
        W = resolve(ins[1])  # [2, 4H, I], gate order [i, o, f, c]
        R = resolve(ins[2])  # [2, 4H, H]
        B = resolve(ins[3])  # [2, 8H]
        half_b = B.shape[1] // 2
        for d, tag in ((0, "fwd"), (1, "bwd")):
            out[f"{dst_prefix}.{tag}.wx"] = np.ascontiguousarray(W[d].T)
            out[f"{dst_prefix}.{tag}.wh"] = np.ascontiguousarray(R[d].T)
            out[f"{dst_prefix}.{tag}.b"] = np.ascontiguousarray(B[d, :half_b] + B[d, half_b:])

    def put_adain(dst_prefix: str, onnx_prefix: str, kmodel_prefix: str) -> None:
        _, ins = nodes[f"{onnx_prefix}/norm/InstanceNormalization"]
        out[f"{dst_prefix}.nw"] = np.ascontiguousarray(resolve(ins[1]))
        out[f"{dst_prefix}.nb"] = np.ascontiguousarray(resolve(ins[2]))
        put_gemm_fc(f"{dst_prefix}.fc", f"{kmodel_prefix}.fc")

    def put_resblk(dst_prefix: str, onnx_prefix: str, kmodel_prefix: str, upsample: bool, learned_sc: bool) -> None:
        put_adain(f"{dst_prefix}.norm1", f"{onnx_prefix}/norm1", f"{kmodel_prefix}.norm1")
        put_adain(f"{dst_prefix}.norm2", f"{onnx_prefix}/norm2", f"{kmodel_prefix}.norm2")
        put_conv(f"{dst_prefix}.conv1", f"{onnx_prefix}/conv1/Conv")
        put_conv(f"{dst_prefix}.conv2", f"{onnx_prefix}/conv2/Conv")
        if upsample:
            put_conv_t(f"{dst_prefix}.pool", f"{onnx_prefix}/pool/ConvTranspose", depthwise=True)
        if learned_sc:
            put_conv(f"{dst_prefix}.conv1x1", f"{onnx_prefix}/conv1x1/Conv", has_bias=False)

    def put_adain_resblock1(dst_prefix: str, onnx_prefix: str, kmodel_prefix: str) -> None:
        for i in range(3):
            put_conv(f"{dst_prefix}.c1.{i}", f"{onnx_prefix}/convs1.{i}/Conv")
            put_conv(f"{dst_prefix}.c2.{i}", f"{onnx_prefix}/convs2.{i}/Conv")
            put_adain(f"{dst_prefix}.n1.{i}", f"{onnx_prefix}/adain1.{i}", f"{kmodel_prefix}.adain1.{i}")
            put_adain(f"{dst_prefix}.n2.{i}", f"{onnx_prefix}/adain2.{i}", f"{kmodel_prefix}.adain2.{i}")
            a1 = resolve(f"{kmodel_prefix}.alpha1.{i}").reshape(-1)
            a2 = resolve(f"{kmodel_prefix}.alpha2.{i}").reshape(-1)
            out[f"{dst_prefix}.a1.{i}"] = np.ascontiguousarray(a1)
            out[f"{dst_prefix}.ia1.{i}"] = np.ascontiguousarray(1.0 / a1)
            out[f"{dst_prefix}.a2.{i}"] = np.ascontiguousarray(a2)
            out[f"{dst_prefix}.ia2.{i}"] = np.ascontiguousarray(1.0 / a2)

    # ALBERT
    put_init("bert.word_emb", "kmodel.bert.embeddings.word_embeddings.weight")
    put_init("bert.pos_emb", "kmodel.bert.embeddings.position_embeddings.weight")
    put_init("bert.tok_emb", "kmodel.bert.embeddings.token_type_embeddings.weight")
    put_init("bert.emb_ln.w", "kmodel.bert.embeddings.LayerNorm.weight")
    put_init("bert.emb_ln.b", "kmodel.bert.embeddings.LayerNorm.bias")
    put_matmul(
        "bert.proj_in",
        "/bert/encoder/embedding_hidden_mapping_in/MatMul",
        "kmodel.bert.encoder.embedding_hidden_mapping_in.bias",
    )
    ap = "/bert/encoder/albert_layer_groups.0/albert_layers.0"
    ak = "kmodel.bert.encoder.albert_layer_groups.0.albert_layers.0"
    for part in ("query", "key", "value", "dense"):
        put_matmul(f"bert.{part}", f"{ap}/attention/{part}/MatMul", f"{ak}.attention.{part}.bias")
    put_init("bert.attn_ln.w", f"{ak}.attention.LayerNorm.weight")
    put_init("bert.attn_ln.b", f"{ak}.attention.LayerNorm.bias")
    put_matmul("bert.ffn", f"{ap}/ffn/MatMul", f"{ak}.ffn.bias")
    put_matmul("bert.ffn_out", f"{ap}/ffn_output/MatMul", f"{ak}.ffn_output.bias")
    put_init("bert.ffn_ln.w", f"{ak}.full_layer_layer_norm.weight")
    put_init("bert.ffn_ln.b", f"{ak}.full_layer_layer_norm.bias")
    put_matmul("bert_encoder", "/bert_encoder/MatMul", "kmodel.bert_encoder.bias")

    # Predictor: DurationEncoder + duration head + shared LSTM + F0/N
    for i in (0, 2, 4):
        put_lstm(f"pred.dur_lstm.{i}", f"/text_encoder/lstms.{i}/LSTM")
    for i in (1, 3, 5):
        put_gemm_fc(f"pred.dur_norm.{i}", f"kmodel.predictor.text_encoder.lstms.{i}.fc")
    put_lstm("pred.lstm", "/lstm/LSTM")
    put_matmul("pred.dur_proj", "/duration_proj/linear_layer/MatMul", "kmodel.predictor.duration_proj.linear_layer.bias")
    put_lstm("pred.shared", "/shared/LSTM")
    for branch in ("F0", "N"):
        put_resblk(f"pred.{branch}.0", f"/{branch}.0", f"kmodel.predictor.{branch}.0", False, False)
        put_resblk(f"pred.{branch}.1", f"/{branch}.1", f"kmodel.predictor.{branch}.1", True, True)
        put_resblk(f"pred.{branch}.2", f"/{branch}.2", f"kmodel.predictor.{branch}.2", False, False)
        put_conv(f"pred.{branch}_proj", f"/{branch}_proj/Conv")

    # TextEncoder
    put_init("text.emb", "kmodel.text_encoder.embedding.weight")
    for i in range(3):
        put_conv(f"text.cnn.{i}", f"/text_encoder/cnn.{i}/cnn.{i}.0/Conv")
        put_init(f"text.ln.{i}.w", f"kmodel.text_encoder.cnn.{i}.1.gamma")
        put_init(f"text.ln.{i}.b", f"kmodel.text_encoder.cnn.{i}.1.beta")
    put_lstm("text.lstm", "/text_encoder/lstm/LSTM")

    # Decoder
    put_conv("dec.f0_conv", "/decoder/F0_conv/Conv")
    put_conv("dec.n_conv", "/decoder/N_conv/Conv")
    put_conv("dec.asr_res", "/decoder/asr_res/asr_res.0/Conv")
    put_resblk("dec.encode", "/decoder/encode", "kmodel.decoder.encode", False, True)
    for i in range(4):
        put_resblk(f"dec.decode.{i}", f"/decoder/decode.{i}", f"kmodel.decoder.decode.{i}", i == 3, True)

    # Generator
    put_matmul(
        "gen.src_linear",
        "/decoder/generator/m_source/l_linear/MatMul",
        "kmodel.decoder.generator.m_source.l_linear.bias",
    )
    put_conv_t("gen.ups.0", "/decoder/generator/ups.0/ConvTranspose")
    put_conv_t("gen.ups.1", "/decoder/generator/ups.1/ConvTranspose")
    put_conv("gen.noise_convs.0", "/decoder/generator/noise_convs.0/Conv")
    put_conv("gen.noise_convs.1", "/decoder/generator/noise_convs.1/Conv")
    for i in range(2):
        put_adain_resblock1(
            f"gen.noise_res.{i}",
            f"/decoder/generator/noise_res.{i}",
            f"kmodel.decoder.generator.noise_res.{i}",
        )
    for i in range(6):
        put_adain_resblock1(
            f"gen.resblocks.{i}",
            f"/decoder/generator/resblocks.{i}",
            f"kmodel.decoder.generator.resblocks.{i}",
        )
    put_conv("gen.conv_post", "/decoder/generator/conv_post/Conv")
    # Pre-transposed STFT conv weights: forward (11, 1, 20) -> (11, 20, 1); backward (11, 1, 20) -> (1, 20, 11)
    put_conv("gen.stft.fwd_r", "/decoder/generator/Conv", has_bias=False)
    put_conv("gen.stft.fwd_i", "/decoder/generator/Conv_1", has_bias=False)
    put_conv_t("gen.stft.bwd_r", "/decoder/generator/ConvTranspose")
    put_conv_t("gen.stft.bwd_i", "/decoder/generator/ConvTranspose_1")

    config = json.loads(meta["kokoro_config"]) if "kokoro_config" in meta else {}
    return out, config


def load_or_convert_weights(onnx_path: str, cache_path: str | None = None) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Load cached MLX safetensors weights, rebuilding atomically if stale or missing."""
    if cache_path is None:
        base, _ = os.path.splitext(onnx_path)
        cache_path = f"{base}.mlx.safetensors"
    st = os.stat(onnx_path)
    sig = f"{CACHE_VERSION}:{st.st_size}:{st.st_mtime_ns}"
    if os.path.exists(cache_path):
        try:
            loaded = mx.load(cache_path, return_metadata=True)
            weights, metadata = loaded
            if metadata.get("source_sig") == sig:
                cfg = json.loads(metadata["kokoro_config"]) if "kokoro_config" in metadata else {}
                return weights, cfg
        except Exception:
            pass

    np_weights, cfg = extract_onnx_weights(onnx_path)
    mx_weights = {k: mx.array(v) for k, v in np_weights.items()}
    metadata = {"source_sig": sig}
    if cfg:
        metadata["kokoro_config"] = json.dumps(cfg, separators=(",", ":"))
    parent = os.path.dirname(os.path.abspath(cache_path))
    fd, tmp_path = tempfile.mkstemp(prefix=".kokoro-mlx-", suffix=".safetensors", dir=parent)
    os.close(fd)
    try:
        mx.save_safetensors(tmp_path, mx_weights, metadata=metadata)
        os.replace(tmp_path, cache_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return mx.load(cache_path), cfg


def _gelu_tanh(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.tanh(_GELU_C * (x + 0.044715 * x * x * x)))


def _leaky_relu(x: mx.array, slope: float) -> mx.array:
    return mx.where(x > 0, x, x * slope)


def _linear_interp_1d_half_pixel(x: mx.array, out_len: int) -> mx.array:
    """1D linear resize matching PyTorch/ONNX coordinate_transformation_mode='half_pixel'.

    x shape: (T, C), float32.
    """
    in_len = x.shape[0]
    coords = (mx.arange(out_len, dtype=mx.float32) + 0.5) * (in_len / out_len) - 0.5
    coords = mx.clip(coords, 0.0, float(in_len - 1))
    lo = mx.floor(coords).astype(mx.int32)
    hi = mx.minimum(lo + 1, in_len - 1)
    frac = (coords - lo.astype(mx.float32))[:, None]
    return x[lo] * (1.0 - frac) + x[hi] * frac


# Fused Metal kernel for bidirectional LSTM step loop.
# Two threadgroups (forward & backward) of 1024 threads (= 4 * H for H=256) give
# fully coalesced row-major reads of wh (shape [H, 4H]) across all 32 SIMD lanes.
_BILSTM_METAL_SRC = """
    uint tid = thread_position_in_threadgroup.x;
    uint dir = threadgroup_position_in_grid.x;
    uint H = params[0];
    uint T = params[1];
    uint H4 = 4 * H;
    const device float* gx_base = dir == 0 ? gx_fwd : gx_bwd;
    const device T_W* wh = dir == 0 ? wh_fwd : wh_bwd;
    threadgroup float h_shared[256];
    threadgroup float g_shared[1024];
    if (tid < H) h_shared[tid] = 0.0f;
    float c = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0; step < T; ++step) {
        uint t = dir == 0 ? step : (T - 1 - step);
        float acc = gx_base[t * H4 + tid];
        for (uint k = 0; k < H; k += 4) {
            acc = metal::fma(h_shared[k], float(wh[k * H4 + tid]), acc);
            acc = metal::fma(h_shared[k + 1], float(wh[(k + 1) * H4 + tid]), acc);
            acc = metal::fma(h_shared[k + 2], float(wh[(k + 2) * H4 + tid]), acc);
            acc = metal::fma(h_shared[k + 3], float(wh[(k + 3) * H4 + tid]), acc);
        }
        g_shared[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < H) {
            float ig = 1.0f / (1.0f + metal::exp(-g_shared[tid]));
            float og = 1.0f / (1.0f + metal::exp(-g_shared[H + tid]));
            float fg = 1.0f / (1.0f + metal::exp(-g_shared[2 * H + tid]));
            float cg = metal::precise::tanh(g_shared[3 * H + tid]);
            c = fg * c + ig * cg;
            float h = og * metal::precise::tanh(c);
            h_shared[tid] = h;
            out[t * (2 * H) + dir * H + tid] = h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_BILSTM_KERNEL = mx.fast.metal_kernel(
    name="kokoro_bilstm_coal",
    input_names=["gx_fwd", "wh_fwd", "gx_bwd", "wh_bwd", "params"],
    output_names=["out"],
    source=_BILSTM_METAL_SRC,
)


# Coalesced 2-stage shifted-mean InstanceNorm1d (fp32 moments) + AdaIN1d + Snake1D.
# Threadgroup is (32, 4, 1) so each SIMD group reads 32 contiguous channels per row.
# `partials` layout: shape (2 * nblk + 1, C) float32; last row stores the shared shift ref[c].
_INORM_STATS_SRC = """
    uint lx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x * 32 + lx;
    uint blk = threadgroup_position_in_grid.y;
    uint nblk = threadgroups_per_grid.y;
    uint T = shape[0];
    uint C = shape[1];
    uint chunk = (T + nblk - 1) / nblk;
    uint t0 = blk * chunk;
    uint t1 = metal::min(t0 + chunk, T);
    float ref = float(x[c]);
    float s = 0.0f, s2 = 0.0f;
    for (uint t = t0 + ty; t < t1; t += 4) {
        float d = float(x[t * C + c]) - ref;
        s += d;
        s2 = metal::fma(d, d, s2);
    }
    threadgroup float sb[4][32];
    threadgroup float s2b[4][32];
    sb[ty][lx] = s;
    s2b[ty][lx] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0) {
        partials[(blk * 2) * C + c] = sb[0][lx] + sb[1][lx] + sb[2][lx] + sb[3][lx];
        partials[(blk * 2 + 1) * C + c] = s2b[0][lx] + s2b[1][lx] + s2b[2][lx] + s2b[3][lx];
        if (blk == 0) {
            partials[(nblk * 2) * C + c] = ref;
        }
    }
"""

# Fuses `out = x + xt + bias` with the partial InstanceNorm stats for the next layer.
_RES_ADD_BIAS_STATS_SRC = """
    uint lx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x * 32 + lx;
    uint blk = threadgroup_position_in_grid.y;
    uint nblk = threadgroups_per_grid.y;
    uint T = shape[0];
    uint C = shape[1];
    uint chunk = (T + nblk - 1) / nblk;
    uint t0 = blk * chunk;
    uint t1 = metal::min(t0 + chunk, T);
    float bv = float(bias[c]);
    float ref = float(T_IO(float(x[c]) + float(xt[c]) + bv));
    float s = 0.0f, s2 = 0.0f;
    for (uint t = t0 + ty; t < t1; t += 4) {
        uint idx = t * C + c;
        T_IO ov = T_IO(float(x[idx]) + float(xt[idx]) + bv);
        out[idx] = ov;
        float d = float(ov) - ref;
        s += d;
        s2 = metal::fma(d, d, s2);
    }
    threadgroup float sb[4][32];
    threadgroup float s2b[4][32];
    sb[ty][lx] = s;
    s2b[ty][lx] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0) {
        partials[(blk * 2) * C + c] = sb[0][lx] + sb[1][lx] + sb[2][lx] + sb[3][lx];
        partials[(blk * 2 + 1) * C + c] = s2b[0][lx] + s2b[1][lx] + s2b[2][lx] + s2b[3][lx];
        if (blk == 0) {
            partials[(nblk * 2) * C + c] = ref;
        }
    }
"""

_ADAIN_SNAKE_APPLY_SRC = """
    uint lx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x * 32 + lx;
    uint blk = threadgroup_position_in_grid.y;
    uint nblk = threadgroups_per_grid.y;
    uint T = shape[0];
    uint C = shape[1];
    float s = 0.0f, s2 = 0.0f;
    for (uint b = 0; b < nblk; ++b) {
        s += partials[(b * 2) * C + c];
        s2 += partials[(b * 2 + 1) * C + c];
    }
    float inv_t = 1.0f / float(T);
    float dmean = s * inv_t;
    float mean = partials[(nblk * 2) * C + c] + dmean;
    float var = metal::max(s2 * inv_t - dmean * dmean, 0.0f);
    float inv_std = metal::rsqrt(var + 1e-5f);
    float g1 = 1.0f + gamma[c];
    float scale = g1 * nw[c] * inv_std;
    float shift = g1 * nb[c] + beta[c] - mean * scale;
    float a = alpha[c];
    float ia = inv_alpha[c];
    uint chunk = (T + nblk - 1) / nblk;
    uint t0 = blk * chunk;
    uint t1 = metal::min(t0 + chunk, T);
    for (uint t = t0 + ty; t < t1; t += 4) {
        float y = metal::fma(float(x[t * C + c]), scale, shift);
        float sv = metal::sin(a * y);
        out[t * C + c] = T_IO(metal::fma(ia, sv * sv, y));
    }
"""

_INORM_STATS_KERNEL = mx.fast.metal_kernel(
    name="kokoro_inorm_stats",
    input_names=["x", "shape"],
    output_names=["partials"],
    source=_INORM_STATS_SRC,
)

_RES_ADD_BIAS_STATS_KERNEL = mx.fast.metal_kernel(
    name="kokoro_res_add_bias_stats",
    input_names=["x", "xt", "bias", "shape"],
    output_names=["out", "partials"],
    source=_RES_ADD_BIAS_STATS_SRC,
)

_ADAIN_SNAKE_APPLY_KERNEL = mx.fast.metal_kernel(
    name="kokoro_adain_snake_apply",
    input_names=["x", "partials", "gamma", "beta", "nw", "nb", "alpha", "inv_alpha", "shape"],
    output_names=["out"],
    source=_ADAIN_SNAKE_APPLY_SRC,
)


_FFT_HEADER = """
inline uint bitrev(uint x, uint bits) {
    return metal::reverse_bits(x) >> (32u - bits);
}
"""

_CHAN_STATS_SRC = """
    uint lx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x * 32 + lx;
    uint blk = threadgroup_position_in_grid.y;
    uint nblk = threadgroups_per_grid.y;
    uint T = shape[0];
    uint C = shape[1];
    uint chunk = (T + nblk - 1) / nblk;
    uint t0 = blk * chunk;
    uint t1 = metal::min(t0 + chunk, T);
    float cnt = 0.0f, mean = 0.0f, m2 = 0.0f;
    for (uint t = t0 + ty; t < t1; t += 4) {
        float v = float(x[t * C + c]);
        cnt += 1.0f;
        float d = v - mean;
        mean += d / cnt;
        m2 += d * (v - mean);
    }
    threadgroup float cb[4][32];
    threadgroup float mb[4][32];
    threadgroup float m2b[4][32];
    cb[ty][lx] = cnt;
    mb[ty][lx] = mean;
    m2b[ty][lx] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0) {
        float cc = cb[0][lx], mm = mb[0][lx], qq = m2b[0][lx];
        for (uint r = 1; r < 4; ++r) {
            float c2 = cb[r][lx];
            if (c2 > 0.0f) {
                float nc = cc + c2;
                float d = mb[r][lx] - mm;
                mm += d * (c2 / nc);
                qq += m2b[r][lx] + d * d * (cc * c2 / nc);
                cc = nc;
            }
        }
        uint base = blk * 3 * C + c;
        partials[base] = cc;
        partials[base + C] = mm;
        partials[base + 2 * C] = qq;
    }
"""

_REDUCE_CHAN_SRC = """
    uint lx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x * 32 + lx;
    uint nblk = cfg[0];
    uint C = cfg[1];
    float cnt = 0.0f, mean = 0.0f, m2 = 0.0f;
    for (uint b = ty; b < nblk; b += 32) {
        uint base = b * 3 * C + c;
        float cb = partials[base];
        if (cb > 0.0f) {
            float nc = cnt + cb;
            float d = partials[base + C] - mean;
            mean += d * (cb / nc);
            m2 += partials[base + 2 * C] + d * d * (cnt * cb / nc);
            cnt = nc;
        }
    }
    threadgroup float cb[32][32];
    threadgroup float mb[32][32];
    threadgroup float m2b[32][32];
    cb[ty][lx] = cnt;
    mb[ty][lx] = mean;
    m2b[ty][lx] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 16; st > 0; st >>= 1) {
        if (ty < st) {
            float c1 = cb[ty][lx], c2 = cb[ty + st][lx];
            if (c2 > 0.0f) {
                float m1 = mb[ty][lx];
                float nc = c1 + c2;
                float d = mb[ty + st][lx] - m1;
                mb[ty][lx] = m1 + d * (c2 / nc);
                m2b[ty][lx] = m2b[ty][lx] + m2b[ty + st][lx] + d * d * (c1 * c2 / nc);
                cb[ty][lx] = nc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ty == 0) {
        float cc = cb[0][lx];
        moments[c] = mb[0][lx];
        moments[C + c] = metal::rsqrt(metal::max(cc > 0.0f ? m2b[0][lx] / cc : 0.0f, 0.0f) + 1e-5f);
    }
"""

# Fuses AdaIN1d + Snake1D activation with overlap-save radix-2 real FFT and Gauss 3-multiply packing.
# Emits (3 * (N / 2 + 1), M, C) in T_IO, normalized by 1 / sqrt(N) to preserve float16 headroom.
_ADAIN_SNAKE_RFFT_SRC = """
    constexpr uint MFFT = N / 2;
    constexpr uint LOGM = (MFFT == 32) ? 5 : ((MFFT == 64) ? 6 : 7);
    constexpr uint F = MFFT + 1;
    uint lx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x * CT + lx;
    uint m = threadgroup_position_in_grid.y;
    uint T = cfg[0];
    uint C = cfg[1];
    uint M = cfg[2];
    uint hop = cfg[3];
    uint pad_l = cfg[4];

    float mean = moments[c];
    float inv_std = moments[C + c];
    float g1 = 1.0f + gamma[c];
    float scale = g1 * nw[c] * inv_std;
    float shift = g1 * nb[c] + beta[c] - mean * scale;
    float a = alpha[c];
    float ia = inv_alpha[c];

    threadgroup float sr[MFFT][CT];
    threadgroup float si[MFFT][CT];

    int base_t = int(m * hop) - int(pad_l);
    for (uint n = ty; n < MFFT; n += TY) {
        int t0 = base_t + int(2 * n);
        int t1 = t0 + 1;
        float v0 = 0.0f, v1 = 0.0f;
        if (t0 >= 0 && uint(t0) < T) {
            float y = metal::fma(float(x[uint(t0) * C + c]), scale, shift);
            float sv = metal::sin(a * y);
            v0 = metal::fma(ia, sv * sv, y);
        }
        if (t1 >= 0 && uint(t1) < T) {
            float y = metal::fma(float(x[uint(t1) * C + c]), scale, shift);
            float sv = metal::sin(a * y);
            v1 = metal::fma(ia, sv * sv, y);
        }
        uint rn = bitrev(n, LOGM);
        sr[rn][lx] = v0;
        si[rn][lx] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0; s < LOGM; ++s) {
        uint half_len = 1u << s;
        uint full_len = half_len << 1;
        float ang_step = -6.283185307179586f / float(full_len);
        for (uint b = ty; b < MFFT / 2; b += TY) {
            uint grp = b >> s;
            uint j = b & (half_len - 1u);
            uint i0 = grp * full_len + j;
            uint i1 = i0 + half_len;
            float ang = ang_step * float(j);
            float wr = metal::fast::cos(ang);
            float wi = metal::fast::sin(ang);
            float ar = sr[i0][lx], ai = si[i0][lx];
            float br = sr[i1][lx], bi = si[i1][lx];
            float tr = metal::fma(wr, br, -wi * bi);
            float ti = metal::fma(wr, bi, wi * br);
            sr[i0][lx] = ar + tr;
            si[i0][lx] = ai + ti;
            sr[i1][lx] = ar - tr;
            si[i1][lx] = ai - ti;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float norm = metal::rsqrt(float(N));
    uint plane_stride = M * C;
    uint mc = m * C + c;
    if (ty == 0) {
        float z0r = sr[0][lx], z0i = si[0][lx];
        T_IO x0 = T_IO((z0r + z0i) * norm);
        T_IO xn = T_IO((z0r - z0i) * norm);
        out[mc] = x0;
        out[F * plane_stride + mc] = T_IO(0.0f);
        out[(2 * F) * plane_stride + mc] = x0;
        out[MFFT * plane_stride + mc] = xn;
        out[(F + MFFT) * plane_stride + mc] = T_IO(0.0f);
        out[(2 * F + MFFT) * plane_stride + mc] = xn;
    }
    float ang_n = -6.283185307179586f / float(N);
    for (uint k = ty + 1; k <= MFFT / 2; k += TY) {
        uint mk = MFFT - k;
        float ar = sr[k][lx], ai = si[k][lx];
        float br = sr[mk][lx], bi = -si[mk][lx];
        float er = 0.5f * (ar + br);
        float ei = 0.5f * (ai + bi);
        float or_ = 0.5f * (ai - bi);
        float oi_ = -0.5f * (ar - br);
        float ang = ang_n * float(k);
        float wr = metal::fast::cos(ang);
        float wi = metal::fast::sin(ang);
        float rr = metal::fma(wr, or_, -wi * oi_);
        float ri = metal::fma(wr, oi_, wi * or_);
        float xr = (er + rr) * norm;
        float xi = (ei + ri) * norm;
        out[k * plane_stride + mc] = T_IO(xr);
        out[(F + k) * plane_stride + mc] = T_IO(xi);
        out[(2 * F + k) * plane_stride + mc] = T_IO(xr + xi);
        if (mk != k) {
            float xmr = (er - rr) * norm;
            float xmi = (ri - ei) * norm;
            out[mk * plane_stride + mc] = T_IO(xmr);
            out[(F + mk) * plane_stride + mc] = T_IO(xmi);
            out[(2 * F + mk) * plane_stride + mc] = T_IO(xmr + xmi);
        }
    }
"""

# Reconstructs complex spectrum from Gauss 3-multiply products, runs inverse real FFT,
# writes cropped overlap-save output (optionally adding residual + bias), and emits per-block Chan stats.
_IRFFT_CROP_SRC = """
    constexpr uint MFFT = N / 2;
    constexpr uint LOGM = (MFFT == 32) ? 5 : ((MFFT == 64) ? 6 : 7);
    constexpr uint F = MFFT + 1;
    uint lx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x * CT + lx;
    uint m = threadgroup_position_in_grid.y;
    uint T = cfg[0];
    uint C = cfg[1];
    uint M = cfg[2];
    uint hop = cfg[3];
    uint skip = cfg[4];

    threadgroup float sr[MFFT][CT];
    threadgroup float si[MFFT][CT];

    uint plane_stride = M * C;
    uint mc = m * C + c;
    if (ty == 0) {
        float x0 = float(inp[mc]);
        float xn = float(inp[MFFT * plane_stride + mc]);
        sr[0][lx] = 0.5f * (x0 + xn);
        si[0][lx] = 0.5f * (x0 - xn);
    }
    float ang_n = 6.283185307179586f / float(N);
    for (uint k = ty + 1; k <= MFFT / 2; k += TY) {
        uint mk = MFFT - k;
        float p1a = float(inp[k * plane_stride + mc]);
        float p2a = float(inp[(F + k) * plane_stride + mc]);
        float p3a = float(inp[(2 * F + k) * plane_stride + mc]);
        float ar = p1a - p2a;
        float ai = p3a - p1a - p2a;

        float br, bi;
        if (mk == k) {
            br = ar;
            bi = -ai;
        } else {
            float p1b = float(inp[mk * plane_stride + mc]);
            float p2b = float(inp[(F + mk) * plane_stride + mc]);
            float p3b = float(inp[(2 * F + mk) * plane_stride + mc]);
            br = p1b - p2b;
            bi = -(p3b - p1b - p2b);
        }

        float er = 0.5f * (ar + br);
        float ei = 0.5f * (ai + bi);
        float dr = 0.5f * (ar - br);
        float di = 0.5f * (ai - bi);
        float ang = ang_n * float(k);
        float wr = metal::fast::cos(ang);
        float wi = metal::fast::sin(ang);
        float rr = metal::fma(wr, dr, -wi * di);
        float ri = metal::fma(wr, di, wi * dr);
        uint rk = bitrev(k, LOGM);
        sr[rk][lx] = er - ri;
        si[rk][lx] = ei + rr;
        if (mk != k) {
            uint rmk = bitrev(mk, LOGM);
            sr[rmk][lx] = er + ri;
            si[rmk][lx] = rr - ei;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0; s < LOGM; ++s) {
        uint half_len = 1u << s;
        uint full_len = half_len << 1;
        float ang_step = 6.283185307179586f / float(full_len);
        for (uint b = ty; b < MFFT / 2; b += TY) {
            uint grp = b >> s;
            uint j = b & (half_len - 1u);
            uint i0 = grp * full_len + j;
            uint i1 = i0 + half_len;
            float ang = ang_step * float(j);
            float wr = metal::fast::cos(ang);
            float wi = metal::fast::sin(ang);
            float ar = sr[i0][lx], ai = si[i0][lx];
            float br = sr[i1][lx], bi = si[i1][lx];
            float tr = metal::fma(wr, br, -wi * bi);
            float ti = metal::fma(wr, bi, wi * br);
            sr[i0][lx] = ar + tr;
            si[i0][lx] = ai + ti;
            sr[i1][lx] = ar - tr;
            si[i1][lx] = ai - ti;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_scale = 2.0f * metal::rsqrt(float(N));
    float bv = HAS_RES ? float(bias[c]) : 0.0f;
    uint out_base = m * hop;
    float cnt = 0.0f, ref = 0.0f, sum = 0.0f, sum2 = 0.0f;
    for (uint j = ty; j < hop; j += TY) {
        uint t = out_base + j;
        if (t < T) {
            uint pos = skip + j;
            float val = ((pos & 1u) == 0u ? sr[pos >> 1][lx] : si[pos >> 1][lx]) * inv_scale;
            if (HAS_RES) {
                val += float(res[t * C + c]) + bv;
            }
            T_IO ov = T_IO(val);
            out[t * C + c] = ov;
            if (WANT_STATS) {
                float fv = float(ov);
                if (cnt == 0.0f) ref = fv;
                float d = fv - ref;
                sum += d;
                sum2 = metal::fma(d, d, sum2);
                cnt += 1.0f;
            }
        }
    }
    if (WANT_STATS) {
        float inv_c = cnt > 0.0f ? (1.0f / cnt) : 0.0f;
        float dmean = sum * inv_c;
        float mean = ref + dmean;
        float m2 = metal::max(sum2 - sum * dmean, 0.0f);
        threadgroup float cb[TY][CT];
        threadgroup float mb[TY][CT];
        threadgroup float m2b[TY][CT];
        cb[ty][lx] = cnt;
        mb[ty][lx] = mean;
        m2b[ty][lx] = m2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = TY >> 1; st > 0; st >>= 1) {
            if (ty < st) {
                float c1 = cb[ty][lx], c2 = cb[ty + st][lx];
                if (c2 > 0.0f) {
                    float m1 = mb[ty][lx];
                    float nc = c1 + c2;
                    float d = mb[ty + st][lx] - m1;
                    mb[ty][lx] = m1 + d * (c2 / nc);
                    m2b[ty][lx] = m2b[ty][lx] + m2b[ty + st][lx] + d * d * (c1 * c2 / nc);
                    cb[ty][lx] = nc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (ty == 0) {
            uint pbase = m * 3 * C + c;
            partials[pbase] = cb[0][lx];
            partials[pbase + C] = mb[0][lx];
            partials[pbase + 2 * C] = m2b[0][lx];
        }
    }
"""

_CHAN_STATS_KERNEL = mx.fast.metal_kernel(
    name="kokoro_chan_stats",
    input_names=["x", "shape"],
    output_names=["partials"],
    source=_CHAN_STATS_SRC,
)

_REDUCE_CHAN_KERNEL = mx.fast.metal_kernel(
    name="kokoro_reduce_chan",
    input_names=["partials", "cfg"],
    output_names=["moments"],
    source=_REDUCE_CHAN_SRC,
)

_ADAIN_SNAKE_RFFT_KERNEL = mx.fast.metal_kernel(
    name="kokoro_adain_snake_rfft",
    input_names=["x", "moments", "gamma", "beta", "nw", "nb", "alpha", "inv_alpha", "cfg"],
    output_names=["out"],
    source=_ADAIN_SNAKE_RFFT_SRC,
    header=_FFT_HEADER,
)

_IRFFT_CROP_KERNEL = mx.fast.metal_kernel(
    name="kokoro_irfft_crop",
    input_names=["inp", "res", "bias", "cfg"],
    output_names=["out", "partials"],
    source=_IRFFT_CROP_SRC,
    header=_FFT_HEADER,
)


def _fft_plan(C: int, k: int, d: int) -> tuple[int, int, int]:
    """Return (N, CT, TY) for overlap-save FFT conv matching (C, k, dilation)."""
    span = (k - 1) * d + 1
    if span <= 19:
        return 64, 32, 8
    if span <= 31 or C >= 256:
        return 128, 32, 16
    return 256, 16, 16


def _pack_fft_weight(w_fp32: mx.array, d: int, N: int, dt: mx.Dtype) -> mx.array:
    """Precompute Gauss 3-multiply real FFT weight tensor of shape (3 * (N // 2 + 1), Ci, Co) on GPU."""
    Co, k, Ci = w_fp32.shape
    if d == 1:
        kern = mx.pad(w_fp32[:, ::-1, :], [(0, 0), (0, N - k), (0, 0)])
    else:
        span = (k - 1) * d + 1
        idx = mx.array([span - 1 - j * d for j in range(k)], dtype=mx.int32)
        kern = mx.zeros((Co, N, Ci), dtype=mx.float32).at[:, idx, :].add(w_fp32)
    wf = mx.fft.rfft(kern, axis=1).transpose(1, 2, 0)
    wr, wi = wf.real, wf.imag
    return mx.contiguous(mx.concatenate([wr, wi, wr + wi], axis=0).astype(dt))


def _fast_dw_conv_t2(x: mx.array, w0: mx.array, w1: mx.array, w2: mx.array, b: mx.array) -> mx.array:
    """Exact depthwise ConvTranspose1d for kernel_size=3, stride=2, padding=1, output_padding=1."""
    x0 = x[0]
    even = x0 * w1 + b
    x_next = mx.concatenate([x0[1:], mx.zeros((1, x0.shape[1]), dtype=x0.dtype)], axis=0)
    odd = x0 * w2 + x_next * w0 + b
    return mx.stack([even, odd], axis=1).reshape(1, x0.shape[0] * 2, x0.shape[1])


def _adain_lrelu_f32_impl(
    x: mx.array, gamma: mx.array, beta: mx.array, nw: mx.array, nb: mx.array
) -> mx.array:
    xf = x.astype(mx.float32)
    mean = mx.mean(xf, axis=1, keepdims=True)
    var = mx.mean((xf - mean) ** 2, axis=1, keepdims=True)
    normed = (xf - mean) * mx.rsqrt(var + 1e-5)
    y = (1.0 + gamma) * (normed * nw + nb) + beta
    return mx.where(y > 0, y, y * 0.2)


def _adain_lrelu_f16_impl(
    x: mx.array, gamma: mx.array, beta: mx.array, nw: mx.array, nb: mx.array
) -> mx.array:
    return _adain_lrelu_f32_impl(x, gamma, beta, nw, nb).astype(mx.float16)


def _spec_phase_ri_impl(log_spec: mx.array, raw_phase: mx.array) -> mx.array:
    spec = mx.exp(log_spec)
    phase = mx.sin(raw_phase)
    return mx.concatenate([spec * mx.cos(phase), -(spec * mx.sin(phase))], axis=-1)


def _stft_mag_phase_impl(real: mx.array, imag: mx.array) -> mx.array:
    mag = mx.sqrt(real * real + imag * imag + 1e-14)
    ang = mx.arctan2(imag, real)
    ang = mx.where((imag == 0.0) & (real < 0.0), math.pi, ang)
    return mx.concatenate([mag, ang], axis=-1)


_adain_lrelu_f32 = mx.compile(_adain_lrelu_f32_impl, shapeless=True)
_adain_lrelu_f16 = mx.compile(_adain_lrelu_f16_impl, shapeless=True)
_spec_phase_ri = mx.compile(_spec_phase_ri_impl, shapeless=True)
_stft_mag_phase = mx.compile(_stft_mag_phase_impl, shapeless=True)


def _stats_nblk(T: int) -> int:
    return max(1, min(32, (T + 255) // 256))


def _conv_t_ola_2x(x: mx.array, w_mat: mx.array, b: mx.array, stride: int) -> mx.array:
    """Exact ConvTranspose1d for kernel_size == 2 * stride, padding == stride // 2 via GEMM + overlap-add."""
    T = x.shape[1]
    Co = b.shape[0]
    p = stride // 2
    y = (x[0] @ w_mat).reshape(T, 2, stride, Co)
    left = y[0, 0, p:, :]
    mid = (y[:-1, 1, :, :] + y[1:, 0, :, :]).reshape((T - 1) * stride, Co)
    right = y[-1, 1, : stride - p, :]
    return (mx.concatenate([left, mid, right], axis=0) + b)[None]


class KokoroMLX:
    """Minimal, high-throughput MLX backend for Kokoro-82M."""

    def __init__(
        self,
        model_path: str,
        voices_path: str,
        conv_dtype: mx.Dtype = mx.float16,
        front_dtype: mx.Dtype = mx.float32,
        cache_path: str | None = None,
        use_fused_snake: bool = True,
        use_fft_conv: bool = True,
    ) -> None:
        self.conv_dtype = conv_dtype
        self.front_dtype = front_dtype
        self.use_fused_snake = use_fused_snake
        self.use_fft_conv = use_fft_conv
        raw_weights, cfg = load_or_convert_weights(model_path, cache_path)
        self.config = cfg
        self.num_albert_layers = int(cfg.get("plbert", {}).get("num_hidden_layers", 12))
        self.num_heads = int(cfg.get("plbert", {}).get("num_attention_heads", 12))
        self.w: dict[str, mx.array] = dict(raw_weights)
        self.cw: dict[str, mx.array] = {}
        self.fw: dict[str, tuple[mx.array, int, int, int]] = {}
        self._dummy = mx.zeros((1,), dtype=conv_dtype)

        # Duration-path LSTMs stay in front_dtype (fp32 by default) so pred_dur matches ONNX identically;
        # post-duration acoustic LSTMs (text.lstm, pred.shared) use conv_dtype recurrent weights.
        for key in list(self.w.keys()):
            if key.endswith(".wh"):
                ldt = conv_dtype if key.startswith(("text.lstm.", "pred.shared.")) else front_dtype
                self.w[f"{key}_c"] = mx.contiguous(self.w[key].astype(ldt))

        # Fused QKV and ALBERT linear matrices (kept in front_dtype so durations match fp32 exactly).
        self.w["bert.qkv.w_c"] = mx.contiguous(
            mx.concatenate([self.w["bert.query.w"], self.w["bert.key.w"], self.w["bert.value.w"]], axis=-1).astype(front_dtype)
        )
        self.w["bert.qkv.b_c"] = mx.contiguous(
            mx.concatenate([self.w["bert.query.b"], self.w["bert.key.b"], self.w["bert.value.b"]], axis=-1).astype(front_dtype)
        )
        for part in ("dense", "ffn", "ffn_out"):
            self.w[f"bert.{part}.w_c"] = mx.contiguous(self.w[f"bert.{part}.w"].astype(front_dtype))
            self.w[f"bert.{part}.b_c"] = mx.contiguous(self.w[f"bert.{part}.b"].astype(front_dtype))

        # Cast heavy decoder/generator convolution weights to conv_dtype.
        for key, arr in self.w.items():
            if (key.startswith("dec.") or key.startswith("gen.")) and not key.startswith(
                ("dec.f0_conv", "dec.n_conv", "gen.src_linear", "gen.stft.")
            ):
                if key.endswith((".w", ".b")) and ".fc." not in key:
                    self.cw[key] = arr.astype(conv_dtype)
                else:
                    self.cw[key] = arr

        # Precompute frequency-domain Gauss 3-multiply spectra for generator AdaINResBlock1 convolutions.
        if use_fft_conv:
            specs = [
                ("gen.noise_res.0", 7),
                ("gen.noise_res.1", 11),
                *((f"gen.resblocks.{i * 3 + j}", k) for i in (0, 1) for j, k in enumerate((3, 7, 11))),
            ]
            for prefix, k in specs:
                for i, dil in enumerate((1, 3, 5)):
                    for tag, d in ((f"{prefix}.c1.{i}", dil), (f"{prefix}.c2.{i}", 1)):
                        w32 = self.w[f"{tag}.w"]
                        C = w32.shape[0]
                        if k >= 7 or k == 3:
                            N, CT, TY = _fft_plan(C, k, d)
                            self.fw[tag] = (_pack_fft_weight(w32, d, N, conv_dtype), N, CT, TY)

        # Pad gen.conv_post output channels 22 -> 32 so MLX selects its aligned Metal conv1d kernel.
        self.cw["gen.conv_post.w32"] = mx.contiguous(mx.pad(self.cw["gen.conv_post.w"], [(0, 10), (0, 0), (0, 0)]))
        self.cw["gen.conv_post.b32"] = mx.contiguous(mx.pad(self.cw["gen.conv_post.b"], [(0, 10)]))
        # Pad gen.noise_convs input channels 22 -> 32 for aligned Metal conv1d execution.
        for i in (0, 1):
            self.cw[f"gen.noise_convs.{i}.w32"] = mx.contiguous(
                mx.pad(self.cw[f"gen.noise_convs.{i}.w"], [(0, 0), (0, 0), (0, 10)])
            )
        # Split depthwise stride-2 ConvTranspose1d pool taps for branchless vectorized interleaving.
        for store, key in ((self.w, "pred.F0.1.pool"), (self.w, "pred.N.1.pool"), (self.cw, "dec.decode.3.pool")):
            pw = store[f"{key}.w"]
            store[f"{key}.w0"] = mx.contiguous(pw[:, 0, 0])
            store[f"{key}.w1"] = mx.contiguous(pw[:, 1, 0])
            store[f"{key}.w2"] = mx.contiguous(pw[:, 2, 0])

        # Lower generator stride-10 (k=20) and stride-6 (k=12) ConvTranspose1d to dense GEMMs.
        for i in (0, 1):
            wt = self.cw[f"gen.ups.{i}.w"]
            Co, k, Ci = wt.shape
            self.cw[f"gen.ups.{i}.mat"] = mx.contiguous(wt.transpose(2, 1, 0).reshape(Ci, k * Co))

        # Combine inverse STFT real and negated-imaginary bases (22, 20) fp32 for single-GEMM OLA.
        bwd_r = self.w["gen.stft.bwd_r.w"][0].T
        bwd_i = self.w["gen.stft.bwd_i.w"][0].T
        self.w["gen.istft.mat"] = mx.contiguous(mx.concatenate([bwd_r, bwd_i], axis=0))

        self._harmonics = mx.arange(1, 10, dtype=mx.float32)[None, :]
        # Drop duplicate fp32 weight entries now represented solely in self.cw / self.fw.
        for key in list(self.cw.keys()):
            self.w.pop(key, None)
        for key in ("bert.query", "bert.key", "bert.value", "bert.dense", "bert.ffn", "bert.ffn_out"):
            self.w.pop(f"{key}.w", None)
            self.w.pop(f"{key}.b", None)
        for key in list(self.w.keys()):
            if key.endswith(".wh"):
                self.w.pop(key, None)
        mx.set_cache_limit(256 * 1024 * 1024)
        mx.eval(self.w, self.cw, {k: v[0] for k, v in self.fw.items()}, self._harmonics, self._dummy)

        with np.load(voices_path) as npz:
            self._voices: dict[str, mx.array] = {
                name: mx.array(npz[name].astype(np.float32, copy=False)) for name in npz.files
            }
        mx.eval(self._voices)

        vocab = cfg.get("vocab") or None
        self.tokenizer = Tokenizer(vocab=vocab)

    def _bilstm(self, x: mx.array, prefix: str) -> mx.array:
        w = self.w
        gx_f = mx.contiguous(x @ w[f"{prefix}.fwd.wx"] + w[f"{prefix}.fwd.b"])
        gx_b = mx.contiguous(x @ w[f"{prefix}.bwd.wx"] + w[f"{prefix}.bwd.b"])
        wh_f = w[f"{prefix}.fwd.wh_c"]
        wh_b = w[f"{prefix}.bwd.wh_c"]
        H = wh_f.shape[0]
        T = x.shape[0]
        params = mx.array([H, T], dtype=mx.uint32)
        tg = 4 * H
        return _BILSTM_KERNEL(
            inputs=[gx_f, wh_f, gx_b, wh_b, params],
            template=[("T_W", wh_f.dtype)],
            grid=(2 * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(T, 2 * H)],
            output_dtypes=[mx.float32],
        )[0]

    def _albert(self, input_ids: mx.array) -> mx.array:
        w = self.w
        dt = self.front_dtype
        T = input_ids.shape[0]
        pos = mx.arange(T, dtype=mx.int32)
        x = w["bert.word_emb"][input_ids] + w["bert.pos_emb"][pos] + w["bert.tok_emb"][0]
        x = mx.fast.layer_norm(x, w["bert.emb_ln.w"], w["bert.emb_ln.b"], 1e-12)
        x = x @ w["bert.proj_in.w"] + w["bert.proj_in.b"]

        nh = self.num_heads
        dim = x.shape[-1]
        hd = dim // nh
        scale = 1.0 / math.sqrt(hd)
        qkv_w, qkv_b = w["bert.qkv.w_c"], w["bert.qkv.b_c"]
        dw, db = w["bert.dense.w_c"], w["bert.dense.b_c"]
        alw, alb = w["bert.attn_ln.w"], w["bert.attn_ln.b"]
        fw, fb = w["bert.ffn.w_c"], w["bert.ffn.b_c"]
        fow, fob = w["bert.ffn_out.w_c"], w["bert.ffn_out.b_c"]
        flw, flb = w["bert.ffn_ln.w"], w["bert.ffn_ln.b"]

        for _ in range(self.num_albert_layers):
            xc = x.astype(dt) if dt != mx.float32 else x
            qkv = (xc @ qkv_w + qkv_b).reshape(1, T, 3, nh, hd).transpose(2, 0, 3, 1, 4)
            attn = mx.fast.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=scale)
            attn = attn.transpose(0, 2, 1, 3).reshape(T, dim)
            proj = (attn @ dw + db).astype(mx.float32) if dt != mx.float32 else (attn @ dw + db)
            x = mx.fast.layer_norm(x + proj, alw, alb, 1e-12)
            xc = x.astype(dt) if dt != mx.float32 else x
            ff = _gelu_tanh((xc @ fw + fb).astype(mx.float32))
            ff_c = ff.astype(dt) if dt != mx.float32 else ff
            ff_out = (ff_c @ fow + fob).astype(mx.float32) if dt != mx.float32 else (ff_c @ fow + fob)
            x = mx.fast.layer_norm(x + ff_out, flw, flb, 1e-12)
        return x

    def _ada_layer_norm(self, x: mx.array, s: mx.array, prefix: str) -> mx.array:
        w = self.w
        h = s @ w[f"{prefix}.w"] + w[f"{prefix}.b"]
        gamma, beta = mx.split(h, 2, axis=-1)
        x = mx.fast.layer_norm(x, None, None, 1e-5)
        return (1.0 + gamma) * x + beta

    def _adain(self, x: mx.array, s: mx.array, prefix: str, store: dict[str, mx.array], out_dtype: mx.Dtype) -> mx.array:
        xf = x.astype(mx.float32) if x.dtype != mx.float32 else x
        mean = mx.mean(xf, axis=1, keepdims=True)
        var = mx.mean((xf - mean) ** 2, axis=1, keepdims=True)
        normed = (xf - mean) * mx.rsqrt(var + 1e-5)
        h = s @ store[f"{prefix}.fc.w"] + store[f"{prefix}.fc.b"]
        gamma, beta = mx.split(h, 2, axis=-1)
        y = (1.0 + gamma) * (normed * store[f"{prefix}.nw"] + store[f"{prefix}.nb"]) + beta
        return y.astype(out_dtype) if out_dtype != mx.float32 else y

    def _inorm_stats(self, x: mx.array) -> tuple[mx.array, mx.array, int]:
        T, C = x.shape[1], x.shape[2]
        nblk = _stats_nblk(T)
        shape = mx.array([T, C], dtype=mx.uint32)
        partials = _INORM_STATS_KERNEL(
            inputs=[x, shape],
            grid=(C, nblk * 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(nblk * 2 + 1, C)],
            output_dtypes=[mx.float32],
        )[0]
        return partials, shape, nblk

    def _res_add_bias_stats(self, x: mx.array, xt: mx.array, bias: mx.array) -> tuple[mx.array, mx.array, mx.array, int]:
        T, C = x.shape[1], x.shape[2]
        nblk = _stats_nblk(T)
        shape = mx.array([T, C], dtype=mx.uint32)
        out, partials = _RES_ADD_BIAS_STATS_KERNEL(
            inputs=[x, xt, bias, shape],
            template=[("T_IO", self.conv_dtype)],
            grid=(C, nblk * 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(1, T, C), (nblk * 2 + 1, C)],
            output_dtypes=[self.conv_dtype, mx.float32],
        )
        return out, partials, shape, nblk

    def _adain_snake(
        self,
        x: mx.array,
        s: mx.array,
        prefix: str,
        a_key: str,
        ia_key: str,
        stats: tuple[mx.array, mx.array, int] | None = None,
    ) -> mx.array:
        cw = self.cw
        dt = self.conv_dtype
        if not self.use_fused_snake:
            y = self._adain(x, s, prefix, cw, mx.float32)
            sv = mx.sin(cw[a_key] * y)
            out = y + cw[ia_key] * sv * sv
            return out.astype(dt) if dt != mx.float32 else out
        h = s @ cw[f"{prefix}.fc.w"] + cw[f"{prefix}.fc.b"]
        gamma, beta = mx.split(h, 2, axis=-1)
        partials, shape, nblk = self._inorm_stats(x) if stats is None else stats
        T, C = x.shape[1], x.shape[2]
        return _ADAIN_SNAKE_APPLY_KERNEL(
            inputs=[x, partials, gamma, beta, cw[f"{prefix}.nw"], cw[f"{prefix}.nb"], cw[a_key], cw[ia_key], shape],
            template=[("T_IO", dt)],
            grid=(C, nblk * 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(1, T, C)],
            output_dtypes=[dt],
        )[0]

    def _adain_lrelu(self, x: mx.array, s: mx.array, prefix: str, store: dict[str, mx.array], dt: mx.Dtype) -> mx.array:
        if dt in (mx.float16, mx.float32):
            h = s @ store[f"{prefix}.fc.w"] + store[f"{prefix}.fc.b"]
            gamma, beta = mx.split(h, 2, axis=-1)
            fn = _adain_lrelu_f16 if dt == mx.float16 else _adain_lrelu_f32
            return fn(x, gamma, beta, store[f"{prefix}.nw"], store[f"{prefix}.nb"])
        return _leaky_relu(self._adain(x, s, prefix, store, dt), 0.2)

    def _resblk(
        self,
        x: mx.array,
        s: mx.array,
        prefix: str,
        store: dict[str, mx.array],
        dt: mx.Dtype,
        upsample: bool,
        learned_sc: bool,
    ) -> mx.array:
        sc = mx.repeat(x, 2, axis=1) if upsample else x
        if learned_sc:
            sc = mx.conv1d(sc, store[f"{prefix}.conv1x1.w"], stride=1, padding=0)
        h = self._adain_lrelu(x, s, f"{prefix}.norm1", store, dt)
        if upsample:
            pk = f"{prefix}.pool"
            h = _fast_dw_conv_t2(h, store[f"{pk}.w0"], store[f"{pk}.w1"], store[f"{pk}.w2"], store[f"{pk}.b"])
        h = mx.conv1d(h, store[f"{prefix}.conv1.w"], stride=1, padding=1)
        h = self._adain_lrelu(h, s, f"{prefix}.norm2", store, dt)
        h = mx.conv1d(h, store[f"{prefix}.conv2.w"], stride=1, padding=1) + store[f"{prefix}.conv2.b"]
        return (h + sc) * _RSQRT2

    def _reduce_chan(self, partials: mx.array, nblk: int, C: int) -> mx.array:
        cfg = mx.array([nblk, C], dtype=mx.uint32)
        return _REDUCE_CHAN_KERNEL(
            inputs=[partials, cfg],
            grid=(C, 32, 1),
            threadgroup=(32, 32, 1),
            output_shapes=[(2, C)],
            output_dtypes=[mx.float32],
        )[0]

    def _chan_moments(self, x: mx.array) -> mx.array:
        T, C = x.shape[1], x.shape[2]
        nblk = _stats_nblk(T)
        shape = mx.array([T, C], dtype=mx.uint32)
        partials = _CHAN_STATS_KERNEL(
            inputs=[x, shape],
            grid=(C, nblk * 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(nblk, 3, C)],
            output_dtypes=[mx.float32],
        )[0]
        return self._reduce_chan(partials, nblk, C)

    def _fft_snake_conv(
        self,
        x: mx.array,
        moments: mx.array,
        s: mx.array,
        n_prefix: str,
        a_key: str,
        ia_key: str,
        c_tag: str,
        k: int,
        d: int,
        res: mx.array | None,
        bias: mx.array | None,
        want_moments: bool,
    ) -> tuple[mx.array, mx.array | None]:
        cw = self.cw
        dt = self.conv_dtype
        w3, N, CT, TY = self.fw[c_tag]
        T, C = x.shape[1], x.shape[2]
        span = (k - 1) * d + 1
        hop = N - (span - 1)
        pad_l = (span - 1) // 2
        M = max(1, (T + hop - 1) // hop)
        F = N // 2 + 1
        h = s @ cw[f"{n_prefix}.fc.w"] + cw[f"{n_prefix}.fc.b"]
        gamma, beta = mx.split(h, 2, axis=-1)
        cfg_r = mx.array([T, C, M, hop, pad_l], dtype=mx.uint32)
        x3 = _ADAIN_SNAKE_RFFT_KERNEL(
            inputs=[x, moments, gamma, beta, cw[f"{n_prefix}.nw"], cw[f"{n_prefix}.nb"], cw[a_key], cw[ia_key], cfg_r],
            template=[("T_IO", dt), ("N", N), ("CT", CT), ("TY", TY)],
            grid=(C, M * TY, 1),
            threadgroup=(CT, TY, 1),
            output_shapes=[(3 * F, M, C)],
            output_dtypes=[dt],
        )[0]
        y3 = x3 @ w3
        has_res = res is not None and bias is not None
        cfg_i = mx.array([T, C, M, hop, span - 1], dtype=mx.uint32)
        out, partials = _IRFFT_CROP_KERNEL(
            inputs=[y3, res if has_res else self._dummy, bias if has_res else self._dummy, cfg_i],
            template=[("T_IO", dt), ("N", N), ("CT", CT), ("TY", TY), ("HAS_RES", has_res), ("WANT_STATS", want_moments)],
            grid=(C, M * TY, 1),
            threadgroup=(CT, TY, 1),
            output_shapes=[(1, T, C), (M if want_moments else 1, 3, C if want_moments else 1)],
            output_dtypes=[dt, mx.float32],
        )
        next_moments = self._reduce_chan(partials, M, C) if want_moments else None
        return out, next_moments

    def _adain_resblock1(
        self,
        x: mx.array,
        s: mx.array,
        prefix: str,
        k: int,
        init_stats: tuple[mx.array, mx.array, int] | None = None,
        init_moments: mx.array | None = None,
    ) -> mx.array:
        cw = self.cw
        if self.use_fft_conv and f"{prefix}.c1.0" in self.fw and x.shape[2] % 32 == 0 and (k >= 7 or x.shape[2] == 128 or x.shape[1] >= 4096):
            moments = self._chan_moments(x) if init_moments is None else init_moments
            for i, dil in enumerate((1, 3, 5)):
                xt, m_mid = self._fft_snake_conv(
                    x, moments, s, f"{prefix}.n1.{i}", f"{prefix}.a1.{i}", f"{prefix}.ia1.{i}",
                    f"{prefix}.c1.{i}", k, dil, None, None, True,
                )
                x, moments = self._fft_snake_conv(
                    xt, m_mid, s, f"{prefix}.n2.{i}", f"{prefix}.a2.{i}", f"{prefix}.ia2.{i}",
                    f"{prefix}.c2.{i}", k, 1, x, cw[f"{prefix}.c2.{i}.b"], i < 2,
                )
            return x
        cur_stats = init_stats
        for i, dil in enumerate((1, 3, 5)):
            pad1 = (k * dil - dil) // 2
            pad2 = (k - 1) // 2
            xt = self._adain_snake(x, s, f"{prefix}.n1.{i}", f"{prefix}.a1.{i}", f"{prefix}.ia1.{i}", stats=cur_stats)
            xt = mx.conv1d(xt, cw[f"{prefix}.c1.{i}.w"], stride=1, padding=pad1, dilation=dil)
            xt = self._adain_snake(xt, s, f"{prefix}.n2.{i}", f"{prefix}.a2.{i}", f"{prefix}.ia2.{i}")
            xt = mx.conv1d(xt, cw[f"{prefix}.c2.{i}.w"], stride=1, padding=pad2, dilation=1)
            b2 = cw[f"{prefix}.c2.{i}.b"]
            if i < 2 and self.use_fused_snake:
                x, p, sh, nb = self._res_add_bias_stats(x, xt, b2)
                cur_stats = (p, sh, nb)
            else:
                x = x + xt + b2
                cur_stats = None
        return x

    def _source_har(self, f0: mx.array, deterministic: bool) -> mx.array:
        up_scale = 300
        t_wav = f0.shape[0] * up_scale
        rad_low = (f0[:, None] * self._harmonics / float(SAMPLE_RATE)) % 1.0
        # Keep (* 2pi) then (* up_scale) order matching ONNX/PyTorch SineGen to avoid phase drift.
        phase = (mx.cumsum(rad_low, axis=0) * _TWO_PI) * float(up_scale)
        phase = _linear_interp_1d_half_pixel(phase, t_wav)
        sines = mx.sin(phase) * 0.1
        uv = mx.repeat((f0 > 10.0).astype(mx.float32)[:, None], up_scale, axis=0)
        if deterministic:
            sine_wavs = sines * uv
        else:
            noise_amp = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0)
            sine_wavs = sines * uv + noise_amp * mx.random.normal(sines.shape, dtype=mx.float32)
        har_src = mx.tanh(sine_wavs @ self.w["gen.src_linear.w"] + self.w["gen.src_linear.b"])
        left = mx.repeat(har_src[:1], 10, axis=0)
        right = mx.repeat(har_src[-1:], 10, axis=0)
        padded = mx.concatenate([left, har_src, right], axis=0)[None]
        real = mx.conv1d(padded, self.w["gen.stft.fwd_r.w"], stride=5, padding=0)
        imag = mx.conv1d(padded, self.w["gen.stft.fwd_i.w"], stride=5, padding=0)
        return _stft_mag_phase(real, imag)

    def _istft(self, xf: mx.array) -> mx.array:
        x0 = xf[0]
        ri = _spec_phase_ri(x0[:, :11], x0[:, 11:])
        frames = (ri @ self.w["gen.istft.mat"]).reshape(ri.shape[0], 4, 5)
        z = mx.zeros((1, 5), dtype=mx.float32)
        out = (
            mx.concatenate([frames[2:, 0], z], axis=0)
            + frames[1:, 1]
            + frames[:-1, 2]
            + mx.concatenate([z, frames[:-2, 3]], axis=0)
        )
        return out.reshape(-1)

    def forward_tokens(
        self,
        tokens: list[int],
        ref_s: mx.array,
        speed: float = 1.0,
        deterministic: bool = False,
    ) -> tuple[mx.array, mx.array]:
        w = self.w
        cw = self.cw
        dt = self.conv_dtype
        ids = mx.array([0, *tokens, 0], dtype=mx.int32)
        T = ids.shape[0]
        s_dec = ref_s[:128]
        s_dur = ref_s[128:]

        bert_out = self._albert(ids)
        d = bert_out @ w["bert_encoder.w"] + w["bert_encoder.b"]
        s_rep = mx.broadcast_to(s_dur[None, :], (T, 128))
        d = mx.concatenate([d, s_rep], axis=-1)
        for i in (0, 2, 4):
            d = self._bilstm(d, f"pred.dur_lstm.{i}")
            d = self._ada_layer_norm(d, s_dur, f"pred.dur_norm.{i + 1}")
            d = mx.concatenate([d, s_rep], axis=-1)
        dur_h = self._bilstm(d, "pred.lstm")
        dur_logits = dur_h @ w["pred.dur_proj.w"] + w["pred.dur_proj.b"]
        pred_dur = mx.maximum(mx.round(mx.sum(mx.sigmoid(dur_logits), axis=-1) / float(speed)), 1.0).astype(mx.int32)

        t_en = w["text.emb"][ids][None]
        for i in range(3):
            t_en = mx.conv1d(t_en, w[f"text.cnn.{i}.w"], stride=1, padding=2) + w[f"text.cnn.{i}.b"]
            t_en = mx.fast.layer_norm(t_en, w[f"text.ln.{i}.w"], w[f"text.ln.{i}.b"], 1e-5)
            t_en = _leaky_relu(t_en, 0.2)
        t_en = self._bilstm(t_en[0], "text.lstm")

        mx.eval(pred_dur, d, t_en)
        dur_np = np.asarray(pred_dur)
        indices = mx.array(np.repeat(np.arange(T, dtype=np.int32), dur_np))

        en = d[indices]
        shared = self._bilstm(en, "pred.shared")[None]
        f0 = shared
        n_curve = shared
        for i in range(3):
            f0 = self._resblk(f0, s_dur, f"pred.F0.{i}", w, mx.float32, i == 1, i == 1)
            n_curve = self._resblk(n_curve, s_dur, f"pred.N.{i}", w, mx.float32, i == 1, i == 1)
        f0_1d = mx.conv1d(f0, w["pred.F0_proj.w"]) + w["pred.F0_proj.b"]
        n_1d = mx.conv1d(n_curve, w["pred.N_proj.w"]) + w["pred.N_proj.b"]

        f0_down = mx.conv1d(f0_1d, w["dec.f0_conv.w"], stride=2, padding=1) + w["dec.f0_conv.b"]
        n_down = mx.conv1d(n_1d, w["dec.n_conv.w"], stride=2, padding=1) + w["dec.n_conv.b"]
        asr = t_en[indices][None]
        if dt != mx.float32:
            asr_c, f0_c, n_c = asr.astype(dt), f0_down.astype(dt), n_down.astype(dt)
        else:
            asr_c, f0_c, n_c = asr, f0_down, n_down
        x = mx.concatenate([asr_c, f0_c, n_c], axis=-1)
        x = self._resblk(x, s_dec, "dec.encode", cw, dt, False, True)
        asr_res = mx.conv1d(asr_c, cw["dec.asr_res.w"]) + cw["dec.asr_res.b"]
        for i in range(4):
            x = mx.concatenate([x, asr_res, f0_c, n_c], axis=-1)
            x = self._resblk(x, s_dec, f"dec.decode.{i}", cw, dt, i == 3, True)

        har = self._source_har(f0_1d[0, :, 0], deterministic)
        har_c = mx.pad(har.astype(dt) if dt != mx.float32 else har, [(0, 0), (0, 0), (0, 10)])
        for i, (stride, n_stride, n_pad) in enumerate(((10, 6, 3), (6, 1, 0))):
            x = _leaky_relu(x, 0.1)
            xs_src = mx.conv1d(har_c, cw[f"gen.noise_convs.{i}.w32"], stride=n_stride, padding=n_pad) + cw[f"gen.noise_convs.{i}.b"]
            xs_src = self._adain_resblock1(xs_src, s_dec, f"gen.noise_res.{i}", 7 if i == 0 else 11)
            x = _conv_t_ola_2x(x, cw[f"gen.ups.{i}.mat"], cw[f"gen.ups.{i}.b"], stride)
            if i == 1:
                x = mx.concatenate([x[:, 1:2, :], x], axis=1)
            x = x + xs_src
            need_direct_stats = self.use_fused_snake and not (self.use_fft_conv and (i == 1 or x.shape[1] >= 4096))
            shared_stats = self._inorm_stats(x) if need_direct_stats else None
            shared_moments = self._chan_moments(x) if self.use_fft_conv else None
            b0 = self._adain_resblock1(x, s_dec, f"gen.resblocks.{i * 3 + 0}", 3, init_stats=shared_stats, init_moments=shared_moments)
            b1 = self._adain_resblock1(x, s_dec, f"gen.resblocks.{i * 3 + 1}", 7, init_stats=shared_stats, init_moments=shared_moments)
            b2 = self._adain_resblock1(x, s_dec, f"gen.resblocks.{i * 3 + 2}", 11, init_stats=shared_stats, init_moments=shared_moments)
            x = (b0 + b1 + b2) * (1.0 / 3.0)

        x = _leaky_relu(x, 0.01)
        x = (mx.conv1d(x, cw["gen.conv_post.w32"], stride=1, padding=3) + cw["gen.conv_post.b32"])[:, :, :22]
        xf = x.astype(mx.float32) if dt != mx.float32 else x
        wav = self._istft(xf)
        return wav, pred_dur

    def create(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        lang: str = "en-us",
        is_phonemes: bool = False,
        trim: bool = True,
        sentence_pause: float = 0.25,
        clause_pause: float = 0.1,
    ) -> tuple[np.ndarray, int]:
        if not 0.5 <= speed <= 2.0:
            raise ValueError(f"Speed should be between 0.5 and 2.0, got {speed}")
        voice_arr = self._voices.get(voice)
        if voice_arr is None:
            raise ValueError(f"Voice {voice} not found in available voices")
        raw_phonemes = text if is_phonemes else self.tokenizer.phonemize(text, lang)
        phonemes = " ".join(raw_phonemes.split())
        batches = split_phonemes(phonemes, MAX_PHONEME_LENGTH)
        if not batches:
            raise ValueError(f"Nothing to synthesize, {text!r} produced no phonemes")

        parts: list[np.ndarray] = []
        last_idx = len(batches) - 1
        for idx, batch in enumerate(batches):
            tokens = self.tokenizer.tokenize(batch, limit=MAX_PHONEME_LENGTH)
            if not tokens:
                raise ValueError(f"No phonemes of {batch!r} are in the model vocabulary")
            ref_s = voice_arr[min(len(tokens), voice_arr.shape[0]) - 1].reshape(-1)
            wav, _ = self.forward_tokens(tokens, ref_s, speed=speed)
            mx.eval(wav)
            audio = np.asarray(wav, dtype=np.float32)
            if not np.all(np.isfinite(audio)):
                raise RuntimeError("non-finite waveform synthesized by MLX backend")
            if trim:
                audio, _ = trim_audio(audio)
                if idx < last_idx:
                    pause = pause_after(batch, sentence_pause, clause_pause)
                    if pause:
                        audio = np.concatenate([audio, np.zeros(int(pause * SAMPLE_RATE), dtype=np.float32)])
            parts.append(audio)
        return (parts[0] if len(parts) == 1 else np.concatenate(parts)), SAMPLE_RATE

    def get_voices(self) -> list[str]:
        return sorted(self._voices.keys())
