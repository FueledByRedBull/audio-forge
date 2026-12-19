"""Unit tests for the pure-Python DeepFilterNet3 streaming ONNX optimizer."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import optimize_deepfilter_onnx as opt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
STD_TAR = REPO_ROOT / "models" / "DeepFilterNet3_onnx.tar.gz"
LL_TAR = REPO_ROOT / "models" / "DeepFilterNet3_ll_onnx.tar.gz"

REQUIRED_META_KEYS = {
    "conv_lookahead",
    "df_dec_states",
    "df_lookahead",
    "df_order",
    "enc_states",
    "erb_dec_states",
    "fft_size",
    "format_version",
    "hop_size",
    "min_nb_erb_freqs",
    "nb_df",
    "nb_erb",
    "norm_alpha",
    "precision",
    "sr",
    "variant",
}


def test_protobuf_roundtrip_all_dtypes_and_unknown_fields() -> None:
    arrays = {
        "f32": np.array([[1.5, -2.25], [3.0, 0.0]], dtype=np.float32),
        "i64": np.array([1, -2, 3000000000], dtype=np.int64),
        "i32": np.array([7, -8], dtype=np.int32),
        "i8": np.array([-127, 0, 127], dtype=np.int8),
        "u8": np.array([0, 42, 255], dtype=np.uint8),
        "b": np.array([True, False], dtype=np.bool_),
    }
    inits = [opt.tensor_from_numpy(name, arr) for name, arr in arrays.items()]
    node = opt.NodeProto(
        op_type="Conv",
        name="conv0",
        input=["x", "f32"],
        output=["y"],
        attribute=[
            opt.make_attr_int("group", 2),
            opt.make_attr_ints("pads", [0, 1, 0, 1]),
            opt.make_attr_float("alpha", 0.25),
            opt.make_attr_string("mode", "constant"),
        ],
        unknown=[(99, 0, 123)],
    )
    graph = opt.GraphProto(
        name="test_graph",
        node=[node],
        initializer=inits,
        input=[opt.make_value_info("x", opt.ONNX_FLOAT, [1, 2, "S", 4])],
        output=[opt.make_value_info("y", opt.ONNX_FLOAT, [1, 2, "S", 4])],
    )
    model = opt.ModelProto(
        ir_version=7,
        producer_name="unit-test",
        opset_import=[opt.OperatorSetIdProto(domain="", version=12)],
        graph=graph,
    )

    encoded = model.serialize()
    decoded = opt.ModelProto.parse(encoded)
    assert decoded.serialize() == encoded

    assert decoded.ir_version == 7
    assert decoded.producer_name == "unit-test"
    assert len(decoded.opset_import) == 1 and decoded.opset_import[0].version == 12
    assert opt.value_info_shape(decoded.graph.input[0]) == [1, 2, "S", 4]
    assert decoded.graph.node[0].unknown == [(99, 0, 123)]
    pads_attr = decoded.graph.node[0].get_attr("pads")
    mode_attr = decoded.graph.node[0].get_attr("mode")
    alpha_attr = decoded.graph.node[0].get_attr("alpha")
    assert pads_attr is not None and pads_attr.ints == [0, 1, 0, 1]
    assert mode_attr is not None and mode_attr.s == b"constant"
    assert alpha_attr is not None and alpha_attr.f == pytest.approx(0.25)

    decoded_inits = {t.name: t.to_numpy() for t in decoded.graph.initializer}
    for name, expected in arrays.items():
        np.testing.assert_array_equal(decoded_inits[name], expected)


def test_afdf_pack_unpack_determinism_and_validation() -> None:
    meta = {"format_version": 1, "variant": "ll", "sr": 48000, "a": [1, 2]}
    enc, erb, df = b"ENC1", b"ERB22", b"DF333"
    blob1 = opt.pack_afdf(meta, enc, erb, df)
    blob2 = opt.pack_afdf(dict(reversed(list(meta.items()))), enc, erb, df)
    assert blob1 == blob2
    assert blob1[:8] == opt.AFDF_MAGIC

    (meta_len,) = struct.unpack_from("<I", blob1, 8)
    raw_json = blob1[12 : 12 + meta_len].decode("utf-8")
    assert raw_json == json.dumps(meta, separators=(",", ":"), sort_keys=True)

    u_meta, u_enc, u_erb, u_df = opt.unpack_afdf(blob1)
    assert u_meta == meta
    assert (u_enc, u_erb, u_df) == (enc, erb, df)

    with pytest.raises(ValueError, match="magic"):
        opt.unpack_afdf(b"BAD!" + blob1[4:])
    with pytest.raises(ValueError, match="Trailing"):
        opt.unpack_afdf(blob1 + b"\x00")


def test_synthetic_temporal_conv_einsum_gru_and_qint8() -> None:
    rng = np.random.default_rng(7)
    conv_w = rng.normal(size=(2, 1, 3, 3)).astype(np.float32)
    ein_w = rng.normal(size=(2, 2, 2)).astype(np.float32)
    gru_w = rng.normal(size=(1, 12, 4)).astype(np.float32)
    gru_r = rng.normal(size=(1, 12, 4)).astype(np.float32)
    gru_b = rng.normal(size=(1, 24)).astype(np.float32)
    pads = np.array([0, 0, 2, 0, 0, 0, 0, 0], dtype=np.int64)
    shape_g = np.array([1, 1, 2, 2], dtype=np.int64)
    shape_gru = np.array([1, 1, 4], dtype=np.int64)

    graph = opt.GraphProto(
        name="synthetic",
        initializer=[
            opt.tensor_from_numpy("pads", pads),
            opt.tensor_from_numpy("conv_w", conv_w),
            opt.tensor_from_numpy("shape_g", shape_g),
            opt.tensor_from_numpy("ein_w", ein_w),
            opt.tensor_from_numpy("shape_gru", shape_gru),
            opt.tensor_from_numpy("gru_w", gru_w),
            opt.tensor_from_numpy("gru_r", gru_r),
            opt.tensor_from_numpy("gru_b", gru_b),
        ],
        node=[
            opt.NodeProto(op_type="Pad", name="pad0", input=["x", "pads"], output=["x_pad"]),
            opt.NodeProto(
                op_type="Conv",
                name="conv0",
                input=["x_pad", "conv_w"],
                output=["c_out"],
                attribute=[opt.make_attr_ints("kernel_shape", [3, 3]), opt.make_attr_ints("pads", [0, 1, 0, 1])],
            ),
            opt.NodeProto(op_type="Reshape", name="rg", input=["c_out", "shape_g"], output=["g_in"]),
            opt.NodeProto(
                op_type="Einsum",
                name="ein0",
                input=["g_in", "ein_w"],
                output=["g_out"],
                attribute=[opt.make_attr_string("equation", "btgi,gih->btgh")],
            ),
            opt.NodeProto(op_type="Reshape", name="rgr", input=["g_out", "shape_gru"], output=["gru_in"]),
            opt.NodeProto(
                op_type="GRU",
                name="gru0",
                input=["gru_in", "gru_w", "gru_r", "gru_b"],
                output=["gru_y", "gru_yh"],
                attribute=[opt.make_attr_int("hidden_size", 4), opt.make_attr_int("linear_before_reset", 1)],
            ),
        ],
        input=[opt.make_value_info("x", opt.ONNX_FLOAT, [1, 1, "S", 2])],
        output=[opt.make_value_info("gru_y", opt.ONNX_FLOAT, [1, 1, 1, 4])],
    )
    model = opt.ModelProto(
        ir_version=7,
        opset_import=[opt.OperatorSetIdProto(domain="", version=12)],
        graph=graph,
    )
    raw = model.serialize()

    fp32_bytes, states, la = opt._optimize_submodel(
        raw, role="df_dec", input_shapes={"x": [1, 1, 1, 2]}, keep_outputs=["gru_y"], quantize_gru_qint8=False
    )
    assert la == 0
    assert [s["in"] for s in states] == ["conv_buf_0", "gru_h_0"]
    assert states[0]["shape"] == [1, 1, 2, 2]
    assert states[1]["shape"] == [1, 4]
    fp32_ops = {n.op_type for n in opt.ModelProto.parse(fp32_bytes).graph.node}
    assert "Pad" not in fp32_ops
    assert "Einsum" not in fp32_ops
    assert "GRU" not in fp32_ops
    assert {"Concat", "Slice", "MatMul", "Split", "Sigmoid", "Tanh"}.issubset(fp32_ops)

    q8_bytes, q8_states, _ = opt._optimize_submodel(
        raw, role="df_dec", input_shapes={"x": [1, 1, 1, 2]}, keep_outputs=["gru_y"], quantize_gru_qint8=True
    )
    assert q8_states == states
    q8_ops = {n.op_type for n in opt.ModelProto.parse(q8_bytes).graph.node}
    assert {"DynamicQuantizeLinear", "MatMulInteger", "Cast"}.issubset(q8_ops)


@pytest.mark.skipif(not STD_TAR.is_file(), reason="models/DeepFilterNet3_onnx.tar.gz not present")
def test_build_afdf_std_deterministic_and_schema() -> None:
    b1, meta = opt.build_afdf_from_tar(STD_TAR, quantize_decoders_qint8=False)
    b2, _ = opt.build_afdf_from_tar(STD_TAR, quantize_decoders_qint8=False)
    assert b1 == b2
    assert set(meta.keys()) == REQUIRED_META_KEYS
    assert meta["variant"] == "standard"
    assert meta["precision"] == "fp32"
    assert meta["conv_lookahead"] == 2
    assert meta["df_lookahead"] == 2
    assert meta["df_order"] == 5
    assert meta["sr"] == 48000

    u_meta, enc_b, erb_b, df_b = opt.unpack_afdf(b1)
    assert u_meta == meta
    enc_g = opt.ModelProto.parse(enc_b).graph
    erb_g = opt.ModelProto.parse(erb_b).graph
    df_g = opt.ModelProto.parse(df_b).graph
    assert [vi.name for vi in enc_g.input[:2]] == ["feat_erb", "feat_spec"]
    assert [vi.name for vi in enc_g.output[:7]] == ["e0", "e1", "e2", "e3", "emb", "c0", "lsnr"]
    assert [vi.name for vi in erb_g.input[:5]] == ["emb", "e3", "e2", "e1", "e0"]
    assert erb_g.output[0].name == "m"
    assert [vi.name for vi in df_g.input[:2]] == ["emb", "c0"]
    assert df_g.output[0].name == "coefs"
    assert opt.value_info_shape(df_g.output[0]) == [1, 1, 96, 10]


@pytest.mark.skipif(not LL_TAR.is_file(), reason="models/DeepFilterNet3_ll_onnx.tar.gz not present")
def test_build_afdf_ll_hybrid_keeps_encoder_fp32() -> None:
    fp32_b, fp32_meta = opt.build_afdf_from_tar(LL_TAR, quantize_decoders_qint8=False)
    q8_b, q8_meta = opt.build_afdf_from_tar(LL_TAR, quantize_decoders_qint8=True)
    assert set(q8_meta.keys()) == REQUIRED_META_KEYS
    assert q8_meta["variant"] == "ll"
    assert q8_meta["precision"] == "hybrid_qint8"
    assert fp32_meta["conv_lookahead"] == 0
    assert fp32_meta["df_lookahead"] == 0

    _, enc_fp, erb_fp, df_fp = opt.unpack_afdf(fp32_b)
    _, enc_q8, erb_q8, df_q8 = opt.unpack_afdf(q8_b)
    assert enc_q8 == enc_fp
    assert len(erb_q8) < len(erb_fp)
    assert len(df_q8) < len(df_fp)
    assert "DynamicQuantizeLinear" in {n.op_type for n in opt.ModelProto.parse(erb_q8).graph.node}
    assert "MatMulInteger" in {n.op_type for n in opt.ModelProto.parse(df_q8).graph.node}
    assert "DynamicQuantizeLinear" not in {n.op_type for n in opt.ModelProto.parse(enc_q8).graph.node}
