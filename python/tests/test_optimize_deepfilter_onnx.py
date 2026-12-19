"""Unit tests for the pure-Python DeepFilterNet3 streaming ONNX optimizer."""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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


# --- Pinned CPU ONNX Runtime C-API harness (zero extra Python deps) ---------

_ORT_API_VERSION = 17
_ORT_LOGGING_LEVEL_ERROR = 3
_ORT_ENABLE_BASIC = 1
_ORT_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1
_ORT_DEVICE_ALLOCATOR = 0
_ORT_MEM_TYPE_DEFAULT = 0


def _running_in_ci() -> bool:
    return os.environ.get("CI", "").strip().lower() not in {"", "0", "false"}


def _ort_library_path() -> Path | None:
    env_path = os.environ.get("ORT_DYLIB_PATH")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate
    lib_dir = REPO_ROOT / "target" / "onnxruntime-cpu" / "lib"
    if sys.platform == "win32":
        candidate = lib_dir / "onnxruntime.dll"
        return candidate if candidate.is_file() else None
    for name in ("libonnxruntime.so.1.23.2", "libonnxruntime.so", "libonnxruntime.so.1"):
        candidate = lib_dir / name
        if candidate.is_file():
            return candidate
    for candidate in sorted(lib_dir.glob("libonnxruntime.so.*")):
        if candidate.is_file():
            return candidate
    return None


class _OrtApiBase(ctypes.Structure):
    pass


_C_FUNC = ctypes.WINFUNCTYPE if sys.platform == "win32" else ctypes.CFUNCTYPE
_GET_API_FN = _C_FUNC(ctypes.c_void_p, ctypes.c_uint32)
_OrtApiBase._fields_ = [("GetApi", _GET_API_FN), ("GetVersionString", _C_FUNC(ctypes.c_char_p))]


class _PinnedOrtRuntime:
    """Minimal ctypes binding over AudioForge's pinned CPU ONNX Runtime library."""

    def __init__(self, lib_path: Path) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        get_base = self._lib.OrtGetApiBase
        get_base.restype = ctypes.POINTER(_OrtApiBase)
        get_base.argtypes = []
        base = get_base().contents
        api_addr = base.GetApi(_ORT_API_VERSION)
        if not api_addr:
            raise RuntimeError(f"OrtGetApiBase()->GetApi({_ORT_API_VERSION}) returned NULL")
        self._vtbl = ctypes.cast(ctypes.c_void_p(api_addr), ctypes.POINTER(ctypes.c_void_p))

        self._get_error_message = self._fn(2, ctypes.c_char_p, [ctypes.c_void_p])
        self._create_env = self._fn(
            3, ctypes.c_void_p, [ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        )
        self._disable_telemetry = self._fn(6, ctypes.c_void_p, [ctypes.c_void_p])
        self._create_session_from_array = self._fn(
            8,
            ctypes.c_void_p,
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
        )
        self._run = self._fn(
            9,
            ctypes.c_void_p,
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ],
        )
        self._create_session_options = self._fn(10, ctypes.c_void_p, [ctypes.POINTER(ctypes.c_void_p)])
        self._set_graph_opt_level = self._fn(23, ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int])
        self._set_intra_op_threads = self._fn(24, ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int])
        self._create_tensor = self._fn(
            49,
            ctypes.c_void_p,
            [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
            ],
        )
        self._get_tensor_data = self._fn(51, ctypes.c_void_p, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)])
        self._get_dims_count = self._fn(61, ctypes.c_void_p, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)])
        self._get_dims = self._fn(
            62, ctypes.c_void_p, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t]
        )
        self._get_tensor_type_and_shape = self._fn(
            65, ctypes.c_void_p, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        )
        self._create_cpu_mem_info = self._fn(
            69, ctypes.c_void_p, [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        )
        self._release_env = self._fn(92, None, [ctypes.c_void_p])
        self._release_status = self._fn(93, None, [ctypes.c_void_p])
        self._release_mem_info = self._fn(94, None, [ctypes.c_void_p])
        self._release_session = self._fn(95, None, [ctypes.c_void_p])
        self._release_value = self._fn(96, None, [ctypes.c_void_p])
        self._release_type_info = self._fn(99, None, [ctypes.c_void_p])
        self._release_session_options = self._fn(100, None, [ctypes.c_void_p])

        self._env: ctypes.c_void_p | None = None
        self._mem: ctypes.c_void_p | None = None
        try:
            env = ctypes.c_void_p()
            self._check(self._create_env(_ORT_LOGGING_LEVEL_ERROR, b"af_test", ctypes.byref(env)))
            self._env = env
            self._check(self._disable_telemetry(self._env))

            mem = ctypes.c_void_p()
            self._check(self._create_cpu_mem_info(_ORT_DEVICE_ALLOCATOR, _ORT_MEM_TYPE_DEFAULT, ctypes.byref(mem)))
            self._mem = mem
        except BaseException:
            self.close()
            raise

    def _fn(self, slot: int, restype: Any, argtypes: list[Any]) -> Any:
        return _C_FUNC(restype, *argtypes)(self._vtbl[slot])

    def _check(self, status: int | None) -> None:
        if status:
            try:
                raw_msg = self._get_error_message(status) or b"<unknown>"
                msg = raw_msg.decode("utf-8", errors="replace")
            finally:
                self._release_status(status)
            raise RuntimeError(f"ONNX Runtime error: {msg}")

    def close(self) -> None:
        if getattr(self, "_mem", None):
            self._release_mem_info(self._mem)
            self._mem = None
        if getattr(self, "_env", None):
            self._release_env(self._env)
            self._env = None

    def run_model(
        self,
        model_bytes: bytes,
        feeds: dict[str, np.ndarray],
        output_names: Sequence[str],
    ) -> list[np.ndarray]:
        with _PinnedOrtSession(self, model_bytes) as sess:
            return sess.run(feeds, output_names)


class _PinnedOrtSession:
    def __init__(self, rt: _PinnedOrtRuntime, model_bytes: bytes) -> None:
        self._rt = rt
        self._sess: ctypes.c_void_p | None = None
        opts = ctypes.c_void_p()
        rt._check(rt._create_session_options(ctypes.byref(opts)))
        try:
            rt._check(rt._set_intra_op_threads(opts, 1))
            rt._check(rt._set_graph_opt_level(opts, _ORT_ENABLE_BASIC))
            buf = ctypes.create_string_buffer(model_bytes, len(model_bytes))
            sess = ctypes.c_void_p()
            rt._check(rt._create_session_from_array(rt._env, buf, len(model_bytes), opts, ctypes.byref(sess)))
            self._sess = sess
        finally:
            rt._release_session_options(opts)

    def __enter__(self) -> _PinnedOrtSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._sess is not None:
            self._rt._release_session(self._sess)
            self._sess = None

    def run(self, feeds: dict[str, np.ndarray], output_names: Sequence[str]) -> list[np.ndarray]:
        rt = self._rt
        assert self._sess is not None
        in_names = list(feeds.keys())
        in_arrays = [np.ascontiguousarray(feeds[k], dtype=np.float32) for k in in_names]
        in_vals = (ctypes.c_void_p * len(in_names))()
        out_vals = (ctypes.c_void_p * len(output_names))()
        try:
            for i, arr in enumerate(in_arrays):
                dims = (ctypes.c_int64 * arr.ndim)(*arr.shape)
                val = ctypes.c_void_p()
                rt._check(
                    rt._create_tensor(
                        rt._mem,
                        arr.ctypes.data,
                        arr.nbytes,
                        dims,
                        arr.ndim,
                        _ORT_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                        ctypes.byref(val),
                    )
                )
                in_vals[i] = val
            c_in_names = (ctypes.c_char_p * len(in_names))(*(n.encode("utf-8") for n in in_names))
            c_out_names = (ctypes.c_char_p * len(output_names))(*(n.encode("utf-8") for n in output_names))
            rt._check(
                rt._run(
                    self._sess,
                    None,
                    c_in_names,
                    in_vals,
                    len(in_names),
                    c_out_names,
                    len(output_names),
                    out_vals,
                )
            )
            results: list[np.ndarray] = []
            for i in range(len(output_names)):
                info = ctypes.c_void_p()
                rt._check(rt._get_tensor_type_and_shape(out_vals[i], ctypes.byref(info)))
                try:
                    ndim = ctypes.c_size_t()
                    rt._check(rt._get_dims_count(info, ctypes.byref(ndim)))
                    dims_buf = (ctypes.c_int64 * ndim.value)()
                    rt._check(rt._get_dims(info, dims_buf, ndim.value))
                    shape = tuple(int(dims_buf[d]) for d in range(ndim.value))
                finally:
                    rt._release_type_info(info)
                data_ptr = ctypes.c_void_p()
                rt._check(rt._get_tensor_data(out_vals[i], ctypes.byref(data_ptr)))
                count = int(np.prod(shape)) if shape else 1
                if count == 0:
                    results.append(np.empty(shape, dtype=np.float32))
                    continue
                if not data_ptr.value:
                    raise RuntimeError(
                        f"ONNX Runtime returned NULL tensor data for output {output_names[i]!r}"
                    )
                raw_view = (ctypes.c_float * count).from_address(int(data_ptr.value))
                results.append(np.ctypeslib.as_array(raw_view).reshape(shape).copy())
            return results
        finally:
            for i in range(len(in_names)):
                if in_vals[i]:
                    rt._release_value(in_vals[i])
            for i in range(len(output_names)):
                if out_vals[i]:
                    rt._release_value(out_vals[i])


def _require_ort_runtime() -> _PinnedOrtRuntime:
    lib_path = _ort_library_path()
    if lib_path is None:
        if _running_in_ci():
            pytest.fail("Pinned CPU ONNX Runtime library must be hydrated in CI")
        pytest.skip("target/onnxruntime-cpu/lib ONNX Runtime library not present")
    return _PinnedOrtRuntime(lib_path)


def test_streaming_rewrite_numerical_equivalence_fp32_and_qint8_in_ort() -> None:
    """Prove frame-by-frame ORT numerical parity for Conv, Einsum->MatMul, and GRU rewrites."""
    rt = _require_ort_runtime()
    try:
        rng = np.random.default_rng(42)
        num_frames = 8
        conv_w = (rng.normal(size=(2, 1, 3, 3)) * 0.4).astype(np.float32)
        ein_w = (rng.normal(size=(2, 2, 2)) * 0.5).astype(np.float32)
        gru_w = (rng.normal(size=(1, 12, 4)) * 0.4).astype(np.float32)
        gru_r = (rng.normal(size=(1, 12, 4)) * 0.4).astype(np.float32)
        gru_b = (rng.normal(size=(1, 24)) * 0.1).astype(np.float32)
        pads = np.array([0, 0, 2, 0, 0, 0, 0, 0], dtype=np.int64)
        # Dynamic batch-T shapes: Conv [1,2,T,2] -> Transpose/Reshape -> [1,T,2,2] -> [T,1,4]
        shape_g = np.array([1, -1, 2, 2], dtype=np.int64)
        shape_gru = np.array([-1, 1, 4], dtype=np.int64)

        graph = opt.GraphProto(
            name="synthetic_parity",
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
                    attribute=[
                        opt.make_attr_ints("kernel_shape", [3, 3]),
                        opt.make_attr_ints("pads", [0, 1, 0, 1]),
                    ],
                ),
                opt.NodeProto(
                    op_type="Transpose",
                    name="tr0",
                    input=["c_out"],
                    output=["c_tr"],
                    attribute=[opt.make_attr_ints("perm", [0, 2, 1, 3])],
                ),
                opt.NodeProto(op_type="Reshape", name="rg", input=["c_tr", "shape_g"], output=["g_in"]),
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
                    attribute=[
                        opt.make_attr_int("hidden_size", 4),
                        opt.make_attr_int("linear_before_reset", 1),
                    ],
                ),
            ],
            input=[opt.make_value_info("x", opt.ONNX_FLOAT, [1, 1, "S", 2])],
            output=[opt.make_value_info("gru_y", opt.ONNX_FLOAT, ["S", 1, 1, 4])],
        )
        raw_bytes = opt.ModelProto(
            ir_version=7,
            opset_import=[opt.OperatorSetIdProto(domain="", version=12)],
            graph=graph,
        ).serialize()

        fp32_bytes, states, _ = opt._optimize_submodel(
            raw_bytes,
            role="df_dec",
            input_shapes={"x": [1, 1, 1, 2]},
            keep_outputs=["gru_y"],
            quantize_gru_qint8=False,
        )
        q8_bytes, q8_states, _ = opt._optimize_submodel(
            raw_bytes,
            role="df_dec",
            input_shapes={"x": [1, 1, 1, 2]},
            keep_outputs=["gru_y"],
            quantize_gru_qint8=True,
        )
        assert q8_states == states
        # Guard against x86_64 non-VNNI vpmaddubsw int16 saturation: symmetric int8 weights
        # paired with uint8 DynamicQuantizeLinear activations must stay within [-63, 63].
        q8_inits = [
            init.to_numpy()
            for init in opt.ModelProto.parse(q8_bytes).graph.initializer
            if init.name.endswith("_W_i8")
        ]
        assert q8_inits, "expected quantized int8 GRU weights"
        for w_q in q8_inits:
            assert int(w_q.min()) >= -63 and int(w_q.max()) <= 63

        seq_x = rng.normal(size=(1, 1, num_frames, 2)).astype(np.float32)
        (ref_y,) = rt.run_model(raw_bytes, {"x": seq_x}, ["gru_y"])
        assert ref_y.shape == (num_frames, 1, 1, 4)

        def _run_streaming(model_bytes: bytes) -> np.ndarray:
            state_map = {s["in"]: np.zeros(s["shape"], dtype=np.float32) for s in states}
            out_names = ["gru_y", *[s["out"] for s in states]]
            frames: list[np.ndarray] = []
            with _PinnedOrtSession(rt, model_bytes) as sess:
                for t in range(num_frames):
                    feeds = {"x": seq_x[:, :, t : t + 1, :], **state_map}
                    outs = sess.run(feeds, out_names)
                    frames.append(outs[0].reshape(1, 1, 4))
                    for s, next_state in zip(states, outs[1:], strict=True):
                        state_map[s["in"]] = next_state
            return np.stack(frames, axis=0)

        stream_fp32 = _run_streaming(fp32_bytes)
        stream_q8 = _run_streaming(q8_bytes)

        # 1. FP32 streaming rewrite must reproduce the unrewritten graph frame-by-frame.
        fp32_max_err = float(np.max(np.abs(stream_fp32 - ref_y)))
        np.testing.assert_allclose(stream_fp32, ref_y, atol=1e-5, rtol=1e-5)
        assert fp32_max_err < 1e-5

        # 2. QInt8 uses a separate quality criterion (finite, high cosine similarity, bounded error).
        assert np.all(np.isfinite(stream_q8))
        flat_ref = ref_y.reshape(-1).astype(np.float64)
        flat_q8 = stream_q8.reshape(-1).astype(np.float64)
        cosine = float(np.dot(flat_ref, flat_q8) / (np.linalg.norm(flat_ref) * np.linalg.norm(flat_q8)))
        rel_l2 = float(np.linalg.norm(flat_q8 - flat_ref) / np.linalg.norm(flat_ref))
        assert cosine > 0.99, f"QInt8 cosine similarity too low: {cosine:.6f}"
        assert rel_l2 < 0.08, f"QInt8 relative L2 error too high: {rel_l2:.6f}"
    finally:
        rt.close()


@pytest.mark.parametrize(
    ("tar_path", "quantize_q8"),
    [
        pytest.param(STD_TAR, False, id="standard_fp32"),
        pytest.param(LL_TAR, False, id="ll_fp32"),
        pytest.param(LL_TAR, True, id="ll_hybrid_qint8"),
    ],
)
def test_real_deepfilternet3_streaming_matches_upstream_onnx_in_ort(
    tar_path: Path, quantize_q8: bool
) -> None:
    """Compare real upstream DeepFilterNet3 ONNX submodels against rewritten streaming graphs."""
    if not tar_path.is_file():
        if _running_in_ci():
            pytest.fail(
                f"Upstream DeepFilterNet3 archive must be hydrated in CI: {tar_path.name}"
            )
        pytest.skip(f"{tar_path.relative_to(REPO_ROOT).as_posix()} not present")
    rt = _require_ort_runtime()
    try:
        afdf_bytes, meta = opt.build_afdf_from_tar(tar_path, quantize_decoders_qint8=quantize_q8)
        _, enc_opt, erb_opt, df_opt = opt.unpack_afdf(afdf_bytes)

        with tarfile.open(tar_path, "r:gz") as tf:
            def _read_member(suffix: str) -> bytes:
                member = next(m for m in tf.getmembers() if m.name.endswith(suffix))
                f = tf.extractfile(member)
                assert f is not None
                return f.read()

            enc_up = _read_member("enc.onnx")
            erb_up = _read_member("erb_dec.onnx")
            df_up = _read_member("df_dec.onnx")

        rng = np.random.default_rng(12345)
        num_frames = 8
        feat_erb = (rng.normal(size=(1, 1, num_frames, 32)) * 0.5).astype(np.float32)
        feat_spec = (rng.normal(size=(1, 2, num_frames, 96)) * 0.25).astype(np.float32)

        # Upstream batch-T reference (exact original ONNX graphs from upstream tarball).
        enc_up_outs = ["e0", "e1", "e2", "e3", "emb", "c0", "lsnr"]
        up_e0, up_e1, up_e2, up_e3, up_emb, up_c0, up_lsnr = rt.run_model(
            enc_up, {"feat_erb": feat_erb, "feat_spec": feat_spec}, enc_up_outs
        )
        (up_m,) = rt.run_model(
            erb_up,
            {"emb": up_emb, "e3": up_e3, "e2": up_e2, "e1": up_e1, "e0": up_e0},
            ["m"],
        )
        (up_coefs,) = rt.run_model(df_up, {"emb": up_emb, "c0": up_c0}, ["coefs"])

        # Rewritten streaming frame-by-frame (T=1 with explicit state carry-over).
        enc_states = {s["in"]: np.zeros(s["shape"], dtype=np.float32) for s in meta["enc_states"]}
        erb_states = {s["in"]: np.zeros(s["shape"], dtype=np.float32) for s in meta["erb_dec_states"]}
        df_states = {s["in"]: np.zeros(s["shape"], dtype=np.float32) for s in meta["df_dec_states"]}

        enc_names = [*enc_up_outs, *[s["out"] for s in meta["enc_states"]]]
        erb_names = ["m", *[s["out"] for s in meta["erb_dec_states"]]]
        df_names = ["coefs", *[s["out"] for s in meta["df_dec_states"]]]

        st_lsnr: list[np.ndarray] = []
        st_m: list[np.ndarray] = []
        st_coefs: list[np.ndarray] = []
        with (
            _PinnedOrtSession(rt, enc_opt) as s_enc,
            _PinnedOrtSession(rt, erb_opt) as s_erb,
            _PinnedOrtSession(rt, df_opt) as s_df,
        ):
            for t in range(num_frames):
                eo = s_enc.run(
                    {
                        "feat_erb": feat_erb[:, :, t : t + 1, :],
                        "feat_spec": feat_spec[:, :, t : t + 1, :],
                        **enc_states,
                    },
                    enc_names,
                )
                e0, e1, e2, e3, emb, c0, lsnr = eo[:7]
                for s, nxt in zip(meta["enc_states"], eo[7:], strict=True):
                    enc_states[s["in"]] = nxt

                erbo = s_erb.run(
                    {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0, **erb_states},
                    erb_names,
                )
                m_t = erbo[0]
                for s, nxt in zip(meta["erb_dec_states"], erbo[1:], strict=True):
                    erb_states[s["in"]] = nxt

                dfo = s_df.run({"emb": emb, "c0": c0, **df_states}, df_names)
                c_t = dfo[0]
                for s, nxt in zip(meta["df_dec_states"], dfo[1:], strict=True):
                    df_states[s["in"]] = nxt

                st_lsnr.append(lsnr)
                st_m.append(m_t)
                st_coefs.append(c_t)

        lsnr_stream = np.concatenate(st_lsnr, axis=1)
        m_stream = np.concatenate(st_m, axis=2)
        coefs_stream = np.concatenate(st_coefs, axis=1)

        assert np.all(np.isfinite(lsnr_stream))
        assert np.all(np.isfinite(m_stream))
        assert np.all(np.isfinite(coefs_stream))

        # Encoder is always FP32 in both standard and hybrid_qint8 variants.
        np.testing.assert_allclose(lsnr_stream, up_lsnr, atol=1e-4, rtol=1e-4)

        if not quantize_q8:
            # FP32 streaming decoders must reproduce upstream batch-T outputs exactly.
            np.testing.assert_allclose(m_stream, up_m, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(coefs_stream, up_coefs, atol=1e-4, rtol=1e-4)
        else:
            # Hybrid QInt8 decoders use a separate quality criterion against FP32 upstream.
            for label, got, ref, min_cos, max_mae in (
                ("erb_mask", m_stream, up_m, 0.995, 0.03),
                ("df_coefs", coefs_stream, up_coefs, 0.985, 0.05),
            ):
                g = got.reshape(-1).astype(np.float64)
                r = ref.reshape(-1).astype(np.float64)
                cos = float(np.dot(g, r) / (np.linalg.norm(g) * np.linalg.norm(r)))
                mae = float(np.mean(np.abs(g - r)))
                assert cos >= min_cos, f"{label} QInt8 cosine {cos:.6f} < {min_cos}"
                assert mae <= max_mae, f"{label} QInt8 MAE {mae:.6f} > {max_mae}"
    finally:
        rt.close()
