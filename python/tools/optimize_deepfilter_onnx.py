"""Pure-Python DeepFilterNet3 streaming ONNX graph optimizer & AFDF v1 packer.

Converts upstream ``DeepFilterNet3_onnx.tar.gz`` (Standard) and
``DeepFilterNet3_ll_onnx.tar.gz`` (LowLatency) archives into deterministic
``AFDF`` v1 bundles containing single-frame (``S=1``) streaming ONNX graphs
with explicit ring-buffer and GRU hidden-state I/O (equivalent to
``tract_pulse``).

Dependency rule: uses ONLY Python stdlib + ``numpy`` (no ``onnx``,
``protobuf``, or ``onnxruntime``).
"""

from __future__ import annotations

import argparse
import configparser
import io
import json
import math
import struct
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Minimal ONNX protobuf wire-format codec
# ---------------------------------------------------------------------------

# ONNX TensorProto.DataType enum values
ONNX_FLOAT = 1
ONNX_UINT8 = 2
ONNX_INT8 = 3
ONNX_INT32 = 6
ONNX_INT64 = 7
ONNX_STRING = 8
ONNX_BOOL = 9
ONNX_DOUBLE = 11

# ONNX AttributeProto.AttributeType enum values
ATTR_UNDEFINED = 0
ATTR_FLOAT = 1
ATTR_INT = 2
ATTR_STRING = 3
ATTR_TENSOR = 4
ATTR_GRAPH = 5
ATTR_FLOATS = 6
ATTR_INTS = 7
ATTR_STRINGS = 8
ATTR_TENSORS = 9
ATTR_GRAPHS = 10

_ONNX_TO_NP: dict[int, np.dtype[Any]] = {
    ONNX_FLOAT: np.dtype("<f4"),
    ONNX_UINT8: np.dtype("u1"),
    ONNX_INT8: np.dtype("i1"),
    ONNX_INT32: np.dtype("<i4"),
    ONNX_INT64: np.dtype("<i8"),
    ONNX_BOOL: np.dtype("?"),
    ONNX_DOUBLE: np.dtype("<f8"),
}

_NP_TO_ONNX: dict[str, int] = {
    "float32": ONNX_FLOAT,
    "uint8": ONNX_UINT8,
    "int8": ONNX_INT8,
    "int32": ONNX_INT32,
    "int64": ONNX_INT64,
    "bool": ONNX_BOOL,
    "float64": ONNX_DOUBLE,
}

AFDF_MAGIC = b"AFDF\x00\x01\x00\x00"
AFDF_FORMAT_VERSION = 1

RawField = tuple[int, int, Any]


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed protobuf varint")


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _as_i64(val: int) -> int:
    return val - (1 << 64) if val >= (1 << 63) else val


def _iter_fields(buf: bytes) -> list[RawField]:
    pos = 0
    end = len(buf)
    fields: list[RawField] = []
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
        elif wire_type == 1:
            val = buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            val = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
        if pos > end:
            raise ValueError("Truncated protobuf field")
        fields.append((field_num, wire_type, val))
    return fields


def _encode_field_bytes(field_num: int, wire_type: int, val: Any) -> bytes:
    tag = _encode_varint((field_num << 3) | wire_type)
    if wire_type == 0:
        return tag + _encode_varint(int(val))
    if wire_type == 1:
        assert isinstance(val, (bytes, bytearray)) and len(val) == 8
        return tag + bytes(val)
    if wire_type == 2:
        data = val if isinstance(val, (bytes, bytearray)) else val.encode("utf-8")
        return tag + _encode_varint(len(data)) + bytes(data)
    if wire_type == 5:
        assert isinstance(val, (bytes, bytearray)) and len(val) == 4
        return tag + bytes(val)
    raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _encode_str(field_num: int, s: str) -> bytes:
    return _encode_field_bytes(field_num, 2, s.encode("utf-8"))


def _encode_bytes(field_num: int, b: bytes) -> bytes:
    return _encode_field_bytes(field_num, 2, b)


def _encode_int(field_num: int, v: int) -> bytes:
    return _encode_field_bytes(field_num, 0, v)


def _encode_float(field_num: int, v: float) -> bytes:
    return _encode_field_bytes(field_num, 5, struct.pack("<f", float(v)))


def _encode_packed_ints(field_num: int, vals: list[int]) -> bytes:
    buf = b"".join(_encode_varint(int(v)) for v in vals)
    return _encode_bytes(field_num, buf)


def _decode_packed_ints(buf: bytes) -> list[int]:
    pos = 0
    end = len(buf)
    out: list[int] = []
    while pos < end:
        v, pos = _read_varint(buf, pos)
        out.append(_as_i64(v))
    return out


# ---------------------------------------------------------------------------
# ONNX protobuf message dataclasses
# ---------------------------------------------------------------------------


@dataclass
class OperatorSetIdProto:
    domain: str = ""
    version: int = 12
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> OperatorSetIdProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                obj.domain = v.decode("utf-8")
            elif fn == 2:
                obj.version = _as_i64(v)
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts: list[bytes] = []
        if self.domain:
            parts.append(_encode_str(1, self.domain))
        parts.append(_encode_int(2, self.version))
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)


@dataclass
class DimensionProto:
    dim_value: int | None = None
    dim_param: str | None = None
    denotation: str = ""
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> DimensionProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                obj.dim_value = _as_i64(v)
            elif fn == 2:
                obj.dim_param = v.decode("utf-8")
            elif fn == 3:
                obj.denotation = v.decode("utf-8")
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts: list[bytes] = []
        if self.dim_value is not None:
            parts.append(_encode_int(1, self.dim_value))
        elif self.dim_param is not None:
            parts.append(_encode_str(2, self.dim_param))
        if self.denotation:
            parts.append(_encode_str(3, self.denotation))
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)


@dataclass
class TensorShapeProto:
    dims: list[DimensionProto] = field(default_factory=list)
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> TensorShapeProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                obj.dims.append(DimensionProto.parse(v))
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts = [_encode_bytes(1, d.serialize()) for d in self.dims]
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)


@dataclass
class TypeProto:
    elem_type: int = 0
    shape: TensorShapeProto | None = None
    denotation: str = ""
    unknown_tensor: list[RawField] = field(default_factory=list)
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> TypeProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                for fn2, wt2, v2 in _iter_fields(v):
                    if fn2 == 1:
                        obj.elem_type = _as_i64(v2)
                    elif fn2 == 2:
                        obj.shape = TensorShapeProto.parse(v2)
                    else:
                        obj.unknown_tensor.append((fn2, wt2, v2))
            elif fn == 6:
                obj.denotation = v.decode("utf-8")
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts: list[bytes] = []
        if self.elem_type or self.shape is not None or self.unknown_tensor:
            t_parts: list[bytes] = []
            if self.elem_type:
                t_parts.append(_encode_int(1, self.elem_type))
            if self.shape is not None:
                t_parts.append(_encode_bytes(2, self.shape.serialize()))
            for fn, wt, v in self.unknown_tensor:
                t_parts.append(_encode_field_bytes(fn, wt, v))
            parts.append(_encode_bytes(1, b"".join(t_parts)))
        if self.denotation:
            parts.append(_encode_str(6, self.denotation))
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)


@dataclass
class ValueInfoProto:
    name: str = ""
    type: TypeProto | None = None
    doc_string: str = ""
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> ValueInfoProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                obj.name = v.decode("utf-8")
            elif fn == 2:
                obj.type = TypeProto.parse(v)
            elif fn == 3:
                obj.doc_string = v.decode("utf-8")
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts: list[bytes] = []
        if self.name:
            parts.append(_encode_str(1, self.name))
        if self.type is not None:
            parts.append(_encode_bytes(2, self.type.serialize()))
        if self.doc_string:
            parts.append(_encode_str(3, self.doc_string))
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)


def make_value_info(name: str, elem_type: int, shape: Sequence[int | str]) -> ValueInfoProto:
    dims = [
        DimensionProto(dim_value=d) if isinstance(d, int) else DimensionProto(dim_param=d)
        for d in shape
    ]
    return ValueInfoProto(
        name=name,
        type=TypeProto(elem_type=elem_type, shape=TensorShapeProto(dims=dims)),
    )


def value_info_shape(vi: ValueInfoProto) -> list[int | str | None]:
    if vi.type is None or vi.type.shape is None:
        return []
    out: list[int | str | None] = []
    for d in vi.type.shape.dims:
        if d.dim_value is not None:
            out.append(d.dim_value)
        elif d.dim_param is not None:
            out.append(d.dim_param)
        else:
            out.append(None)
    return out


@dataclass
class TensorProto:
    dims: list[int] = field(default_factory=list)
    data_type: int = 0
    float_data: list[float] = field(default_factory=list)
    int32_data: list[int] = field(default_factory=list)
    string_data: list[bytes] = field(default_factory=list)
    int64_data: list[int] = field(default_factory=list)
    name: str = ""
    raw_data: bytes = b""
    double_data: list[float] = field(default_factory=list)
    uint64_data: list[int] = field(default_factory=list)
    doc_string: str = ""
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> TensorProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                if wt == 2:
                    obj.dims.extend(_decode_packed_ints(v))
                else:
                    obj.dims.append(_as_i64(v))
            elif fn == 2:
                obj.data_type = _as_i64(v)
            elif fn == 4:
                if wt == 2:
                    obj.float_data.extend(struct.unpack(f"<{len(v) // 4}f", v))
                else:
                    obj.float_data.append(struct.unpack("<f", v)[0])
            elif fn == 5:
                if wt == 2:
                    obj.int32_data.extend(_decode_packed_ints(v))
                else:
                    obj.int32_data.append(_as_i64(v))
            elif fn == 6:
                obj.string_data.append(v)
            elif fn == 7:
                if wt == 2:
                    obj.int64_data.extend(_decode_packed_ints(v))
                else:
                    obj.int64_data.append(_as_i64(v))
            elif fn == 8:
                obj.name = v.decode("utf-8")
            elif fn == 9:
                obj.raw_data = v
            elif fn == 10:
                if wt == 2:
                    obj.double_data.extend(struct.unpack(f"<{len(v) // 8}d", v))
                else:
                    obj.double_data.append(struct.unpack("<d", v)[0])
            elif fn == 11:
                if wt == 2:
                    obj.uint64_data.extend(
                        _decode_packed_ints(v)  # reinterpreted below if needed
                    )
                else:
                    obj.uint64_data.append(int(v))
            elif fn == 12:
                obj.doc_string = v.decode("utf-8")
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts: list[bytes] = []
        for d in self.dims:
            parts.append(_encode_int(1, d))
        if self.data_type:
            parts.append(_encode_int(2, self.data_type))
        if self.float_data:
            parts.append(_encode_bytes(4, struct.pack(f"<{len(self.float_data)}f", *self.float_data)))
        if self.int32_data:
            parts.append(_encode_packed_ints(5, self.int32_data))
        for s in self.string_data:
            parts.append(_encode_bytes(6, s))
        if self.int64_data:
            parts.append(_encode_packed_ints(7, self.int64_data))
        if self.name:
            parts.append(_encode_str(8, self.name))
        if self.raw_data:
            parts.append(_encode_bytes(9, self.raw_data))
        if self.double_data:
            parts.append(
                _encode_bytes(10, struct.pack(f"<{len(self.double_data)}d", *self.double_data))
            )
        if self.uint64_data:
            parts.append(_encode_packed_ints(11, self.uint64_data))
        if self.doc_string:
            parts.append(_encode_str(12, self.doc_string))
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)

    def to_numpy(self) -> np.ndarray:
        dtype = _ONNX_TO_NP.get(self.data_type)
        if dtype is None:
            raise ValueError(f"Unsupported TensorProto data_type={self.data_type} for {self.name}")
        shape = tuple(self.dims)
        if self.raw_data:
            return np.frombuffer(self.raw_data, dtype=dtype).copy().reshape(shape)
        if self.data_type == ONNX_FLOAT and self.float_data:
            return np.asarray(self.float_data, dtype=np.float32).reshape(shape)
        if self.data_type == ONNX_INT64 and self.int64_data:
            return np.asarray(self.int64_data, dtype=np.int64).reshape(shape)
        if self.data_type in (ONNX_INT32, ONNX_UINT8, ONNX_INT8, ONNX_BOOL) and self.int32_data:
            return np.asarray(self.int32_data, dtype=dtype).reshape(shape)
        if self.data_type == ONNX_DOUBLE and self.double_data:
            return np.asarray(self.double_data, dtype=np.float64).reshape(shape)
        # Empty tensor
        return np.empty(shape, dtype=dtype)


def tensor_from_numpy(name: str, arr: np.ndarray) -> TensorProto:
    dt_name = arr.dtype.name
    onnx_dt = _NP_TO_ONNX.get(dt_name)
    if onnx_dt is None:
        raise ValueError(f"Unsupported numpy dtype {dt_name}")
    contig = np.ascontiguousarray(arr, dtype=_ONNX_TO_NP[onnx_dt])
    return TensorProto(
        name=name,
        dims=[int(d) for d in contig.shape],
        data_type=onnx_dt,
        raw_data=contig.tobytes(),
    )


@dataclass
class AttributeProto:
    name: str = ""
    f: float | None = None
    i: int | None = None
    s: bytes | None = None
    t: TensorProto | None = None
    g: GraphProto | None = None
    floats: list[float] = field(default_factory=list)
    ints: list[int] = field(default_factory=list)
    strings: list[bytes] = field(default_factory=list)
    tensors: list[TensorProto] = field(default_factory=list)
    graphs: list[GraphProto] = field(default_factory=list)
    doc_string: str = ""
    type: int = ATTR_UNDEFINED
    ref_attr_name: str = ""
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> AttributeProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                obj.name = v.decode("utf-8")
            elif fn == 2:
                obj.f = struct.unpack("<f", v)[0]
            elif fn == 3:
                obj.i = _as_i64(v)
            elif fn == 4:
                obj.s = bytes(v)
            elif fn == 5:
                obj.t = TensorProto.parse(v)
            elif fn == 6:
                obj.g = GraphProto.parse(v)
            elif fn == 7:
                if wt == 2:
                    obj.floats.extend(struct.unpack(f"<{len(v) // 4}f", v))
                else:
                    obj.floats.append(struct.unpack("<f", v)[0])
            elif fn == 8:
                if wt == 2:
                    obj.ints.extend(_decode_packed_ints(v))
                else:
                    obj.ints.append(_as_i64(v))
            elif fn == 9:
                obj.strings.append(bytes(v))
            elif fn == 10:
                obj.tensors.append(TensorProto.parse(v))
            elif fn == 11:
                obj.graphs.append(GraphProto.parse(v))
            elif fn == 13:
                obj.doc_string = v.decode("utf-8")
            elif fn == 20:
                obj.type = _as_i64(v)
            elif fn == 21:
                obj.ref_attr_name = v.decode("utf-8")
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts: list[bytes] = []
        if self.name:
            parts.append(_encode_str(1, self.name))
        if self.f is not None:
            parts.append(_encode_float(2, self.f))
        if self.i is not None:
            parts.append(_encode_int(3, self.i))
        if self.s is not None:
            parts.append(_encode_bytes(4, self.s))
        if self.t is not None:
            parts.append(_encode_bytes(5, self.t.serialize()))
        if self.g is not None:
            parts.append(_encode_bytes(6, self.g.serialize()))
        for fv in self.floats:
            parts.append(_encode_float(7, fv))
        for iv in self.ints:
            parts.append(_encode_int(8, iv))
        for sv in self.strings:
            parts.append(_encode_bytes(9, sv))
        for tv in self.tensors:
            parts.append(_encode_bytes(10, tv.serialize()))
        for gv in self.graphs:
            parts.append(_encode_bytes(11, gv.serialize()))
        if self.doc_string:
            parts.append(_encode_str(13, self.doc_string))
        if self.type != ATTR_UNDEFINED:
            parts.append(_encode_int(20, self.type))
        if self.ref_attr_name:
            parts.append(_encode_str(21, self.ref_attr_name))
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)


def make_attr_int(name: str, val: int) -> AttributeProto:
    return AttributeProto(name=name, i=int(val), type=ATTR_INT)


def make_attr_ints(name: str, vals: list[int]) -> AttributeProto:
    return AttributeProto(name=name, ints=[int(v) for v in vals], type=ATTR_INTS)


def make_attr_float(name: str, val: float) -> AttributeProto:
    return AttributeProto(name=name, f=float(val), type=ATTR_FLOAT)


def make_attr_string(name: str, val: str) -> AttributeProto:
    return AttributeProto(name=name, s=val.encode("utf-8"), type=ATTR_STRING)


def make_attr_tensor(name: str, tensor: TensorProto) -> AttributeProto:
    return AttributeProto(name=name, t=tensor, type=ATTR_TENSOR)


@dataclass
class NodeProto:
    input: list[str] = field(default_factory=list)
    output: list[str] = field(default_factory=list)
    name: str = ""
    op_type: str = ""
    attribute: list[AttributeProto] = field(default_factory=list)
    doc_string: str = ""
    domain: str = ""
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> NodeProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                obj.input.append(v.decode("utf-8"))
            elif fn == 2:
                obj.output.append(v.decode("utf-8"))
            elif fn == 3:
                obj.name = v.decode("utf-8")
            elif fn == 4:
                obj.op_type = v.decode("utf-8")
            elif fn == 5:
                obj.attribute.append(AttributeProto.parse(v))
            elif fn == 6:
                obj.doc_string = v.decode("utf-8")
            elif fn == 7:
                obj.domain = v.decode("utf-8")
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts: list[bytes] = []
        for s in self.input:
            parts.append(_encode_str(1, s))
        for s in self.output:
            parts.append(_encode_str(2, s))
        if self.name:
            parts.append(_encode_str(3, self.name))
        if self.op_type:
            parts.append(_encode_str(4, self.op_type))
        for a in self.attribute:
            parts.append(_encode_bytes(5, a.serialize()))
        if self.doc_string:
            parts.append(_encode_str(6, self.doc_string))
        if self.domain:
            parts.append(_encode_str(7, self.domain))
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)

    def get_attr(self, name: str) -> AttributeProto | None:
        for a in self.attribute:
            if a.name == name:
                return a
        return None

    def set_attr(self, attr: AttributeProto) -> None:
        for idx, existing in enumerate(self.attribute):
            if existing.name == attr.name:
                self.attribute[idx] = attr
                return
        self.attribute.append(attr)


@dataclass
class GraphProto:
    node: list[NodeProto] = field(default_factory=list)
    name: str = ""
    initializer: list[TensorProto] = field(default_factory=list)
    doc_string: str = ""
    input: list[ValueInfoProto] = field(default_factory=list)
    output: list[ValueInfoProto] = field(default_factory=list)
    value_info: list[ValueInfoProto] = field(default_factory=list)
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> GraphProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                obj.node.append(NodeProto.parse(v))
            elif fn == 2:
                obj.name = v.decode("utf-8")
            elif fn == 5:
                obj.initializer.append(TensorProto.parse(v))
            elif fn == 10:
                obj.doc_string = v.decode("utf-8")
            elif fn == 11:
                obj.input.append(ValueInfoProto.parse(v))
            elif fn == 12:
                obj.output.append(ValueInfoProto.parse(v))
            elif fn == 13:
                obj.value_info.append(ValueInfoProto.parse(v))
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts: list[bytes] = []
        for n in self.node:
            parts.append(_encode_bytes(1, n.serialize()))
        if self.name:
            parts.append(_encode_str(2, self.name))
        for init in self.initializer:
            parts.append(_encode_bytes(5, init.serialize()))
        if self.doc_string:
            parts.append(_encode_str(10, self.doc_string))
        for vi in self.input:
            parts.append(_encode_bytes(11, vi.serialize()))
        for vi in self.output:
            parts.append(_encode_bytes(12, vi.serialize()))
        for vi in self.value_info:
            parts.append(_encode_bytes(13, vi.serialize()))
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)


@dataclass
class ModelProto:
    ir_version: int = 7
    producer_name: str = ""
    producer_version: str = ""
    domain: str = ""
    model_version: int = 0
    doc_string: str = ""
    graph: GraphProto = field(default_factory=GraphProto)
    opset_import: list[OperatorSetIdProto] = field(default_factory=list)
    unknown: list[RawField] = field(default_factory=list)

    @classmethod
    def parse(cls, buf: bytes) -> ModelProto:
        obj = cls()
        for fn, wt, v in _iter_fields(buf):
            if fn == 1:
                obj.ir_version = _as_i64(v)
            elif fn == 2:
                obj.producer_name = v.decode("utf-8")
            elif fn == 3:
                obj.producer_version = v.decode("utf-8")
            elif fn == 4:
                obj.domain = v.decode("utf-8")
            elif fn == 5:
                obj.model_version = _as_i64(v)
            elif fn == 6:
                obj.doc_string = v.decode("utf-8")
            elif fn == 7:
                obj.graph = GraphProto.parse(v)
            elif fn == 8:
                obj.opset_import.append(OperatorSetIdProto.parse(v))
            else:
                obj.unknown.append((fn, wt, v))
        return obj

    def serialize(self) -> bytes:
        parts: list[bytes] = []
        if self.ir_version:
            parts.append(_encode_int(1, self.ir_version))
        if self.producer_name:
            parts.append(_encode_str(2, self.producer_name))
        if self.producer_version:
            parts.append(_encode_str(3, self.producer_version))
        if self.domain:
            parts.append(_encode_str(4, self.domain))
        if self.model_version:
            parts.append(_encode_int(5, self.model_version))
        if self.doc_string:
            parts.append(_encode_str(6, self.doc_string))
        parts.append(_encode_bytes(7, self.graph.serialize()))
        for op in self.opset_import:
            parts.append(_encode_bytes(8, op.serialize()))
        for fn, wt, v in self.unknown:
            parts.append(_encode_field_bytes(fn, wt, v))
        return b"".join(parts)


# ---------------------------------------------------------------------------
# Graph helpers: constant lifting, folding, shape inference, DCE
# ---------------------------------------------------------------------------


def _lift_constants_to_initializers(graph: GraphProto) -> None:
    """Convert ``Constant`` nodes into graph initializers."""
    new_nodes: list[NodeProto] = []
    existing = {t.name for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            t_attr = node.get_attr("value")
            if t_attr is not None and t_attr.t is not None:
                out_name = node.output[0]
                if out_name not in existing:
                    tp = TensorProto.parse(t_attr.t.serialize())
                    tp.name = out_name
                    graph.initializer.append(tp)
                    existing.add(out_name)
                continue
        new_nodes.append(node)
    graph.node = new_nodes


def _onnx_dtype_to_np(dt: int) -> np.dtype[Any]:
    if dt not in _ONNX_TO_NP:
        raise ValueError(f"Unsupported ONNX dtype {dt}")
    return _ONNX_TO_NP[dt]


def _eval_constant_node(
    node: NodeProto,
    consts: dict[str, np.ndarray],
    shapes: dict[str, list[int]],
) -> np.ndarray | None:
    """Evaluate a node whose inputs are all compile-time constants or known shapes."""
    op = node.op_type
    if op == "Shape":
        if len(node.input) == 1 and node.input[0] in shapes:
            return np.asarray(shapes[node.input[0]], dtype=np.int64)
        if len(node.input) == 1 and node.input[0] in consts:
            return np.asarray(consts[node.input[0]].shape, dtype=np.int64)
        return None
    if op == "ConstantOfShape":
        if len(node.input) == 1 and node.input[0] in consts:
            shape = tuple(int(x) for x in consts[node.input[0]].reshape(-1))
            val_attr = node.get_attr("value")
            if val_attr is not None and val_attr.t is not None:
                fill_arr = val_attr.t.to_numpy()
                fill = fill_arr.reshape(-1)[0]
                dtype = fill_arr.dtype
            else:
                fill = np.float32(0.0)
                dtype = np.dtype("<f4")
            return np.full(shape, fill, dtype=dtype)
        return None

    # All remaining foldable ops require all non-empty inputs to be constant
    if any(inp != "" and inp not in consts for inp in node.input):
        return None

    args = [consts[inp] if inp != "" else None for inp in node.input]
    if op == "Gather":
        if args[0] is None or args[1] is None:
            return None
        axis_a = node.get_attr("axis")
        axis = axis_a.i if axis_a and axis_a.i is not None else 0
        return np.take(args[0], args[1], axis=axis)
    if op == "Concat":
        axis_a = node.get_attr("axis")
        axis = axis_a.i if axis_a and axis_a.i is not None else 0
        return np.concatenate([a for a in args if a is not None], axis=axis)
    if op == "Reshape":
        if args[0] is None or args[1] is None:
            return None
        shape = tuple(int(x) for x in args[1].reshape(-1))
        return np.reshape(args[0], shape)
    if op == "Transpose":
        if args[0] is None:
            return None
        perm_a = node.get_attr("perm")
        perm = tuple(perm_a.ints) if perm_a and perm_a.ints else None
        return np.transpose(args[0], axes=perm)
    if op == "Unsqueeze":
        arr = args[0]
        if arr is None:
            return None
        axes_a = node.get_attr("axes")
        if axes_a and axes_a.ints:
            axes = sorted(int(a) for a in axes_a.ints)
        elif len(args) > 1 and args[1] is not None:
            axes = sorted(int(a) for a in args[1].reshape(-1))
        else:
            return None
        rank = arr.ndim + len(axes)
        norm_axes = sorted(a if a >= 0 else a + rank for a in axes)
        for ax in norm_axes:
            arr = np.expand_dims(arr, axis=ax)
        return arr
    if op == "Squeeze":
        arr = args[0]
        if arr is None:
            return None
        axes_a = node.get_attr("axes")
        if axes_a and axes_a.ints:
            axes = tuple(a if a >= 0 else a + arr.ndim for a in axes_a.ints)
            return np.squeeze(arr, axis=axes)
        if len(args) > 1 and args[1] is not None:
            axes = tuple(int(a) if int(a) >= 0 else int(a) + arr.ndim for a in args[1].reshape(-1))
            return np.squeeze(arr, axis=axes)
        return np.squeeze(arr)
    if op == "Cast":
        if args[0] is None:
            return None
        to_a = node.get_attr("to")
        if to_a is None or to_a.i is None:
            return None
        return args[0].astype(_onnx_dtype_to_np(int(to_a.i)))
    if op == "Slice":
        data = args[0]
        if data is None or args[1] is None or args[2] is None:
            return None
        starts = [int(x) for x in args[1].reshape(-1)]
        ends = [int(x) for x in args[2].reshape(-1)]
        axes = (
            [int(x) for x in args[3].reshape(-1)]
            if len(args) > 3 and args[3] is not None
            else list(range(len(starts)))
        )
        steps = (
            [int(x) for x in args[4].reshape(-1)]
            if len(args) > 4 and args[4] is not None
            else [1] * len(starts)
        )
        slices = [slice(None)] * data.ndim
        for st, en, ax, sp in zip(starts, ends, axes, steps, strict=True):
            ax = ax if ax >= 0 else ax + data.ndim
            slices[ax] = slice(st, en, sp)
        return np.asarray(data[tuple(slices)]).copy()
    if op == "Add":
        if args[0] is None or args[1] is None:
            return None
        return args[0] + args[1]
    if op == "Sub":
        if args[0] is None or args[1] is None:
            return None
        return args[0] - args[1]
    if op == "Mul":
        if args[0] is None or args[1] is None:
            return None
        return args[0] * args[1]
    return None


def _conv_out_len(n: int, k: int, pad_before: int, pad_after: int, stride: int, dil: int) -> int:
    return (n + pad_before + pad_after - dil * (k - 1) - 1) // stride + 1


def _convt_out_len(
    n: int, k: int, pad_before: int, pad_after: int, stride: int, dil: int, out_pad: int
) -> int:
    return (n - 1) * stride - pad_before - pad_after + dil * (k - 1) + out_pad + 1


def _infer_shapes(
    graph: GraphProto,
    input_shapes: dict[str, list[int]],
    consts: dict[str, np.ndarray],
) -> dict[str, list[int]]:
    """Forward static shape inference with S=1."""
    shapes: dict[str, list[int]] = {}
    for k, v in input_shapes.items():
        shapes[k] = list(v)
    for k, arr in consts.items():
        shapes[k] = [int(d) for d in arr.shape]

    for node in graph.node:
        op = node.op_type
        ins = node.input
        if op in ("Relu", "Sigmoid", "Tanh", "Cast"):
            if ins[0] in shapes:
                shapes[node.output[0]] = list(shapes[ins[0]])
        elif op in ("Add", "Sub", "Mul"):
            if ins[0] in shapes and ins[1] in shapes:
                shapes[node.output[0]] = [int(d) for d in np.broadcast_shapes(shapes[ins[0]], shapes[ins[1]])]
        elif op == "Pad":
            if ins[0] in shapes and ins[1] in consts:
                in_sh = shapes[ins[0]]
                pads = [int(x) for x in consts[ins[1]].reshape(-1)]
                r = len(in_sh)
                shapes[node.output[0]] = [in_sh[i] + pads[i] + pads[i + r] for i in range(r)]
        elif op == "Conv":
            if ins[0] in shapes and ins[1] in shapes:
                n, _, h, w = shapes[ins[0]]
                c_out, _, kh, kw = shapes[ins[1]]
                pads_a = node.get_attr("pads")
                pads = list(pads_a.ints) if pads_a and pads_a.ints else [0, 0, 0, 0]
                strides_a = node.get_attr("strides")
                strides = list(strides_a.ints) if strides_a and strides_a.ints else [1, 1]
                dil_a = node.get_attr("dilations")
                dils = list(dil_a.ints) if dil_a and dil_a.ints else [1, 1]
                oh = _conv_out_len(h, kh, pads[0], pads[2], strides[0], dils[0])
                ow = _conv_out_len(w, kw, pads[1], pads[3], strides[1], dils[1])
                shapes[node.output[0]] = [n, c_out, oh, ow]
        elif op == "ConvTranspose":
            if ins[0] in shapes and ins[1] in shapes:
                n, _, h, w = shapes[ins[0]]
                _, c_per_g, kh, kw = shapes[ins[1]]
                grp_a = node.get_attr("group")
                grp = int(grp_a.i) if grp_a and grp_a.i is not None else 1
                c_out = c_per_g * grp
                pads_a = node.get_attr("pads")
                pads = list(pads_a.ints) if pads_a and pads_a.ints else [0, 0, 0, 0]
                strides_a = node.get_attr("strides")
                strides = list(strides_a.ints) if strides_a and strides_a.ints else [1, 1]
                dil_a = node.get_attr("dilations")
                dils = list(dil_a.ints) if dil_a and dil_a.ints else [1, 1]
                opad_a = node.get_attr("output_padding")
                opads = list(opad_a.ints) if opad_a and opad_a.ints else [0, 0]
                oh = _convt_out_len(h, kh, pads[0], pads[2], strides[0], dils[0], opads[0])
                ow = _convt_out_len(w, kw, pads[1], pads[3], strides[1], dils[1], opads[1])
                shapes[node.output[0]] = [n, c_out, oh, ow]
        elif op == "Transpose":
            if ins[0] in shapes:
                perm_a = node.get_attr("perm")
                in_sh = shapes[ins[0]]
                perm = list(perm_a.ints) if perm_a and perm_a.ints else list(reversed(range(len(in_sh))))
                shapes[node.output[0]] = [in_sh[p] for p in perm]
        elif op == "Reshape":
            if ins[0] in shapes and ins[1] in consts:
                in_sh = shapes[ins[0]]
                target = [int(x) for x in consts[ins[1]].reshape(-1)]
                resolved = [in_sh[i] if t == 0 else t for i, t in enumerate(target)]
                if -1 in resolved:
                    prod_in = math.prod(in_sh)
                    prod_known = math.prod(d for d in resolved if d != -1)
                    resolved = [prod_in // prod_known if d == -1 else d for d in resolved]
                shapes[node.output[0]] = resolved
        elif op == "Unsqueeze":
            if ins[0] in shapes:
                in_sh = list(shapes[ins[0]])
                axes_a = node.get_attr("axes")
                if axes_a and axes_a.ints:
                    axes = list(axes_a.ints)
                elif len(ins) > 1 and ins[1] in consts:
                    axes = [int(x) for x in consts[ins[1]].reshape(-1)]
                else:
                    continue
                rank = len(in_sh) + len(axes)
                for ax in sorted(a if a >= 0 else a + rank for a in axes):
                    in_sh.insert(ax, 1)
                shapes[node.output[0]] = in_sh
        elif op == "Squeeze":
            if ins[0] in shapes:
                in_sh = list(shapes[ins[0]])
                axes_a = node.get_attr("axes")
                if axes_a and axes_a.ints:
                    axes = {a if a >= 0 else a + len(in_sh) for a in axes_a.ints}
                    shapes[node.output[0]] = [d for i, d in enumerate(in_sh) if i not in axes]
                elif len(ins) > 1 and ins[1] in consts:
                    axes = {
                        int(a) if int(a) >= 0 else int(a) + len(in_sh)
                        for a in consts[ins[1]].reshape(-1)
                    }
                    shapes[node.output[0]] = [d for i, d in enumerate(in_sh) if i not in axes]
                else:
                    shapes[node.output[0]] = [d for d in in_sh if d != 1]
        elif op == "Concat":
            if all(i in shapes for i in ins):
                axis_a = node.get_attr("axis")
                ax = int(axis_a.i) if axis_a and axis_a.i is not None else 0
                base = list(shapes[ins[0]])
                ax = ax if ax >= 0 else ax + len(base)
                base[ax] = sum(shapes[i][ax] for i in ins)
                shapes[node.output[0]] = base
        elif op == "Slice":
            if ins[0] in shapes and ins[1] in consts and ins[2] in consts:
                in_sh = list(shapes[ins[0]])
                starts = [int(x) for x in consts[ins[1]].reshape(-1)]
                ends = [int(x) for x in consts[ins[2]].reshape(-1)]
                axes = (
                    [int(x) for x in consts[ins[3]].reshape(-1)]
                    if len(ins) > 3 and ins[3] in consts
                    else list(range(len(starts)))
                )
                steps = (
                    [int(x) for x in consts[ins[4]].reshape(-1)]
                    if len(ins) > 4 and ins[4] in consts
                    else [1] * len(starts)
                )
                for st, en, ax, sp in zip(starts, ends, axes, steps, strict=True):
                    ax = ax if ax >= 0 else ax + len(in_sh)
                    s_idx, e_idx, s_step = slice(st, en, sp).indices(in_sh[ax])
                    in_sh[ax] = len(range(s_idx, e_idx, s_step))
                shapes[node.output[0]] = in_sh
        elif op == "Einsum":
            eq_a = node.get_attr("equation")
            if eq_a and eq_a.s == b"btgi,gih->btgh" and ins[0] in shapes and ins[1] in shapes:
                b, t, g, _ = shapes[ins[0]]
                _, _, h = shapes[ins[1]]
                shapes[node.output[0]] = [b, t, g, h]
        elif op == "Split":
            if ins[0] in shapes:
                in_sh = list(shapes[ins[0]])
                axis_a = node.get_attr("axis")
                ax = int(axis_a.i) if axis_a and axis_a.i is not None else 0
                ax = ax if ax >= 0 else ax + len(in_sh)
                split_a = node.get_attr("split")
                if split_a and split_a.ints:
                    sizes = [int(v) for v in split_a.ints]
                else:
                    n_out = len(node.output)
                    sizes = [in_sh[ax] // n_out] * n_out
                for out_name, sz in zip(node.output, sizes, strict=True):
                    out_sh = list(in_sh)
                    out_sh[ax] = sz
                    shapes[out_name] = out_sh
        elif op == "MatMul":
            if ins[0] in shapes and ins[1] in shapes:
                a, b = shapes[ins[0]], shapes[ins[1]]
                if len(a) >= 2 and len(b) >= 2:
                    batch = list(np.broadcast_shapes(a[:-2], b[:-2]))
                    shapes[node.output[0]] = batch + [a[-2], b[-1]]
                elif len(a) == 2 and len(b) == 1:
                    shapes[node.output[0]] = [a[0]]
        elif op == "GRU":
            hs_a = node.get_attr("hidden_size")
            if ins[0] in shapes and hs_a and hs_a.i is not None:
                seq_len, batch, _ = shapes[ins[0]]
                hs = int(hs_a.i)
                shapes[node.output[0]] = [seq_len, 1, batch, hs]
                if len(node.output) > 1 and node.output[1]:
                    shapes[node.output[1]] = [1, batch, hs]
    return shapes


def _constant_fold_graph(graph: GraphProto, input_shapes: dict[str, list[int]]) -> dict[str, list[int]]:
    """Iteratively evaluate constant subgraphs (including S=1 shape scaffolding)."""
    _lift_constants_to_initializers(graph)
    consts: dict[str, np.ndarray] = {t.name: t.to_numpy() for t in graph.initializer}
    existing_inits = {t.name for t in graph.initializer}

    for _ in range(16):
        shapes = _infer_shapes(graph, input_shapes, consts)
        folded_any = False
        new_nodes: list[NodeProto] = []
        for node in graph.node:
            if len(node.output) == 1 and node.op_type in {
                "Shape",
                "ConstantOfShape",
                "Gather",
                "Concat",
                "Reshape",
                "Transpose",
                "Unsqueeze",
                "Squeeze",
                "Cast",
                "Slice",
                "Add",
                "Sub",
                "Mul",
            }:
                val = _eval_constant_node(node, consts, shapes)
                if val is not None:
                    out_name = node.output[0]
                    consts[out_name] = val
                    if out_name not in existing_inits:
                        graph.initializer.append(tensor_from_numpy(out_name, val))
                        existing_inits.add(out_name)
                    folded_any = True
                    continue
            new_nodes.append(node)
        graph.node = new_nodes
        if not folded_any:
            break
    return _infer_shapes(graph, input_shapes, consts)


def _dead_code_eliminate(graph: GraphProto) -> None:
    """Remove nodes and initializers not reachable from graph outputs."""
    live: set[str] = {vi.name for vi in graph.output}
    kept_rev: list[NodeProto] = []
    for node in reversed(graph.node):
        if any(o in live for o in node.output if o):
            kept_rev.append(node)
            for inp in node.input:
                if inp:
                    live.add(inp)
    graph.node = list(reversed(kept_rev))
    graph.initializer = [init for init in graph.initializer if init.name in live]
    graph.value_info = [vi for vi in graph.value_info if vi.name in live]


# ---------------------------------------------------------------------------
# Streaming graph rewrites
# ---------------------------------------------------------------------------


def _convert_temporal_convs(
    graph: GraphProto,
    input_shapes: dict[str, list[int]],
) -> tuple[list[dict[str, Any]], int]:
    """Convert time-axis ``Pad`` + ``Conv(kernel_t > 1)`` into ring-buffer state I/O.

    Returns ``(state_specs, max_conv_lookahead)``.
    """
    consts: dict[str, np.ndarray] = {t.name: t.to_numpy() for t in graph.initializer}
    shapes = _infer_shapes(graph, input_shapes, consts)

    # Map tensor -> producer node
    pad_by_out: dict[str, NodeProto] = {}
    for n in graph.node:
        if n.op_type == "Pad":
            pad_by_out[n.output[0]] = n

    states: list[dict[str, Any]] = []
    max_lookahead = 0
    existing_inits = {t.name for t in graph.initializer}

    def add_init(name: str, arr: np.ndarray) -> str:
        if name not in existing_inits:
            graph.initializer.append(tensor_from_numpy(name, arr))
            existing_inits.add(name)
        return name

    conv_idx = 0
    new_nodes: list[NodeProto] = []
    replaced_pads: set[str] = set()
    # We'll rewrite in-place while iterating in topological order
    # First detect target Conv nodes backed by a time-axis Pad.
    conv_pad_map: dict[int, tuple[NodeProto, list[int], int]] = {}
    for idx, node in enumerate(graph.node):
        if node.op_type != "Conv":
            continue
        k_attr = node.get_attr("kernel_shape")
        if k_attr is None or len(k_attr.ints) != 2:
            continue
        kt = int(k_attr.ints[0])
        if kt <= 1:
            continue
        pad_node = pad_by_out.get(node.input[0])
        if pad_node is None:
            raise ValueError(f"Temporal Conv {node.name} (kernel_t={kt}) has no preceding Pad node")
        pads_arr = consts.get(pad_node.input[1])
        if pads_arr is None:
            raise ValueError(f"Pad node {pad_node.name} has non-constant pads")
        pads = [int(x) for x in pads_arr.reshape(-1)]
        if len(pads) != 8:
            raise ValueError(f"Expected 4D pads (len 8) on {pad_node.name}, got {pads}")
        pad_t_before, pad_t_after = pads[2], pads[6]
        non_t = [pads[0], pads[1], pads[3], pads[4], pads[5], pads[7]]
        if any(v != 0 for v in non_t):
            raise ValueError(f"Unexpected non-time padding on {pad_node.name}: {pads}")
        if pad_t_before + pad_t_after != kt - 1:
            raise ValueError(
                f"Expected pad_t_before + pad_t_after == {kt - 1} on {pad_node.name}, got {pad_t_before}+{pad_t_after}"
            )
        conv_pad_map[idx] = (pad_node, pads, kt)

    for idx, node in enumerate(graph.node):
        if idx not in conv_pad_map:
            new_nodes.append(node)
            continue
        pad_node, pads, kt = conv_pad_map[idx]
        pad_t_after = pads[6]
        max_lookahead = max(max_lookahead, pad_t_after)

        src_tensor = pad_node.input[0]
        src_shape = shapes[src_tensor]
        if len(src_shape) != 4 or src_shape[2] != 1:
            raise ValueError(f"Expected [B, C, 1, F] input to {pad_node.name}, got {src_shape}")
        buf_shape = [src_shape[0], src_shape[1], kt - 1, src_shape[3]]
        in_name = f"conv_buf_{conv_idx}"
        out_name = f"conv_buf_{conv_idx}_out"
        concat_out = f"{in_name}_cat"
        conv_idx += 1

        graph.input.append(make_value_info(in_name, ONNX_FLOAT, buf_shape))
        graph.output.append(make_value_info(out_name, ONNX_FLOAT, buf_shape))
        states.append({"in": in_name, "out": out_name, "shape": buf_shape})

        new_nodes.append(
            NodeProto(
                op_type="Concat",
                name=f"{in_name}_concat",
                input=[in_name, src_tensor],
                output=[concat_out],
                attribute=[make_attr_int("axis", 2)],
            )
        )
        starts_name = add_init(f"{in_name}_slice_starts", np.asarray([1], dtype=np.int64))
        ends_name = add_init(f"{in_name}_slice_ends", np.asarray([kt], dtype=np.int64))
        axes_name = add_init(f"{in_name}_slice_axes", np.asarray([2], dtype=np.int64))
        new_nodes.append(
            NodeProto(
                op_type="Slice",
                name=f"{in_name}_slice",
                input=[concat_out, starts_name, ends_name, axes_name],
                output=[out_name],
            )
        )

        # Ensure time pads on Conv are 0 (preserve frequency pads)
        conv_pads_attr = node.get_attr("pads")
        conv_pads = list(conv_pads_attr.ints) if conv_pads_attr and conv_pads_attr.ints else [0, 0, 0, 0]
        conv_pads[0] = 0
        conv_pads[2] = 0
        node.set_attr(make_attr_ints("pads", conv_pads))
        node.input[0] = concat_out
        new_nodes.append(node)
        replaced_pads.add(pad_node.output[0])

    graph.node = [n for n in new_nodes if not (n.op_type == "Pad" and n.output[0] in replaced_pads)]
    return states, max_lookahead


def _rewrite_einsums(graph: GraphProto, input_shapes: dict[str, list[int]]) -> None:
    """Rewrite ``Einsum('btgi,gih->btgh')`` (with B=1, T=1) to ``Reshape + MatMul + Reshape``."""
    consts: dict[str, np.ndarray] = {t.name: t.to_numpy() for t in graph.initializer}
    shapes = _infer_shapes(graph, input_shapes, consts)
    existing_inits = {t.name for t in graph.initializer}

    def add_i64(name: str, vals: list[int]) -> str:
        if name not in existing_inits:
            graph.initializer.append(tensor_from_numpy(name, np.asarray(vals, dtype=np.int64)))
            existing_inits.add(name)
        return name

    new_nodes: list[NodeProto] = []
    eidx = 0
    for node in graph.node:
        if node.op_type != "Einsum":
            new_nodes.append(node)
            continue
        eq_a = node.get_attr("equation")
        eq = eq_a.s.decode("utf-8") if eq_a and eq_a.s else ""
        if eq != "btgi,gih->btgh":
            raise ValueError(f"Unsupported Einsum equation {eq!r} in {node.name}")
        x_name, w_name = node.input[0], node.input[1]
        x_shape = shapes[x_name]
        w_shape = shapes[w_name]
        if len(x_shape) != 4 or x_shape[0] != 1 or x_shape[1] != 1:
            raise ValueError(f"Expected [1,1,G,I] for Einsum {node.name}, got {x_shape}")
        g, inp_dim = x_shape[2], x_shape[3]
        wg, wi, out_dim = w_shape
        if wg != g or wi != inp_dim:
            raise ValueError(f"Einsum weight mismatch on {node.name}: x={x_shape}, w={w_shape}")

        prefix = f"einsum_{eidx}"
        eidx += 1
        s_in = add_i64(f"{prefix}_in_shape", [g, 1, inp_dim])
        s_out = add_i64(f"{prefix}_out_shape", [1, 1, g, out_dim])
        x_r = f"{prefix}_x_r"
        mm_out = f"{prefix}_mm"
        new_nodes.append(NodeProto(op_type="Reshape", name=f"{prefix}_reshape_in", input=[x_name, s_in], output=[x_r]))
        new_nodes.append(NodeProto(op_type="MatMul", name=f"{prefix}_matmul", input=[x_r, w_name], output=[mm_out]))
        new_nodes.append(
            NodeProto(op_type="Reshape", name=f"{prefix}_reshape_out", input=[mm_out, s_out], output=[node.output[0]])
        )
    graph.node = new_nodes


def _decompose_grus(
    graph: GraphProto,
    input_shapes: dict[str, list[int]],
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Decompose single-step (``S=1``) forward ``GRU`` nodes into explicit state I/O + MatMuls.

    Returns ``(gru_state_specs, matmul_weight_names)`` where ``matmul_weight_names``
    lists ``(node_name, weight_initializer_name)`` pairs eligible for QInt8 quantization.
    """
    consts: dict[str, np.ndarray] = {t.name: t.to_numpy() for t in graph.initializer}
    shapes = _infer_shapes(graph, input_shapes, consts)
    existing_inits = {t.name for t in graph.initializer}

    def add_init(name: str, arr: np.ndarray) -> str:
        if name not in existing_inits:
            graph.initializer.append(tensor_from_numpy(name, arr))
            existing_inits.add(name)
        return name

    states: list[dict[str, Any]] = []
    gru_matmuls: list[tuple[str, str]] = []
    new_nodes: list[NodeProto] = []
    gidx = 0

    for node in graph.node:
        if node.op_type != "GRU":
            new_nodes.append(node)
            continue
        dir_a = node.get_attr("direction")
        direction = dir_a.s.decode("utf-8") if dir_a and dir_a.s else "forward"
        if direction != "forward":
            raise ValueError(f"Only forward GRU is supported, got {direction!r} in {node.name}")
        lbr_a = node.get_attr("linear_before_reset")
        lbr = int(lbr_a.i) if lbr_a and lbr_a.i is not None else 0
        if lbr != 1:
            raise ValueError(f"Expected linear_before_reset=1 on {node.name}, got {lbr}")
        hs_a = node.get_attr("hidden_size")
        if hs_a is None or hs_a.i is None:
            raise ValueError(f"Missing hidden_size on GRU {node.name}")
        h_size = int(hs_a.i)

        x_in = node.input[0]
        x_shape = shapes[x_in]
        if x_shape[0] != 1 or x_shape[1] != 1:
            raise ValueError(f"Expected GRU input [1,1,I] for {node.name}, got {x_shape}")
        i_size = x_shape[2]

        w_raw = consts[node.input[1]][0]  # [3*H, I]
        r_raw = consts[node.input[2]][0]  # [3*H, H]
        b_raw = consts[node.input[3]][0]  # [6*H]
        if w_raw.shape != (3 * h_size, i_size):
            raise ValueError(f"Unexpected GRU W shape {w_raw.shape}")
        if r_raw.shape != (3 * h_size, h_size):
            raise ValueError(f"Unexpected GRU R shape {r_raw.shape}")
        if b_raw.shape != (6 * h_size,):
            raise ValueError(f"Unexpected GRU B shape {b_raw.shape}")

        wt = np.ascontiguousarray(w_raw.T, dtype=np.float32)  # [I, 3*H]
        rt = np.ascontiguousarray(r_raw.T, dtype=np.float32)  # [H, 3*H]
        wb = np.ascontiguousarray(b_raw[: 3 * h_size], dtype=np.float32)
        rb = np.ascontiguousarray(b_raw[3 * h_size :], dtype=np.float32)

        in_state = f"gru_h_{gidx}"
        out_state = f"gru_h_{gidx}_out"
        prefix = f"gru_{gidx}"
        gidx += 1

        graph.input.append(make_value_info(in_state, ONNX_FLOAT, [1, h_size]))
        graph.output.append(make_value_info(out_state, ONNX_FLOAT, [1, h_size]))
        states.append({"in": in_state, "out": out_state, "shape": [1, h_size]})

        wt_name = add_init(f"{prefix}_W_t", wt)
        rt_name = add_init(f"{prefix}_R_t", rt)
        wb_name = add_init(f"{prefix}_Wb", wb)
        rb_name = add_init(f"{prefix}_Rb", rb)
        one_name = add_init(f"{prefix}_one", np.asarray([1.0], dtype=np.float32))
        s_x2d = add_init(f"{prefix}_shape_x2d", np.asarray([1, i_size], dtype=np.int64))
        s_y4d = add_init(f"{prefix}_shape_y4d", np.asarray([1, 1, 1, h_size], dtype=np.int64))
        s_yh3d = add_init(f"{prefix}_shape_yh3d", np.asarray([1, 1, h_size], dtype=np.int64))

        x2d = f"{prefix}_x2d"
        xw_mm = f"{prefix}_xW_mm"
        xw = f"{prefix}_xW"
        hr_mm = f"{prefix}_hR_mm"
        hr = f"{prefix}_hR"
        xz, xr, xh = f"{prefix}_xz", f"{prefix}_xr", f"{prefix}_xh"
        hz, hr_g, hh = f"{prefix}_hz", f"{prefix}_hr", f"{prefix}_hh"
        z_pre, z = f"{prefix}_z_pre", f"{prefix}_z"
        r_pre, r = f"{prefix}_r_pre", f"{prefix}_r"
        r_hh, n_pre, n = f"{prefix}_r_hh", f"{prefix}_n_pre", f"{prefix}_n"
        one_m_z, term1, term2 = f"{prefix}_1mz", f"{prefix}_t1", f"{prefix}_t2"

        mm_w_name = f"{prefix}_mm_W"
        mm_r_name = f"{prefix}_mm_R"
        gru_matmuls.append((mm_w_name, wt_name))
        gru_matmuls.append((mm_r_name, rt_name))

        new_nodes.extend(
            [
                NodeProto(op_type="Reshape", name=f"{prefix}_rx", input=[x_in, s_x2d], output=[x2d]),
                NodeProto(op_type="MatMul", name=mm_w_name, input=[x2d, wt_name], output=[xw_mm]),
                NodeProto(op_type="Add", name=f"{prefix}_add_Wb", input=[xw_mm, wb_name], output=[xw]),
                NodeProto(
                    op_type="Split",
                    name=f"{prefix}_split_x",
                    input=[xw],
                    output=[xz, xr, xh],
                    attribute=[make_attr_int("axis", 1), make_attr_ints("split", [h_size, h_size, h_size])],
                ),
                NodeProto(op_type="MatMul", name=mm_r_name, input=[in_state, rt_name], output=[hr_mm]),
                NodeProto(op_type="Add", name=f"{prefix}_add_Rb", input=[hr_mm, rb_name], output=[hr]),
                NodeProto(
                    op_type="Split",
                    name=f"{prefix}_split_h",
                    input=[hr],
                    output=[hz, hr_g, hh],
                    attribute=[make_attr_int("axis", 1), make_attr_ints("split", [h_size, h_size, h_size])],
                ),
                NodeProto(op_type="Add", name=f"{prefix}_z_add", input=[xz, hz], output=[z_pre]),
                NodeProto(op_type="Sigmoid", name=f"{prefix}_z_sig", input=[z_pre], output=[z]),
                NodeProto(op_type="Add", name=f"{prefix}_r_add", input=[xr, hr_g], output=[r_pre]),
                NodeProto(op_type="Sigmoid", name=f"{prefix}_r_sig", input=[r_pre], output=[r]),
                NodeProto(op_type="Mul", name=f"{prefix}_r_mul_hh", input=[r, hh], output=[r_hh]),
                NodeProto(op_type="Add", name=f"{prefix}_n_add", input=[xh, r_hh], output=[n_pre]),
                NodeProto(op_type="Tanh", name=f"{prefix}_n_tanh", input=[n_pre], output=[n]),
                NodeProto(op_type="Sub", name=f"{prefix}_one_minus_z", input=[one_name, z], output=[one_m_z]),
                NodeProto(op_type="Mul", name=f"{prefix}_mul_1mz_n", input=[one_m_z, n], output=[term1]),
                NodeProto(op_type="Mul", name=f"{prefix}_mul_z_h", input=[z, in_state], output=[term2]),
                NodeProto(op_type="Add", name=f"{prefix}_h_new", input=[term1, term2], output=[out_state]),
                NodeProto(op_type="Reshape", name=f"{prefix}_y4d", input=[out_state, s_y4d], output=[node.output[0]]),
            ]
        )
        if len(node.output) > 1 and node.output[1]:
            new_nodes.append(
                NodeProto(op_type="Reshape", name=f"{prefix}_yh3d", input=[out_state, s_yh3d], output=[node.output[1]])
            )

    graph.node = new_nodes
    return states, gru_matmuls


def _quantize_matmuls_qint8(
    graph: GraphProto,
    targets: list[tuple[str, str]],
) -> None:
    """Replace targeted FP32 ``MatMul(x, W)`` nodes with DynamicQuantizeLinear + MatMulInteger.

    Uses ``uint8`` dynamic activations + symmetric per-column ``int8`` weights
    (fast on ORT CPU AVX2/VNNI with zero weight zero-point overhead).
    """
    target_map = dict(targets)
    init_by_name = {t.name: t for t in graph.initializer}
    existing_inits = set(init_by_name.keys())
    replaced_weights: set[str] = set()

    def add_init(name: str, arr: np.ndarray) -> str:
        if name not in existing_inits:
            tp = tensor_from_numpy(name, arr)
            graph.initializer.append(tp)
            init_by_name[name] = tp
            existing_inits.add(name)
        return name

    new_nodes: list[NodeProto] = []
    for node in graph.node:
        if node.op_type != "MatMul" or node.name not in target_map:
            new_nodes.append(node)
            continue
        w_name = target_map[node.name]
        w_arr = init_by_name[w_name].to_numpy().astype(np.float32)
        if w_arr.ndim != 2:
            raise ValueError(f"Expected 2D weight for QInt8 quantization on {node.name}, got {w_arr.shape}")

        # Symmetric per-column 7-bit ("reduce_range") quantization into int8 [-63, 63].
        # DynamicQuantizeLinear emits uint8 [0, 255] activations; on x86_64 CPUs without
        # AVX-512/AVX2 VNNI, ORT MLAS executes MatMulInteger(u8, s8) with vpmaddubsw,
        # which accumulates adjacent product pairs in saturated int16 [-32768, 32767].
        # Bounding weights to [-63, 63] guarantees |255*w0 + 255*w1| <= 32130 < 32767,
        # eliminating silent 16-bit saturation and making VNNI and non-VNNI CPUs bit-exact.
        max_abs = np.max(np.abs(w_arr), axis=0, keepdims=True)  # [1, N]
        w_scale = np.where(max_abs > 0.0, max_abs / 63.0, 1.0).astype(np.float32)
        w_q = np.clip(np.rint(w_arr / w_scale), -63, 63).astype(np.int8)

        prefix = f"{node.name}_q8"
        w_q_name = add_init(f"{prefix}_W_i8", w_q)
        w_zp_name = add_init(f"{prefix}_W_zp", np.asarray(0, dtype=np.int8))
        w_scale_name = add_init(f"{prefix}_W_scale", w_scale)

        a_q = f"{prefix}_a_q"
        a_scale = f"{prefix}_a_scale"
        a_zp = f"{prefix}_a_zp"
        mm_i32 = f"{prefix}_mm_i32"
        mm_f32 = f"{prefix}_mm_f32"
        s_comb = f"{prefix}_scale"

        new_nodes.extend(
            [
                NodeProto(
                    op_type="DynamicQuantizeLinear",
                    name=f"{prefix}_dql",
                    input=[node.input[0]],
                    output=[a_q, a_scale, a_zp],
                ),
                NodeProto(
                    op_type="MatMulInteger",
                    name=f"{prefix}_mmi",
                    input=[a_q, w_q_name, a_zp, w_zp_name],
                    output=[mm_i32],
                ),
                NodeProto(
                    op_type="Cast",
                    name=f"{prefix}_cast",
                    input=[mm_i32],
                    output=[mm_f32],
                    attribute=[make_attr_int("to", ONNX_FLOAT)],
                ),
                NodeProto(
                    op_type="Mul",
                    name=f"{prefix}_mul_scale",
                    input=[a_scale, w_scale_name],
                    output=[s_comb],
                ),
                NodeProto(
                    op_type="Mul",
                    name=f"{prefix}_deq",
                    input=[mm_f32, s_comb],
                    output=[node.output[0]],
                ),
            ]
        )
        replaced_weights.add(w_name)

    graph.node = new_nodes
    # Remove replaced FP32 weight initializers if unused
    used_inputs = {inp for n in graph.node for inp in n.input}
    graph.initializer = [
        init for init in graph.initializer if not (init.name in replaced_weights and init.name not in used_inputs)
    ]


def _set_static_io_shapes(
    graph: GraphProto,
    input_shapes: dict[str, list[int]],
    output_shapes: dict[str, list[int]],
) -> None:
    new_inputs: list[ValueInfoProto] = []
    for vi in graph.input:
        if vi.name in input_shapes:
            elem = vi.type.elem_type if vi.type and vi.type.elem_type else ONNX_FLOAT
            new_inputs.append(make_value_info(vi.name, elem, input_shapes[vi.name]))
        else:
            new_inputs.append(vi)
    graph.input = new_inputs

    new_outputs: list[ValueInfoProto] = []
    for vi in graph.output:
        if vi.name in output_shapes:
            elem = vi.type.elem_type if vi.type and vi.type.elem_type else ONNX_FLOAT
            new_outputs.append(make_value_info(vi.name, elem, output_shapes[vi.name]))
        else:
            new_outputs.append(vi)
    graph.output = new_outputs


def _optimize_submodel(
    model_bytes: bytes,
    role: str,
    input_shapes: dict[str, list[int]],
    keep_outputs: list[str] | None = None,
    quantize_gru_qint8: bool = False,
) -> tuple[bytes, list[dict[str, Any]], int]:
    """Optimize one DF3 submodel (``enc``, ``erb_dec``, or ``df_dec``)."""
    model = ModelProto.parse(model_bytes)
    model.producer_name = "audioforge-optimize-df3"
    model.producer_version = "1"
    graph = model.graph

    if keep_outputs is not None:
        keep_set = set(keep_outputs)
        graph.output = [vi for vi in graph.output if vi.name in keep_set]
        # Preserve deterministic ordering matching keep_outputs
        by_name = {vi.name: vi for vi in graph.output}
        graph.output = [by_name[name] for name in keep_outputs]

    # Constant fold with S=1 and clean up dead shape scaffolding
    _constant_fold_graph(graph, input_shapes)
    _dead_code_eliminate(graph)

    # Convert temporal convolutions into explicit ring-buffer states
    conv_states, max_lookahead = _convert_temporal_convs(graph, input_shapes)
    all_in_shapes = dict(input_shapes)
    for st in conv_states:
        all_in_shapes[st["in"]] = list(st["shape"])

    # Rewrite grouped linear Einsums -> Reshape + MatMul + Reshape
    _rewrite_einsums(graph, all_in_shapes)

    # Decompose GRUs into explicit state I/O + MatMuls
    gru_states, gru_matmuls = _decompose_grus(graph, all_in_shapes)
    for st in gru_states:
        all_in_shapes[st["in"]] = list(st["shape"])

    # Optional QInt8 quantization on decoder GRU weights only
    if quantize_gru_qint8 and role in ("erb_dec", "df_dec"):
        _quantize_matmuls_qint8(graph, gru_matmuls)

    # Final DCE and static shape annotation
    _dead_code_eliminate(graph)
    consts: dict[str, np.ndarray] = {t.name: t.to_numpy() for t in graph.initializer}
    final_shapes = _infer_shapes(graph, all_in_shapes, consts)
    out_shapes = {vi.name: final_shapes[vi.name] for vi in graph.output if vi.name in final_shapes}
    _set_static_io_shapes(graph, all_in_shapes, out_shapes)

    # Clear stale value_info to avoid conflicting symbolic S dims
    graph.value_info = []

    states = conv_states + gru_states
    return model.serialize(), states, max_lookahead


# ---------------------------------------------------------------------------
# Config parsing & AFDF v1 container writer
# ---------------------------------------------------------------------------


def _calc_norm_alpha(sr: int, hop_size: int, tau: float) -> float:
    dt = float(hop_size) / float(sr)
    alpha = math.exp(-dt / tau)
    a = 1.0
    precision = 3
    while a >= 1.0:
        scale = 10**precision
        a = round(alpha * scale) / scale
        precision += 1
    return a


def _parse_df3_tar(tar_path: Path) -> tuple[configparser.ConfigParser, bytes, bytes, bytes]:
    enc = erb_dec = df_dec = b""
    cfg_bytes = b""
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            if member.name.endswith("enc.onnx"):
                enc = f.read()
            elif member.name.endswith("erb_dec.onnx"):
                erb_dec = f.read()
            elif member.name.endswith("df_dec.onnx"):
                df_dec = f.read()
            elif member.name.endswith("config.ini"):
                cfg_bytes = f.read()
    if not (enc and erb_dec and df_dec and cfg_bytes):
        raise ValueError(f"Incomplete DF3 archive: {tar_path}")
    cfg = configparser.ConfigParser()
    cfg.read_string(cfg_bytes.decode("utf-8"))
    return cfg, enc, erb_dec, df_dec


def pack_afdf(meta: dict[str, Any], enc: bytes, erb_dec: bytes, df_dec: bytes) -> bytes:
    """Serialize metadata and three ONNX submodels into a deterministic AFDF v1 blob."""
    meta_bytes = json.dumps(meta, separators=(",", ":"), sort_keys=True).encode("utf-8")
    out = io.BytesIO()
    out.write(AFDF_MAGIC)
    out.write(struct.pack("<I", len(meta_bytes)))
    out.write(meta_bytes)
    for blob in (enc, erb_dec, df_dec):
        out.write(struct.pack("<I", len(blob)))
        out.write(blob)
    return out.getvalue()


def unpack_afdf(data: bytes) -> tuple[dict[str, Any], bytes, bytes, bytes]:
    """Read and validate an AFDF v1 container."""
    if len(data) < 12 or data[:8] != AFDF_MAGIC:
        raise ValueError("Invalid AFDF v1 magic header")
    pos = 8
    (meta_len,) = struct.unpack_from("<I", data, pos)
    pos += 4
    meta = json.loads(data[pos : pos + meta_len].decode("utf-8"))
    pos += meta_len
    blobs: list[bytes] = []
    for _ in range(3):
        (ln,) = struct.unpack_from("<I", data, pos)
        pos += 4
        blobs.append(data[pos : pos + ln])
        pos += ln
    if pos != len(data):
        raise ValueError(f"Trailing bytes in AFDF v1 container: {len(data) - pos}")
    return meta, blobs[0], blobs[1], blobs[2]


def build_afdf_from_tar(
    tar_path: Path,
    quantize_decoders_qint8: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Convert a DF3 ``.tar.gz`` archive into an AFDF v1 container and metadata dict."""
    cfg, enc_raw, erb_raw, df_raw = _parse_df3_tar(tar_path)
    df_cfg = cfg["df"]
    net_cfg = cfg["deepfilternet"]

    def _req_int(section: configparser.SectionProxy, key: str, fallback: int | None = None) -> int:
        val = section.getint(key, fallback=fallback)
        if val is None:
            raise ValueError(f"Missing integer config key [{section.name}].{key}")
        return val

    def _req_float(section: configparser.SectionProxy, key: str) -> float:
        val = section.getfloat(key)
        if val is None:
            raise ValueError(f"Missing float config key [{section.name}].{key}")
        return val

    sr = _req_int(df_cfg, "sr")
    fft_size = _req_int(df_cfg, "fft_size")
    hop_size = _req_int(df_cfg, "hop_size")
    nb_erb = _req_int(df_cfg, "nb_erb")
    nb_df = _req_int(df_cfg, "nb_df")
    min_nb_erb_freqs = _req_int(df_cfg, "min_nb_erb_freqs")
    df_order = _req_int(df_cfg, "df_order", fallback=net_cfg.getint("df_order"))
    df_lookahead = _req_int(df_cfg, "df_lookahead", fallback=net_cfg.getint("df_lookahead"))
    conv_lookahead = _req_int(net_cfg, "conv_lookahead")
    conv_ch = _req_int(net_cfg, "conv_ch")
    n_hidden = conv_ch * nb_erb // 4

    if "norm_alpha" in df_cfg:
        norm_alpha = _req_float(df_cfg, "norm_alpha")
    else:
        norm_alpha = _calc_norm_alpha(sr, hop_size, _req_float(df_cfg, "norm_tau"))

    enc_inputs = {
        "feat_erb": [1, 1, 1, nb_erb],
        "feat_spec": [1, 2, 1, nb_df],
    }
    erb_inputs = {
        "emb": [1, 1, n_hidden],
        "e3": [1, conv_ch, 1, nb_erb // 4],
        "e2": [1, conv_ch, 1, nb_erb // 4],
        "e1": [1, conv_ch, 1, nb_erb // 2],
        "e0": [1, conv_ch, 1, nb_erb],
    }
    df_inputs = {
        "emb": [1, 1, n_hidden],
        "c0": [1, conv_ch, 1, nb_df],
    }

    enc_opt, enc_states, enc_la = _optimize_submodel(
        enc_raw,
        role="enc",
        input_shapes=enc_inputs,
        keep_outputs=["e0", "e1", "e2", "e3", "emb", "c0", "lsnr"],
        quantize_gru_qint8=False,  # Always keep encoder 100% FP32
    )
    erb_opt, erb_states, _ = _optimize_submodel(
        erb_raw,
        role="erb_dec",
        input_shapes=erb_inputs,
        keep_outputs=["m"],
        quantize_gru_qint8=quantize_decoders_qint8,
    )
    df_opt, df_states, _ = _optimize_submodel(
        df_raw,
        role="df_dec",
        input_shapes=df_inputs,
        keep_outputs=["coefs"],
        quantize_gru_qint8=quantize_decoders_qint8,
    )

    if enc_la != 0:
        raise ValueError(
            f"Unexpected non-causal encoder time padding (pad_after={enc_la}); "
            "DF3 ONNX exports encode lookahead via host rolling_spec_buf_*"
        )

    variant = "standard" if (conv_lookahead > 0 or df_lookahead > 0) else "ll"
    precision = "hybrid_qint8" if quantize_decoders_qint8 else "fp32"

    meta: dict[str, Any] = {
        "conv_lookahead": conv_lookahead,
        "df_dec_states": df_states,
        "df_lookahead": df_lookahead,
        "df_order": df_order,
        "enc_states": enc_states,
        "erb_dec_states": erb_states,
        "fft_size": fft_size,
        "format_version": AFDF_FORMAT_VERSION,
        "hop_size": hop_size,
        "min_nb_erb_freqs": min_nb_erb_freqs,
        "nb_df": nb_df,
        "nb_erb": nb_erb,
        "norm_alpha": norm_alpha,
        "precision": precision,
        "sr": sr,
        "variant": variant,
    }
    return pack_afdf(meta, enc_opt, erb_opt, df_opt), meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optimize DeepFilterNet3 ONNX archive to AFDF v1 streaming bundle.")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input DeepFilterNet3*_onnx.tar.gz archive")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output .afdf bundle path")
    parser.add_argument(
        "--quantize-decoders-qint8",
        action="store_true",
        help="Keep enc.onnx FP32 and quantize erb_dec/df_dec GRU weights to symmetric per-column int8.",
    )
    args = parser.parse_args(argv)

    blob, meta = build_afdf_from_tar(args.input, quantize_decoders_qint8=args.quantize_decoders_qint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(blob)
    print(
        f"Wrote {args.output} ({len(blob):,} bytes) | variant={meta['variant']} precision={meta['precision']} "
        f"states(enc={len(meta['enc_states'])}, erb={len(meta['erb_dec_states'])}, df={len(meta['df_dec_states'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
