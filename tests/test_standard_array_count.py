"""标准 (gguf.c) 家族的数组元素个数必须是 u64。

GGUF v2/v3 规范里 GGUF_TYPE_ARRAY 的布局是
``u32 elem_type + u64 count + count * elem``（见 ggml/include/gguf.h）。
解析器把 standard 家族的 count 宽度写成 4 字节，会把 count 的高 4 字节
误当成一个数组元素，导致后面的元数据/张量描述整体错位，而
``parse_complete`` 仍可能为 True——损坏会被静默吞掉。
"""

from __future__ import annotations

import struct

from ollama_gguf_restore.gguf import parse_gguf_header


def _build_standard_with_array() -> bytes:
    """构造含一个 i32 数组的 standard 家族 GGUF 头（无张量、无数据区）。"""
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)  # version
    out += struct.pack("<Q", 0)  # n_tensors
    out += struct.pack("<Q", 2)  # n_kv
    assert len(out) == 24
    kv_start = 24

    def align() -> None:
        delta = len(out) - kv_start
        out.extend(b"\0" * ((-delta) % 8))

    # kv 1: string 值，按 8 字节对齐
    out += b"general.architecture\0"
    out += struct.pack("<i", 7)  # standard TYP_STR
    out += struct.pack("<Q", 5)
    out += b"llama"
    align()

    # kv 2: array 值，elem_type=i32(4)，count=2 (u64)
    out += b"arr\0"
    out += struct.pack("<i", 8)  # standard TYP_ARR
    out += struct.pack("<I", 4)  # elem type: i32
    out += struct.pack("<Q", 2)  # count
    out += struct.pack("<i", 11)
    out += struct.pack("<i", 22)
    return bytes(out)


def test_standard_array_count_is_u64():
    data = _build_standard_with_array()
    info = parse_gguf_header(data)
    assert info.ok, info.error
    assert info.encoding == "standard"
    assert info.n_kv == 2
    assert [kv.key for kv in info.kvs] == ["general.architecture", "arr"]
    assert info.data_section_offset == len(data)


def _build_ollama_with_array() -> bytes:
    """Ollama 家族：u64 长度前缀 key/string，数组 count 同样是 u64。"""
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", 0)  # n_tensors
    out += struct.pack("<Q", 2)  # n_kv
    assert len(out) == 24

    def key(s: str) -> None:
        out.extend(struct.pack("<Q", len(s)))
        out.extend(s.encode())

    key("general.architecture")
    out += struct.pack("<I", 8)  # Ollama typeString
    out += struct.pack("<Q", 5)
    out += b"llama"

    key("arr")
    out += struct.pack("<I", 9)  # Ollama typeArray
    out += struct.pack("<I", 5)  # elem type: int32
    out += struct.pack("<Q", 2)  # count
    out += struct.pack("<i", 11)
    out += struct.pack("<i", 22)
    return bytes(out)


def test_ollama_family_array_count_unchanged():
    data = _build_ollama_with_array()
    info = parse_gguf_header(data)
    assert info.ok, info.error
    assert info.encoding == "ollama"
    assert [kv.key for kv in info.kvs] == ["general.architecture", "arr"]
    assert info.data_section_offset == len(data)
