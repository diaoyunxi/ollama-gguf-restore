"""回归：standard 家族的 key 缺少 NUL 终止符时不能把游标回绕到文件头。"""

from __future__ import annotations

import struct

import pytest

from ollama_gguf_restore.gguf import _Cursor, parse_gguf_header


def test_cursor_rejects_unterminated_key():
    cur = _Cursor(b"general.architecture", 0)
    with pytest.raises(ValueError, match="unterminated"):
        cur.nul_terminated()
    assert cur.off == 0, "报错时游标不能移动"


def test_truncated_standard_key_is_not_parsed_as_valid():
    # 头部计数合法，但 KV 区只写了一半的键，没有 NUL 也没有后续 value。
    data = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)
        + struct.pack("<Q", 1)
        + b"general.architecture"
    )
    info = parse_gguf_header(data)
    assert not info.ok
    assert info.error
