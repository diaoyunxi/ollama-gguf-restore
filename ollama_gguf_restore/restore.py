"""Restore standalone ``.gguf`` files from an Ollama :class:`ModelRef`.

Ollama stores the model weights in one or more layers with media type
``application/vnd.ollama.image.model``. Each layer is a complete,
self-contained GGUF file. For single-file models there is exactly one such
layer; for sharded models Ollama stores several layers that together make up
a multi-file GGUF.

Strategy:

* Single ``model`` layer: the blob is already a valid GGUF, so we just copy
  (or hard-/symbolic-link, if the caller opts in) it to
  ``<out>/<name>-<quant>.gguf`` and verify the header.
* Multiple ``model`` layers: concatenate them in manifest order to reproduce
  the original multi-shard GGUF byte stream, then verify the header.

We never re-encode or modify tensor bytes; the output is byte-identical to
what Ollama downloaded (plus the ordering Ollama expects).
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import List, Optional

from .gguf import parse_gguf_header, is_gguf
from .manifest import ModelRef

# Maximum bytes we will inspect for a post-restore header sanity check. We do
# not read whole multi-GB files just to verify; the header is near the start.
_HEADER_PEEK = 8 * 1024 * 1024


@dataclass
class RestoreResult:
    model: ModelRef
    output_paths: List[str]
    total_bytes: int
    verified: bool
    note: str = ""

    @property
    def output_path(self) -> str:
        return self.output_paths[0] if self.output_paths else ""

    def describe(self) -> str:
        label = self.model.reference
        head = f"{label} -> {', '.join(self.output_paths)}"
        if self.note:
            head += f" ({self.note})"
        return head


def _safe_filename_component(*parts) -> str:
    cleaned = []
    for p in parts:
        if p is None:
            continue
        token = str(p)
        # Ollama layer names can include ':' and '/'; sanitise them.
        for ch in (":", "/", "\\", "\x00"):
            token = token.replace(ch, "_")
        if token:
            cleaned.append(token)
    return "-".join(cleaned) if cleaned else "model"


def default_output_name(model: ModelRef, include_tag: bool = False) -> str:
    """``<name>-<quant>.gguf`` mirroring what a typical user expects.

    ``include_tag=True`` produces ``<name>-<tag>-<quant>.gguf``; used when
    several tags of the same model would otherwise collide in one output dir.
    """
    quant = model.config.quantization if model.config else "unknown"
    parts = [model.name]
    if include_tag:
        parts.append(model.tag)
    base = _safe_filename_component(*parts)
    return f"{base}-{_safe_filename_component(quant)}.gguf"


def default_output_path(model: ModelRef, out_dir: str,
                        name: Optional[str] = None) -> str:
    target = out_dir
    if not os.path.isabs(target):
        target = os.path.abspath(target)
    chosen = name or default_output_name(model)
    # 调用方给的 output_name 必须是纯文件名，否则绝对路径或 ../ 会写出 out_dir
    if (os.path.basename(chosen) != chosen or chosen in ("", ".", "..")
            or os.path.isabs(chosen) or "/" in chosen or "\\" in chosen
            or "\x00" in chosen):
        raise ValueError(f"output_name 必须是文件名，不能包含路径: {chosen!r}")
    return os.path.join(target, chosen)


def _verify_gguf(path: str) -> str:
    """Return an empty string when the header looks valid, else a reason."""
    if not os.path.exists(path):
        return f"missing: {path}"
    if not is_gguf(path):
        return "not a GGUF file (magic mismatch)"
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        head = fh.read(_HEADER_PEEK)
    info = parse_gguf_header(head)
    if not info.error:
        return ""
    if "bad magic" in info.error or "unsupported GGUF version" in info.error:
        return info.error
    # 仅当 parser 明确因为 peek 在 header 完成前就耗尽了缓冲区、且文件确实
    # 大于 peek 时，才把解析失败视作「头太大没读完」；否则（元数据损坏、
    # 计数不合理、未知值类型等）必须报错，不能把损坏文件报成 [OK]。
    if size > len(head) and info.truncated:
        return ""
    return info.error


def restore_model(
    model: ModelRef,
    out_dir: str,
    *,
    link: str = "copy",
    overwrite: bool = False,
    max_shards: int = 8,
    verbose: bool = False,
    output_name: Optional[str] = None,
) -> RestoreResult:
    """Write a ``.gguf`` file for ``model`` into ``out_dir``.

    :param link: ``"copy"`` (default) makes real files; ``"hard"`` /
        ``"symlink"`` avoids duplicating bytes when the blob fits.
    :param max_shards: refuse multi-layer restores above this to avoid
        writing absurdly large files from a mis-parsed manifest.
    :param output_name: override the generated filename (used by
        ``restore-all`` to disambiguate tags of the same model).
    """
    model_layers = model.model_layers
    if not model_layers:
        raise FileNotFoundError(
            f"model {model.reference!r} has no "
            "'application/vnd.ollama.image.model' layer"
        )

    denied = [l for l in model_layers if l.blob_access_error]
    if denied:
        raise PermissionError(
            "cannot access blob(s) for {}: {}".format(
                model.reference,
                ", ".join(f"{l.filename} ({l.blob_access_error})" for l in denied),
            )
        )
    missing = [l for l in model_layers if not l.blob_exists]
    if missing:
        raise FileNotFoundError(
            "missing blob(s) for {}: {}".format(
                model.reference,
                ", ".join(l.filename for l in missing),
            )
        )

    if len(model_layers) > max_shards:
        raise ValueError(
            f"{model.reference}: {len(model_layers)} model layers exceed "
            f"max_shards={max_shards}"
        )

    os.makedirs(out_dir, exist_ok=True)
    out_path = default_output_path(model, out_dir, name=output_name)
    # lexists 才能看见断链；exists 对断链返回 False，会漏报"输出已存在"。
    if os.path.lexists(out_path):
        if not overwrite:
            raise FileExistsError(f"output exists (use overwrite=True): {out_path}")
        if os.path.islink(out_path):
            # 必须摘掉链接本身再写：链接回退路径 shutil.copyfile(blob, link)
            # 会抛 SameFileError；分片拼接的 open(..., "wb") 更会跟随链接
            # 截断并写坏 Ollama 的 blob 文件。
            os.unlink(out_path)

    total_bytes = 0

    if len(model_layers) == 1:
        layer = model_layers[0]
        _emit_layer(layer.blob_path, out_path, link)
        total_bytes = layer.size or os.path.getsize(out_path)
    else:
        # Sharded GGUF: concatenate shards in manifest order.
        if link != "copy":
            link = "copy"  # concatenation requires a copy
        with open(out_path, "wb") as out:
            for layer in model_layers:
                with open(layer.blob_path, "rb") as src:
                    while True:
                        chunk = src.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                total_bytes += layer.size or os.path.getsize(layer.blob_path)
                if verbose:
                    print(f"  + {layer.filename}")

    note = ""
    reason = _verify_gguf(out_path)
    verified = not reason
    if not verified:
        note = reason
    elif link != "copy":
        note = f"link={link}"
    if total_bytes <= 0:
        total_bytes = os.path.getsize(out_path)

    result = RestoreResult(
        model=model,
        output_paths=[out_path],
        total_bytes=total_bytes,
        verified=verified,
        note=note,
    )
    return result


def _emit_layer(src: str, dst: str, link: str) -> None:
    if link in ("hard", "symlink"):
        try:
            _link_file(src, dst, hard=(link == "hard"))
            return
        except OSError:
            # Fall back to a plain copy; we never want to lose the result
            # just because the filesystem disallowed a link.
            pass
    shutil.copyfile(src, dst)


def _link_file(src: str, dst: str, hard: bool) -> None:
    if hard:
        # os.link() 没有 strict 这个关键字参数（Python 3.12 实测抛
        # TypeError: 'strict' is an invalid keyword argument for link()）。
        # 由于 _emit_layer 只捕获 OSError，该异常不会被回退成普通复制，
        # 导致 --link hard / restore-all --link hard 直接崩溃。
        os.link(src, dst)
    else:
        os.symlink(src, dst, target_is_directory=False)
