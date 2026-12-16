"""审查回归用例：覆盖此前"10 个测试全过但真实路径失效"的缺陷。"""
from __future__ import annotations

import json
import os
import struct

import pytest
from conftest import build_minimal_gguf

from ollama_gguf_restore.cli import main
from ollama_gguf_restore.manifest import list_models
from ollama_gguf_restore.restore import _verify_gguf, default_output_name


def _tree(root, tags=("latest",), name="mini", quant="q8_0", gguf=None):
    """建一个最小 Ollama models 树，返回 (models_dir, gguf_bytes)。"""
    gguf = gguf if gguf is not None else build_minimal_gguf()
    models = os.path.join(root, "models")
    blobs = os.path.join(models, "blobs")
    os.makedirs(blobs, exist_ok=True)
    open(os.path.join(blobs, "sha256-ggufmini"), "wb").write(gguf)
    cfg = {"architecture": "llama", "model_type": "llama", "file_type": quant}
    cfg_bytes = json.dumps(cfg).encode()
    open(os.path.join(blobs, "sha256-cfg"), "wb").write(cfg_bytes)
    manifest = {
        "schemaVersion": 2,
        "config": {"digest": "sha256:cfg", "size": len(cfg_bytes),
                   "mediaType": "application/vnd.ollama.image.model"},
        "layers": [{"digest": "sha256:ggufmini",
                    "mediaType": "application/vnd.ollama.image.model",
                    "size": len(gguf)}],
    }
    d = os.path.join(models, "manifests", "registry.ollama.ai", "library", name)
    os.makedirs(d, exist_ok=True)
    for tag in tags:
        with open(os.path.join(d, tag), "w", encoding="utf-8") as f:
            json.dump(manifest, f)
    return models, gguf


class TestCliErrors:
    def test_inspect_reports_missing_blob_instead_of_crashing(self, tmp_path, capsys):
        models, _ = _tree(str(tmp_path))
        os.remove(os.path.join(models, "blobs", "sha256-ggufmini"))
        rc = main(["inspect", "mini", "-d", models])
        out = capsys.readouterr().out
        assert rc == 0
        assert "MISSING" in out
        assert "skip GGUF header" in out

    def test_restore_missing_blob_is_a_clean_error(self, tmp_path, capsys):
        models, _ = _tree(str(tmp_path))
        os.remove(os.path.join(models, "blobs", "sha256-ggufmini"))
        rc = main(["restore", "mini", "-d", models, "-o", str(tmp_path / "out")])
        err = capsys.readouterr().err
        assert rc == 2
        assert "missing blob" in err
        assert "Traceback" not in err

    def test_unknown_model_is_a_clean_error(self, tmp_path, capsys):
        models, _ = _tree(str(tmp_path))
        rc = main(["restore", "nope", "-d", models, "-o", str(tmp_path / "out")])
        err = capsys.readouterr().err
        assert rc == 2
        assert "not found" in err and "available:" in err
        assert "Traceback" not in err

    def test_existing_output_is_a_clean_error(self, tmp_path, capsys):
        models, _ = _tree(str(tmp_path))
        out = str(tmp_path / "out")
        assert main(["restore", "mini", "-d", models, "-o", out]) == 0
        capsys.readouterr()
        rc = main(["restore", "mini", "-d", models, "-o", out])
        err = capsys.readouterr().err
        assert rc == 2 and "output exists" in err and "Traceback" not in err


class TestOutputNameCollision:
    def test_restore_all_keeps_tags_separate(self, tmp_path, capsys):
        models, gguf = _tree(str(tmp_path), tags=("latest", "v1"))
        out = str(tmp_path / "out")
        rc = main(["restore-all", "-d", models, "-o", out])
        printed = capsys.readouterr().out
        assert rc == 0, printed
        assert "[FAIL]" not in printed
        assert "restored 2 ok" in printed
        files = sorted(os.listdir(out))
        assert files == ["mini-latest-q8_0.gguf", "mini-v1-q8_0.gguf"]
        for f in files:
            assert open(os.path.join(out, f), "rb").read() == gguf

    def test_single_tag_keeps_documented_filename(self, tmp_path, capsys):
        models, _ = _tree(str(tmp_path))
        out = str(tmp_path / "out")
        assert main(["restore-all", "-d", models, "-o", out]) == 0
        capsys.readouterr()
        assert os.listdir(out) == ["mini-q8_0.gguf"]

    def test_include_tag_option(self, ollama_tree):
        from ollama_gguf_restore.discovery import resolve
        ref, _ = resolve("mini", ollama_tree["models_dir"])
        assert default_output_name(ref) == "mini-q8_0.gguf"
        assert default_output_name(ref, include_tag=True) == "mini-latest-q8_0.gguf"


class TestVerifyAndManifest:
    def test_truncated_gguf_is_not_verified(self, tmp_path):
        # 只有 magic + version + 计数，没有任何元数据；不应该报 [OK]
        bad = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 5)
        path = tmp_path / "bad.gguf"
        path.write_bytes(bad)
        assert _verify_gguf(str(path))

    def test_valid_gguf_still_verified(self, tmp_path):
        path = tmp_path / "ok.gguf"
        path.write_bytes(build_minimal_gguf())
        assert _verify_gguf(str(path)) == ""

    def test_malformed_layer_size_does_not_break_list(self, tmp_path):
        models = tmp_path / "models"
        d = models / "manifests" / "r" / "n" / "m"
        d.mkdir(parents=True)
        (d / "latest").write_text(json.dumps({
            "layers": [
                {"digest": "sha256:x", "mediaType": "application/vnd.ollama.image.model",
                 "size": "oops"},
                "not-a-dict",
            ],
        }))
        refs = list_models(str(models))
        assert len(refs) == 1
        assert len(refs[0].layers) == 1
        assert refs[0].model_size == 0
