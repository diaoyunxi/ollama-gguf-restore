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
        # 非 dict 层可能是必需分片，静默丢弃会写出残缺 GGUF：跳过整个 manifest
        refs = list_models(str(models))
        assert refs == []

    def test_malformed_size_and_infinite_size_do_not_break_list(self, tmp_path):
        models = tmp_path / "models"
        d = models / "manifests" / "r" / "n" / "m"
        d.mkdir(parents=True)
        (d / "latest").write_text(json.dumps({
            "layers": [
                {"digest": "sha256:x", "mediaType": "application/vnd.ollama.image.model",
                 "size": "oops"},
                {"digest": "sha256:y", "mediaType": "application/vnd.ollama.image.model",
                 "size": float("inf")},
            ],
        }))
        refs = list_models(str(models))
        assert len(refs) == 1
        assert [l.size for l in refs[0].layers] == [0, 0]

    def test_non_list_layers_container_does_not_break_list(self, tmp_path):
        models = tmp_path / "models"
        d = models / "manifests" / "r" / "n" / "m"
        d.mkdir(parents=True)
        (d / "latest").write_text(json.dumps({"layers": 12345}))
        assert list_models(str(models)) == []


class TestReviewFollowups:
    def test_overwrite_symlink_output_is_safe(self, tmp_path):
        """重复 --link symlink --overwrite 不能因写穿链接而失败或破坏 blob。"""
        import os
        from ollama_gguf_restore.discovery import resolve
        from ollama_gguf_restore.restore import restore_model

        models, gguf = _tree(str(tmp_path))
        ref, _ = resolve("mini", models)
        out = str(tmp_path / "out")
        first = restore_model(ref, out, link="symlink")
        assert os.path.islink(first.output_path)
        blob = os.path.join(models, "blobs", "sha256-ggufmini")

        second = restore_model(ref, out, link="symlink", overwrite=True)
        assert second.verified, second.note
        with open(second.output_path, "rb") as f:
            assert f.read() == gguf
        with open(blob, "rb") as f:
            assert f.read() == gguf, "源 blob 不能被覆盖写坏"

    def test_output_name_must_be_basename(self, tmp_path):
        from ollama_gguf_restore.restore import default_output_path
        models, _ = _tree(str(tmp_path))
        from ollama_gguf_restore.discovery import resolve
        ref, _ = resolve("mini", models)
        for bad in ("../escape.gguf", "/tmp/absolute.gguf", "sub/dir.gguf", ".."):
            try:
                default_output_path(ref, str(tmp_path / "out"), name=bad)
            except ValueError:
                continue
            raise AssertionError(f"应拒绝非 basename: {bad}")

    def test_corrupt_large_gguf_is_not_verified(self, tmp_path):
        # > 8MB，magic/版本/计数合法，但元数据是垃圾：不能因为文件大就报 OK
        bad = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 5)
        bad = bad + b"\xff" * (9 * 1024 * 1024)
        path = tmp_path / "corrupt.gguf"
        path.write_bytes(bad)
        assert _verify_gguf(str(path)), "损坏的大文件必须报出原因"

    def test_oserror_in_main_is_clean(self, tmp_path, capsys, monkeypatch):
        from ollama_gguf_restore import cli
        models, _ = _tree(str(tmp_path))
        monkeypatch.setattr(cli, "cmd_restore",
                            lambda args: (_ for _ in ()).throw(OSError("disk full")))
        assert main(["restore", "mini", "-d", models]) == 2
        assert "disk full" in capsys.readouterr().err
        assert "Traceback" not in capsys.readouterr().err

    def test_restore_all_unique_names_across_namespaces(self, tmp_path, capsys):
        # 两个命名空间下同名同 tag 同量化：带 tag 后依然撞名，必须加序号区分
        models, gguf = _tree(str(tmp_path))
        for ns in ("ns1", "ns2"):
            src = os.path.join(models, "manifests", "registry.ollama.ai", "library", "mini", "latest")
            d = os.path.join(models, "manifests", "registry.ollama.ai", ns, "mini")
            os.makedirs(d, exist_ok=True)
            with open(src, encoding="utf-8") as f:
                content = f.read()
            with open(os.path.join(d, "latest"), "w", encoding="utf-8") as f:
                f.write(content)
        out = str(tmp_path / "out")
        rc = main(["restore-all", "-d", models, "-o", out])
        printed = capsys.readouterr().out
        assert rc == 0, printed
        assert "[FAIL]" not in printed
        assert len(os.listdir(out)) == 3, printed
        for f in os.listdir(out):
            assert open(os.path.join(out, f), "rb").read() == gguf

    def test_restore_all_continues_after_oserror(self, tmp_path, capsys, monkeypatch):
        from ollama_gguf_restore import cli
        models, _ = _tree(str(tmp_path), tags=("latest", "v1"))
        calls = {"n": 0}
        orig = cli.restore_model

        def flaky(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("permission denied")
            return orig(*a, **kw)

        monkeypatch.setattr(cli, "restore_model", flaky)
        rc = main(["restore-all", "-d", models, "-o", str(tmp_path / "out")])
        printed = capsys.readouterr().out
        assert rc == 2
        assert "[FAIL]" in printed and "permission denied" in printed
        assert "restored" in printed, "单个 OSError 不应中断汇总"


class TestMalformedManifestFields:
    """manifest 里的字段类型不符合约定时，枚举与 CLI 不应抛 traceback。"""

    @staticmethod
    def _rewrite_manifest(models, mutate):
        path = os.path.join(
            models, "manifests", "registry.ollama.ai", "library", "mini", "latest"
        )
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
        mutate(manifest)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        return path

    @pytest.mark.parametrize(
        "value", ["sha256:cfg", ["sha256:cfg"], 42, None]
    )
    def test_non_dict_config_is_ignored(self, tmp_path, capsys, value):
        models, _ = _tree(str(tmp_path))
        self._rewrite_manifest(models, lambda m: m.__setitem__("config", value))
        refs = list_models(models)
        assert len(refs) == 1
        assert refs[0].config is None
        assert main(["list", "-d", models]) == 0
        assert "Traceback" not in capsys.readouterr().err

    @pytest.mark.parametrize("value", [123, None, ["sha256:ggufmini"]])
    def test_non_string_digest_manifest_is_skipped(self, tmp_path, value):
        models, _ = _tree(str(tmp_path))
        self._rewrite_manifest(
            models, lambda m: m["layers"][0].__setitem__("digest", value)
        )
        assert list_models(models) == []

    def test_non_string_model_field_falls_back_to_path(self, tmp_path, capsys):
        models, _ = _tree(str(tmp_path))
        self._rewrite_manifest(models, lambda m: m.__setitem__("model", ["x"]))
        refs = list_models(models)
        assert len(refs) == 1
        assert refs[0].qualified_name.endswith("/library/mini")
        assert main(["inspect", "mini", "-d", models, "--no-gguf"]) == 0
        assert "Traceback" not in capsys.readouterr().err

    def test_non_object_manifest_is_skipped(self, tmp_path):
        models, _ = _tree(str(tmp_path))
        path = os.path.join(
            models, "manifests", "registry.ollama.ai", "library", "mini", "latest"
        )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(["not", "a", "manifest"], f)
        assert list_models(models) == []
