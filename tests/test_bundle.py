import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from mlops_my.bundle import digest, publish_bundle, resolve_model_path


def source_pair(root: Path, value: str) -> Path:
    folder = root / value
    folder.mkdir()
    (folder / "model.onnx").write_bytes(value.encode())
    (folder / "model.json").write_text(
        json.dumps(
            {
                "onnx_sha256": digest(folder / "model.onnx"),
                "model_version": value,
            }
        )
    )
    return folder


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["copy", "directory", "pointer"])
def test_interrupted_publication_preserves_active_pair(tmp_path: Path, failure: str) -> None:
    old, new = source_pair(tmp_path, "old"), source_pair(tmp_path, "new")
    destination = tmp_path / "published"
    previous = publish_bundle(old, destination)
    before = (destination / "current.json").read_bytes()
    real_replace, real_copy = Path.replace, shutil.copyfile

    def replace(path: Path, target: Path):
        if (failure == "directory" and path.name.startswith(".stage-")) or (
            failure == "pointer" and Path(target).name == "current.json"
        ):
            raise OSError("simulated interruption")
        return real_replace(path, target)

    def copy(source, target):
        if failure == "copy":
            raise OSError("simulated copy failure")
        return real_copy(source, target)

    with patch.object(Path, "replace", replace), patch("mlops_my.bundle.shutil.copyfile", copy):
        with pytest.raises(OSError):
            publish_bundle(new, destination)
    assert (destination / "current.json").read_bytes() == before
    assert resolve_model_path(destination / "current.json") == previous
    assert previous.read_bytes() == b"old"
    assert json.loads(previous.with_suffix(".json").read_text())["model_version"] == "old"
    assert not list(destination.glob(".current-*.tmp"))
    assert not list((destination / "releases").glob(".stage-*"))


@pytest.mark.integration
def test_publication_idempotent_and_supports_old_cli_path(tmp_path: Path) -> None:
    source = source_pair(tmp_path, "first")
    destination = tmp_path / "published"
    first = publish_bundle(source, destination)
    assert publish_bundle(source, destination) == first
    assert resolve_model_path(destination) == first
    assert resolve_model_path(destination / "model.onnx") == first
    (source / "model.onnx").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="отклонена"):
        publish_bundle(source, destination)
    assert resolve_model_path(destination) == first


@pytest.mark.integration
def test_permissions_allow_nonroot_serving(tmp_path: Path) -> None:
    source = source_pair(tmp_path, "first")
    original = os.umask(0o077)
    try:
        destination = tmp_path / "published"
        model = publish_bundle(source, destination)
    finally:
        os.umask(original)
    if os.name != "nt":
        assert destination.stat().st_mode & 0o777 == 0o755
        assert model.parent.stat().st_mode & 0o777 == 0o755
        assert model.stat().st_mode & 0o777 == 0o644
        assert (destination / "current.json").stat().st_mode & 0o777 == 0o644


@pytest.mark.unit
def test_rejects_corrupted_pointer_and_release(tmp_path: Path) -> None:
    (tmp_path / "current.json").write_text('{"schema_version":1,"release":"../escape"}')
    with pytest.raises(ValueError, match="указатель"):
        resolve_model_path(tmp_path)
    model = publish_bundle(source_pair(tmp_path, "first"), tmp_path / "published")
    model.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Повреждена"):
        resolve_model_path(model.parents[2])


@pytest.mark.integration
@pytest.mark.parametrize("changed", ["model.onnx", "model.json", "both"])
def test_changed_source_during_copy_preserves_active_release(tmp_path: Path, changed: str) -> None:
    old, new = source_pair(tmp_path, "old"), source_pair(tmp_path, "new")
    destination = tmp_path / "published"
    previous = publish_bundle(old, destination)
    before = (destination / "current.json").read_bytes()
    real_copy = shutil.copyfile

    def copy(source, target):
        if Path(source).name == "model.onnx":
            if changed in ("model.onnx", "both"):
                (new / "model.onnx").write_bytes(b"concurrent update")
            if changed in ("model.json", "both"):
                (new / "model.json").write_text(
                    json.dumps(
                        {"onnx_sha256": digest(new / "model.onnx"), "model_version": "other"}
                    )
                )
        return real_copy(source, target)

    with patch("mlops_my.bundle.shutil.copyfile", copy):
        with pytest.raises(ValueError, match="источник изменился"):
            publish_bundle(new, destination)
    assert (destination / "current.json").read_bytes() == before
    assert resolve_model_path(destination) == previous
    assert not list((destination / "releases").glob(".stage-*"))
    assert not list(destination.glob(".current-*.tmp"))
