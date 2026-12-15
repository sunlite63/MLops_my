from pathlib import Path
from unittest.mock import patch

import mlflow.pytorch
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from mlops_my.config import TrainConfig
from mlops_my.registry import promote
from mlops_my.train import train_model


@pytest.mark.integration
def test_promotion_verifies_before_alias_and_rolls_back_partial_commit(
    prepared: Path, tracking: Path
) -> None:
    config = TrainConfig(epochs=1, hidden_size=8)
    for name in ("one", "two"):
        train_model(config, prepared, tracking / name, experiment="failure-cases", name=name)
    output = tracking / "registry"
    selected = promote("failure-cases", "failure-model", prepared, output)
    client = MlflowClient()
    old_files = {name: (output / name).read_bytes() for name in ("champion.pt", "selection.json")}
    with patch(
        "mlops_my.registry.mlflow.pytorch.load_model", side_effect=ConnectionError("offline")
    ):
        with pytest.raises(ConnectionError):
            promote("failure-cases", "failure-model", prepared, output)
    assert (
        str(client.get_model_version_by_alias("failure-model", "champion").version)
        == selected["champion_version"]
    )
    for name, contents in old_files.items():
        assert (output / name).read_bytes() == contents
    # Прежняя активная версия намеренно отличается от нового кандидата.
    previous = {"champion": selected["versions"][0], "challenger": selected["versions"][1]}
    for alias, version in previous.items():
        client.set_registered_model_alias("failure-model", alias, version)
    real_set = MlflowClient.set_registered_model_alias
    fail = [True]

    def interrupted(self, name, alias, version):
        result = real_set(self, name, alias, version)
        if alias == "champion" and fail[0]:
            fail[0] = False
            raise ConnectionError("response lost after server accepted alias")
        return result

    with patch.object(MlflowClient, "set_registered_model_alias", interrupted):
        with pytest.raises(ConnectionError):
            promote("failure-cases", "failure-model", prepared, output)
    for alias, version in previous.items():
        assert str(client.get_model_version_by_alias("failure-model", alias).version) == version
    for name, contents in old_files.items():
        assert (output / name).read_bytes() == contents
    # При отсутствии прежних alias откат должен удалить новые alias.
    for alias in previous:
        client.delete_registered_model_alias("failure-model", alias)
    real_load = mlflow.pytorch.load_model

    def unavailable_alias(uri, *args, **kwargs):
        if "@champion" in uri:
            raise ConnectionError("alias confirmation unavailable")
        return real_load(uri, *args, **kwargs)

    with patch("mlops_my.registry.mlflow.pytorch.load_model", unavailable_alias):
        with pytest.raises(ConnectionError):
            promote("failure-cases", "failure-model", prepared, output)
    for alias in previous:
        with pytest.raises(MlflowException):
            client.get_model_version_by_alias("failure-model", alias)
    assert len(client.search_model_versions("name = 'failure-model'")) == 2


@pytest.mark.integration
def test_unknown_run_ids_do_not_promote(prepared: Path, tracking: Path) -> None:
    with pytest.raises(ValueError):
        promote(
            "missing-runs", "missing-model", prepared, tracking / "registry", run_ids={"not-a-run"}
        )
