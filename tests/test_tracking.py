from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.store.entities.paged_list import PagedList

from mlops_my import registry
from mlops_my.integrity import LINEAGE_KEYS
from mlops_my.tracking import configure_tracking, iter_runs, ranked_runs
from mlops_my.utils import read_json


@pytest.mark.unit
def test_run_pagination_reads_next_token_and_stops() -> None:
    client = Mock(spec=MlflowClient)
    client.search_runs.side_effect = [PagedList(["first"], "next"), PagedList(["last"], None)]
    assert list(iter_runs(client, ["1"], filter_string="query", order_by=["ordering"])) == [
        "first",
        "last",
    ]
    calls = client.search_runs.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["page_token"] is None
    assert calls[1].kwargs["page_token"] == "next"
    assert all(call.kwargs["filter_string"] == "query" for call in calls)


@pytest.mark.unit
def test_existing_model_version_on_second_page_is_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    client = Mock(spec=MlflowClient)
    client.search_model_versions.side_effect = [
        PagedList([SimpleNamespace(tags={"source_run": "other"})], "next"),
        PagedList([SimpleNamespace(tags={"source_run": "chosen"}, version="7")], None),
    ]
    register = Mock(side_effect=AssertionError("Duplicate registration"))
    monkeypatch.setattr(registry.mlflow, "register_model", register)
    assert (
        registry._version(client, "model", SimpleNamespace(info=SimpleNamespace(run_id="chosen")))
        == "7"
    )
    assert client.search_model_versions.call_args_list[1].kwargs["page_token"] == "next"
    register.assert_not_called()


@pytest.mark.integration
def test_ranking_includes_finished_run_after_first_thousand(prepared: Path, tracking: Path) -> None:
    metadata = read_json(prepared / "metadata.json")
    configure_tracking("large-history")
    client = MlflowClient()
    experiment = client.get_experiment_by_name("large-history")
    assert experiment is not None
    last = None
    for index in range(1001):
        run = client.create_run(
            experiment.experiment_id,
            tags={**{key: str(metadata[key]) for key in LINEAGE_KEYS}, "model_uri": "models:/stub"},
        )
        client.log_batch(
            run.info.run_id,
            metrics=[Metric("best_val_accuracy", 0.5 if index == 1000 else 0.9, index, 0)],
        )
        client.set_terminated(run.info.run_id)
        last = run.info.run_id
    runs = ranked_runs(
        "large-history",
        metadata["dataset_sha256"],
        metadata["split_sha256"],
        metadata["prepared_sha256"],
    )
    assert len(runs) == 1001
    assert runs[-1].info.run_id == last
