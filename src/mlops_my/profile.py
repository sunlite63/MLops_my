"""Время CPU-инференса, аллокации операторов и Chrome Trace для Perfetto."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from mlops_my.integrity import require_lineage, validate_prepared
from mlops_my.model import load_checkpoint
from mlops_my.utils import write_json


def profile_model(checkpoint: Path, prepared: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    predictor, metadata = load_checkpoint(checkpoint)
    require_lineage(metadata, validate_prepared(prepared))
    with np.load(prepared / "splits.npz", allow_pickle=False) as data:
        batch = torch.from_numpy(data["val_x"][:32])
    repeats = 100
    with torch.inference_mode():
        for _ in range(10):
            predictor(batch)
        start = perf_counter()
        for _ in range(repeats):
            predictor(batch)
        elapsed = perf_counter() - start
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as trace:
            predictor(batch)
    output.mkdir(parents=True, exist_ok=True)
    trace.export_chrome_trace(str(output / "trace.json"))
    result = {
        "ms_per_batch": elapsed * 1000 / repeats,
        "batch_size": len(batch),
        "positive_cpu_operator_allocations_bytes": sum(
            max(0, event.self_cpu_memory_usage) for event in trace.events()
        ),
    }
    write_json(output / "metrics.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/train/model.pt"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/profile"))
    args = parser.parse_args()
    print(json.dumps(profile_model(args.checkpoint, args.prepared, args.output), indent=2))


if __name__ == "__main__":
    main()
