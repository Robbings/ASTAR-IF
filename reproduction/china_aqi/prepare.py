"""Prepare the fixed China AQI station split and held-out test windows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .score import targets_sha256


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results/china_aqi/astar"
SEEDS = (42, 256, 2026)
WINDOW = 72


def read_json(path):
    return json.loads(path.read_text())


def verify_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected input checksum for {path}")


def test_windows(observations, seed):
    """Yield normalized [time, station] windows, masks and the first hour index."""
    manifest = read_json(HERE / "inputs.json")
    if observations.suffix == ".npz":
        verify_file(observations, manifest["observations"]["observations.npz"])
        with np.load(observations, allow_pickle=False) as release:
            raw = release["values"]
    else:
        verify_file(observations, manifest["observations"]["pollution.npy"])
        raw = np.load(observations, allow_pickle=False)
    if list(raw.shape) != manifest["shape"]:
        raise ValueError(f"Unexpected observation shape {raw.shape}")

    protocol = read_json(HERE / "seeds.json")[str(seed)]
    mean = np.asarray(protocol["scaler_mean"], dtype=np.float32)
    std = np.asarray(protocol["scaler_std"], dtype=np.float32)
    split = protocol["station_split"]
    roster = sorted(split["train"] + split["valid"] + split["test"])
    if roster != list(range(raw.shape[1])):
        raise ValueError("The station split must cover every station exactly once")
    test_stations = np.zeros(raw.shape[1], dtype=bool)
    test_stations[split["test"]] = True
    observed = np.isfinite(raw)
    data = np.where(observed, (raw - mean) / std, np.float32(0))
    last = len(raw) - WINDOW
    for offset in range(0, last + WINDOW, WINDOW):
        start = min(offset, last)
        sl = slice(start, start + WINDOW)
        mask = observed[sl]
        batch = {
            "observed_data": data[sl],
            "observed_mask": mask,
            "gt_mask": mask,
            "cond_mask": mask & ~test_stations,
            "target_mask": mask & test_stations,
            "timepoints": np.arange(WINDOW, dtype=np.float32),
        }
        yield start, batch, mean, std


def target_values(start, batch, mean, std):
    mask = batch["target_mask"]
    hour, station = np.nonzero(mask)
    target = (batch["observed_data"] * std + mean)[mask]
    return (start + hour).astype(np.float32), station, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, help="China AQI observations.npz")
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    args = parser.parse_args()
    chunks = [target_values(*window) for window in test_windows(args.observations, args.seed)]
    time, station, target = map(np.concatenate, zip(*chunks))
    receipt = read_json(RESULTS / f"seed_{args.seed}" / "results.json")["run_context"]
    digest = targets_sha256(time, station, target)
    if (len(target), digest) != (receipt["scored_samples"], receipt["test_targets_sha256"]):
        raise ValueError("The prepared test targets differ from the published evaluation")
    print(json.dumps({"seed": args.seed, "windows": len(chunks), "scored_samples": len(target),
                      "test_targets_sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
