"""Evaluate a released ASTAR checkpoint on its China AQI station split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ASTAR.compatibility import normalize_state_dict
from ASTAR.models import ASTAR

from .prepare import HERE, RESULTS, SEEDS, read_json, target_values, test_windows, verify_file
from .score import metrics, targets_sha256


def load_model(seed, device, checkpoint):
    context = HERE / "context"
    graph = context / f"seed_{seed}"
    for name, digest in read_json(HERE / "inputs.json")["context"].items():
        path = context / name
        if path.parent in (context, graph):
            verify_file(path, digest)

    config = read_json(HERE / "config.json")
    config["seed"] = seed
    config["dataset"]["adj_dir"] = str(graph)
    config["recp"]["embedding_dir"] = str(context)
    adj = np.load(graph / "adj_geo.npy", allow_pickle=False)
    model = ASTAR(config, str(device), adj).to(device)
    model.station_coords_km = torch.as_tensor(np.load(context / "station_coords_km.npy"), device=device)
    model.anchor_grid_features = torch.as_tensor(np.load(context / "grid.npy"), device=device)
    model.anchor_grid_coords_km = torch.as_tensor(np.load(context / "grid_coords_km.npy"), device=device)
    model._ensure_anchor_branch()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(normalize_state_dict(weights), strict=True)
    return model.eval()


@torch.inference_mode()
def evaluate(model, path, seed):
    chunks = {key: [] for key in ("time", "station", "target", "prediction")}
    for start, batch, mean, std in test_windows(path, seed):
        inputs = {key: torch.from_numpy(values[None]) for key, values in batch.items()}
        predicted = model.evaluate(inputs, n_samples=1)[0][0, 0].T.cpu().numpy()
        time, station, target = target_values(start, batch, mean, std)
        prediction = (predicted * std + mean)[batch["target_mask"]]
        for key, values in zip(chunks, (time, station, target, prediction)):
            chunks[key].append(values)
    return {key: np.concatenate(values) for key, values in chunks.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, help="China AQI observations.npz")
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--device", default="cuda:0", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--predictions", type=Path, help="Optional output NPZ for separate scoring")
    args = parser.parse_args()

    seed_dir = RESULTS / f"seed_{args.seed}"
    result = read_json(seed_dir / "results.json")
    checkpoint = seed_dir / "model.pth"
    receipt = result["run_context"]
    verify_file(checkpoint, receipt["checkpoint_sha256"])
    torch.set_num_threads(2)
    model = load_model(args.seed, torch.device(args.device), checkpoint)
    scored = evaluate(model, args.observations, args.seed)
    digest = targets_sha256(scored["time"], scored["station"], scored["target"])
    if (len(scored["target"]), digest) != (receipt["scored_samples"], receipt["test_targets_sha256"]):
        raise ValueError("The test targets differ from the published evaluation")
    if args.predictions:
        with args.predictions.open("wb") as stream:
            np.savez_compressed(stream, **scored)
    print(json.dumps(metrics(scored["prediction"], scored["target"]), indent=2))


if __name__ == "__main__":
    main()
