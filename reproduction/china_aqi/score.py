"""Score matched predictions and targets in the original AQI units."""

import argparse
import hashlib
import json

import numpy as np


def metrics(prediction, target):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if target.ndim != 1 or prediction.shape != target.shape or target.size < 2:
        raise ValueError("Expected two matching vectors of scored observations")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Scored predictions and targets must be finite")
    absolute_target = np.abs(target).mean()
    target_variance = target.var()
    if absolute_target == 0 or target_variance == 0 or prediction.var() == 0:
        raise ValueError("WAPE, PCC and RSE require nondegenerate inputs")
    error = prediction - target
    mae = np.abs(error).mean()
    mse = np.square(error).mean()
    return {
        "MAE": float(mae),
        "RMSE": float(np.sqrt(mse)),
        "WAPE": float(100 * mae / absolute_target),
        "PCC": float(np.corrcoef(prediction, target)[0, 1]),
        "RSE": float(mse / target_variance),
    }


def targets_sha256(time, station, target):
    digest = hashlib.sha256()
    for values, dtype in ((time, "<f4"), (station, "<i8"), (target, "<f4")):
        digest.update(np.asarray(values, dtype=dtype).tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="NPZ with one-dimensional prediction and target arrays")
    args = parser.parse_args()
    with np.load(args.predictions, allow_pickle=False) as data:
        print(json.dumps(metrics(data["prediction"], data["target"]), indent=2))


if __name__ == "__main__":
    main()
