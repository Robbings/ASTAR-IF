# China AQI checkpoint evaluation

Run the commands from the repository root with Python 3.11 or later, NumPy,
SciPy, and a PyTorch build for your device. The GPU runs used batch size one
and approximately 10 GiB of device memory.

Download the [dataset archive](https://drive.google.com/file/d/1qbTwub4DD25kIpuoKi8Cq0UReedJMuQI/view)
and extract it next to the repository, then set the observation path:

```sh
observations=../ASTAR_air_quality_datasets/china_aqi/observations.npz
python -m reproduction.china_aqi.prepare "$observations" --seed 256
python -m reproduction.china_aqi.evaluate "$observations" --seed 256 --device cuda:0 --predictions /tmp/china-aqi-256.npz
python -m reproduction.china_aqi.score /tmp/china-aqi-256.npz
```

Repeat with seeds 42 and 2026 to evaluate all three checkpoints. Use
`--device cpu` for CPU inference. Each `model.pth` is a PyTorch state dict,
and the corresponding `results.json` records its SHA-256, selected epoch,
validation MAE and test scores.

## Observation and geography preprocessing

The observation file contains published hourly AQI values for 1,720 stations
in 2023, in `[hour, station]` order. The script applies the recorded per-station
mean and standard deviation from the first 70% of timestamps and derives
availability from finite readings. Each seed uses its recorded 1,204/172/344
train, validation and test station split. The test inputs are the available
observations at the 1,376 non-test stations.

Each test window spans 72 hours with stride 72. The final window is aligned
to the end of the year. Its 24-hour overlap is scored in both windows, as in
the recorded protocol. Evaluation reverses normalization before pooling all
valid test observations and calculating MAE, RMSE, WAPE, PCC and RSE. RSE is
MSE divided by target variance. The preprocessing check verifies a digest of
the scored station indices, time indices and targets for each seed.

The supplied context includes the split-specific geographic graphs, the
semantic graph, projected station coordinates, 10 station geography features
and 6 spatial-encoding features. The regular lattice contains 103 × 122
cells with standardized terrain and land-cover features. Rebuild the grid
from the supplied projected source cells with:

```sh
python -m reproduction.china_aqi.build_grid reproduction/china_aqi/source_grid /tmp/china-aqi-grid
```

The grid script uses linear interpolation inside the source convex hull.
For cells outside the hull, it evaluates the interpolant at the closest
point on the hull boundary. Input, grid and graph hashes are in the manifests.
