# ASTAR

ASTAR (Anchor-based SpatioTemporal Air quality Reconstruction) combines hourly station observations with geographic context through latent spatial anchors. Model source files are in `ASTAR/`. Per-seed scores are in `results/`.

[Download the four air-quality datasets](https://drive.google.com/file/d/1qbTwub4DD25kIpuoKi8Cq0UReedJMuQI/view). The archive includes hourly AQI36, Beijing PM2.5, Guangzhou PM2.5 and China AQI observations, station coordinates and station splits for seeds 42, 256 and 2026.

Dataset archive SHA-256 `fecb6751f44864cbb411fb63c945f8d31617d2203d70c4208e9b83c942f3abf6`.

## China AQI

The 2023 China AQI checkpoints were trained from random initialization and
selected by validation MAE. Results are the mean and sample standard deviation
across seeds 42, 256 and 2026.

| MAE ↓ | RMSE ↓ | WAPE (%) ↓ | PCC ↑ | RSE ↓ |
| ---: | ---: | ---: | ---: | ---: |
| **8.074 ± 0.177** | **14.533 ± 0.584** | **13.426 ± 0.186** | **0.9580 ± 0.0030** | **0.0826 ± 0.0054** |

[Per-seed scores and checkpoints](results/china_aqi/astar/) ·
[Data preparation and evaluation](reproduction/china_aqi/README.md)
