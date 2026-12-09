"""Resample the archived static geography onto a complete projected lattice."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def project_to_boundary(points, boundary):
    best_squared = np.full(len(points), np.inf)
    nearest = np.empty_like(points)
    for start, end in zip(boundary, np.roll(boundary, -1, axis=0)):
        edge = end - start
        fraction = np.clip(np.sum((points - start) * edge, axis=1) / np.sum(edge ** 2), 0, 1)
        projected = start + fraction[:, None] * edge
        squared = np.sum((points - projected) ** 2, axis=1)
        closer = squared < best_squared
        best_squared[closer] = squared[closer]
        nearest[closer] = projected[closer]
    return nearest, np.sqrt(best_squared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--target-cells', type=int, default=12844)
    args = parser.parse_args()
    source_coordinates = args.source / 'grid_coords_km.npy'
    source_features = args.source / 'grid.npy'
    coords = np.load(source_coordinates, allow_pickle=False).astype(np.float64)
    features = np.load(source_features, allow_pickle=False)
    west_south = coords.min(axis=0)
    east_north = coords.max(axis=0)
    width_km, height_km = east_north - west_south
    aspect = width_km / height_km
    height = int(np.sqrt(args.target_cells / aspect))
    width = int(height * aspect)
    if min(height, width) < 2:
        raise ValueError('The target lattice needs at least two rows and columns')
    x, y = np.meshgrid(np.linspace(west_south[0], east_north[0], width),
                       np.linspace(east_north[1], west_south[1], height))
    target = np.column_stack([x.ravel(), y.ravel()])
    linear = LinearNDInterpolator(coords, features)
    output = linear(target)
    extrapolated = ~np.isfinite(output).all(axis=1)
    boundary = coords[ConvexHull(coords).vertices]
    projected, distances = project_to_boundary(target[extrapolated], boundary)
    output[extrapolated] = linear(projected)
    # A tiny inward displacement handles roundoff on triangulation edges.
    failed = ~np.isfinite(output[extrapolated]).all(axis=1)
    if failed.any():
        inward = projected[failed] + 1e-10 * (coords.mean(axis=0) - projected[failed])
        output[np.flatnonzero(extrapolated)[failed]] = linear(inward)
    if not np.isfinite(output).all() or np.any(np.all(output == 0, axis=1)):
        raise ValueError('Unexpected empty or nonfinite geographic input')

    args.output.mkdir(parents=True, exist_ok=True)
    target_coordinates = args.output / 'grid_coords_km.npy'
    target_features = args.output / 'grid.npy'
    np.save(target_coordinates, target.astype(np.float32))
    np.save(target_features, output.astype(np.float32))
    np.save(args.output / 'boundary_extrapolated.npy', extrapolated.reshape(height, width))
    manifest = dict(method='linear triangulation with nearest-point hull boundary extension',
                    grid_budget=args.target_cells, height=height, width=width,
                    cells=len(target), source_cells=len(coords), feature_channels=features.shape[1],
                    extrapolated_cells=int(extrapolated.sum()),
                    boundary_distance_median_km=float(np.median(distances)) if len(distances) else 0.0,
                    boundary_distance_max_km=float(distances.max()) if len(distances) else 0.0,
                    source_features_sha256=digest(source_features), source_coordinates_sha256=digest(source_coordinates),
                    features_sha256=digest(target_features), coordinates_sha256=digest(target_coordinates),
                    bounds_km=[west_south.tolist(), east_north.tolist()])
    (args.output / 'grid_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
