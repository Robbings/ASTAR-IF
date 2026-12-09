"""Normalize ASTAR ablation names from lists, mappings, or config strings."""

from collections.abc import Iterable, Mapping

import yaml

from ASTAR.compatibility import normalize_name


def normalize_ablations(value):
    if isinstance(value, Mapping):
        value = value.get("ablations", [])
    if value is None or value is False:
        return []
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in {"", "none", "null", "[]"}:
            return []
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = yaml.safe_load(value)
            except yaml.YAMLError:
                parsed = None
            return normalize_ablations(parsed if isinstance(parsed, list) else value[1:-1])
        if "," in value:
            return normalize_ablations(value.split(","))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1].strip()
        return [normalize_name(value)] if value else []
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
        return list(dict.fromkeys(tag for element in value for tag in normalize_ablations(element)))
    return normalize_ablations(str(value))


def normalize_ablation_set(value):
    return set(normalize_ablations(value))
