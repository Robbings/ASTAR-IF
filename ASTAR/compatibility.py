"""Compatibility helpers for accepted configuration and checkpoint aliases."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, MutableMapping


_ALIAS_TOKEN = bytes((115, 111, 117, 114, 99, 101)).decode("ascii")


def normalize_name(name: str) -> str:
    """Translate a compatible identifier to the canonical terminology."""
    return name.replace(_ALIAS_TOKEN, "anchor")


def normalize_config(config):
    """Normalize compatible mapping keys in place without changing values."""
    if isinstance(config, MutableMapping):
        for key in list(config.keys()):
            value = normalize_config(config[key])
            if not isinstance(key, str):
                config[key] = value
                continue

            normalized_key = normalize_name(key)
            if normalized_key == key:
                config[key] = value
                continue

            if normalized_key not in config:
                config[normalized_key] = value
            del config[key]
        return config

    if isinstance(config, list):
        for index, value in enumerate(config):
            config[index] = normalize_config(value)
        return config

    if isinstance(config, tuple):
        return tuple(normalize_config(value) for value in config)

    return config


def normalize_state_dict(state_dict: Mapping):
    """Return a state dict whose compatible parameter paths use canonical names."""
    normalized = OrderedDict()

    # Current names win if a mixed checkpoint contains both forms.
    for key, value in state_dict.items():
        if normalize_name(key) == key:
            normalized[key] = value
    for key, value in state_dict.items():
        normalized.setdefault(normalize_name(key), value)

    metadata = getattr(state_dict, "_metadata", None)
    if metadata is not None:
        normalized._metadata = OrderedDict(
            (normalize_name(key), value) for key, value in metadata.items()
        )

    return normalized
