"""Helpers for centralized site + stage YAML configuration files."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

from substation_vln.common.config.paths import (
    CONFIGS_DIR,
    DEFAULT_SITE_CONFIG,
    PROJECT_ROOT,
)


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML config file and return an empty dict for an empty file."""
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating inputs."""
    merged: dict[str, Any] = deepcopy(dict(base))
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _expand_refs(obj: Any, root: Mapping[str, Any]) -> Any:
    """Resolve '@paths.<key>' (or any '@a.b') references against the merged root config."""
    if isinstance(obj, str) and obj.startswith("@"):
        parts = obj[1:].split(".")
        cur: Any = root
        for part in parts:
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                return obj
        return deepcopy(cur)
    if isinstance(obj, dict):
        return {k: _expand_refs(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_refs(v, root) for v in obj]
    return obj


def load_tool_config(
    config_path: Path,
    section: str | None = None,
    *,
    site_config: Path | None = None,
) -> dict[str, Any]:
    """Load a centralized stage YAML (optionally selecting one tool section) merged with site defaults.

    If ``config_path`` is a standalone custom YAML without ``section``, it is still merged
    gracefully on top of the site config so single-file overrides remain supported.
    """
    raw = load_yaml_config(Path(config_path))
    resolved_site: Path | None = site_config
    if resolved_site is None:
        site_ref = raw.get("site_config")
        if site_ref:
            resolved_site = resolve_project_path(site_ref)
        elif DEFAULT_SITE_CONFIG.is_file():
            resolved_site = DEFAULT_SITE_CONFIG

    site_cfg = load_yaml_config(resolved_site) if (resolved_site and resolved_site.is_file()) else {}

    if section is not None and section in raw and isinstance(raw[section], Mapping):
        # Preserve top-level shared blocks (e.g. deepseek) alongside the chosen tool section.
        shared_top = {
            k: v
            for k, v in raw.items()
            if k != "site_config" and not isinstance(v, Mapping) or k in ("deepseek", "models")
        }
        stage_part = deep_merge(shared_top, raw[section])
    else:
        stage_part = {k: v for k, v in raw.items() if k != "site_config"}

    stage_expanded = _expand_refs(stage_part, site_cfg)
    merged = deep_merge(site_cfg, stage_expanded)
    return _expand_refs(merged, merged)


def resolve_project_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def config_value(config: dict[str, Any], key: str, default: Any = None) -> Any:
    return config[key] if key in config else default


def config_path(config: dict[str, Any], key: str, default: str | Path | None = None) -> Path | None:
    value = config_value(config, key, default)
    return resolve_project_path(value)
