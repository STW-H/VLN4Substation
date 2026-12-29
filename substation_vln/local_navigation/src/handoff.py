"""Stage 1 (global improved A*) to Stage 2 (local 3D-Mem inspection) handoff helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

from substation_vln.common.utils.io import read_json
from substation_vln.local_navigation.src.types import LocalPose, wrap_deg_180


@dataclass(frozen=True)
class Stage1Handoff:
    """Structured terminal handoff extracted from a Stage 1 planned route JSON."""

    route_path: Path | None
    equipment_name: str
    equipment_type: str | None
    start_pose: LocalPose
    raw_instruction: str = ""
    target_part_hint: str | None = None


def latest_stage1_route(route_dir: Path) -> Path:
    """Return the newest natural_language_route_*.json inside route_dir."""
    candidates = sorted(
        Path(route_dir).glob("natural_language_route_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No Stage 1 route JSON found in {route_dir}")
    return candidates[0]


def handoff_from_route_payload(
    payload: Mapping[str, Any],
    *,
    route_path: Path | None = None,
    default_zoom: float = 1.0,
) -> Stage1Handoff:
    """Parse Stage 1 terminal robot pose, gimbal pan/tilt, and target equipment."""
    states = (payload.get("route") or {}).get("states") or payload.get("states") or []
    if not states:
        raise ValueError("Stage 1 route JSON contains no route.states")
    terminal = states[-1]
    xy = terminal.get("xy")
    if not xy or len(xy) < 2:
        raise ValueError("Terminal route state missing 'xy'")

    if "yaw_deg" in terminal:
        body_yaw_deg = wrap_deg_180(float(terminal["yaw_deg"]))
    elif "yaw_rad" in terminal:
        body_yaw_deg = wrap_deg_180(math.degrees(float(terminal["yaw_rad"])))
    else:
        raise ValueError("Terminal route state missing 'yaw_deg'/'yaw_rad'")

    target = payload.get("target") or {}
    camera = (target.get("route_segment") or {}).get("camera") or payload.get("camera") or {}
    if "pan_deg" in camera:
        pan_deg = float(camera["pan_deg"])
    elif "pan_rad" in camera:
        pan_deg = math.degrees(float(camera["pan_rad"]))
    else:
        pan_deg = 0.0

    if "tilt_deg" in camera:
        tilt_deg = float(camera["tilt_deg"])
    elif "tilt_rad" in camera:
        tilt_deg = math.degrees(float(camera["tilt_rad"]))
    else:
        tilt_deg = 32.0

    eq_info = target.get("equipment") or payload.get("equipment") or {}
    plan = payload.get("instruction_plan") or {}
    equipment_name = str(
        eq_info.get("equipment_name")
        or plan.get("target_point")
        or ""
    ).strip()
    if not equipment_name:
        raise ValueError("Stage 1 route JSON missing target equipment_name")
    equipment_type_raw = eq_info.get("equipment_type")
    equipment_type = str(equipment_type_raw).strip() if equipment_type_raw else None

    part_hint_raw = plan.get("target_part") or target.get("part_name")
    part_hint = str(part_hint_raw).strip() if part_hint_raw else None

    return Stage1Handoff(
        route_path=route_path,
        equipment_name=equipment_name,
        equipment_type=equipment_type,
        start_pose=LocalPose(
            x=float(xy[0]),
            y=float(xy[1]),
            yaw_deg=body_yaw_deg,
            pan_deg=pan_deg,
            tilt_deg=tilt_deg,
            zoom=float(default_zoom),
        ),
        raw_instruction=str(plan.get("raw_instruction", "")).strip(),
        target_part_hint=part_hint,
    )


def load_stage1_handoff(route_json_path: Path, *, default_zoom: float = 1.0) -> Stage1Handoff:
    path = Path(route_json_path).expanduser().resolve()
    payload = read_json(path)
    return handoff_from_route_payload(payload, route_path=path, default_zoom=default_zoom)
