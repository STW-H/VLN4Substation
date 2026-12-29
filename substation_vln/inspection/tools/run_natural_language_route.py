#!/usr/bin/env python3
"""Parse a natural-language inspection request and generate a complete displayed route."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")

import cv2
import numpy as np


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from substation_vln.common.config.loader import load_tool_config, load_yaml_config, resolve_project_path  # noqa: E402
from substation_vln.common.config.paths import CONFIGS_DIR  # noqa: E402
from substation_vln.common.utils.io import read_json, write_json  # noqa: E402
from substation_vln.global_navigation.src.planner import plan_route  # noqa: E402
from substation_vln.global_navigation.src.visualization.route import draw_route_segments  # noqa: E402
from substation_vln.mapping.src.map_builder.grid import GridSpec  # noqa: E402
from substation_vln.mapping.src.visualization.orthophoto import load_aligned_ortho_thumbnail  # noqa: E402
from substation_vln.inspection.src.tasks import (  # noqa: E402
    DeepSeekRouteParser,
    RoutePlan,
    build_semantic_catalog,
    validate_catalog_references,
)


DEFAULT_CONFIG = CONFIGS_DIR / "inspection.yaml"


def load_saved_plan(path: Path) -> RoutePlan:
    payload = read_json(path)
    plan_payload = payload.get("instruction_plan", payload)
    parser = plan_payload.get("parser", {})
    return RoutePlan.from_model_response(
        plan_payload,
        raw_instruction=str(plan_payload.get("raw_instruction", "loaded plan")),
        provider=str(parser.get("provider", "deepseek")),
        model=str(parser.get("model", "deepseek-v4-pro")),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse natural language and plan a displayed inspection route.")
    parser.add_argument("--plan-json", type=Path, help="Use an already parsed plan without calling DeepSeek")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    config = load_tool_config(args.config, section="run_natural_language_route")
    configured_instruction = str(config.get("instruction", "")).strip()
    if args.plan_json is None and not configured_instruction:
        raise SystemExit("config.instruction 不能为空。")
    paths = config["paths"]
    planning_metadata = read_json(resolve_project_path(paths["planning_metadata"]))
    regions_metadata = read_json(resolve_project_path(paths["goal_regions_metadata"]))
    starts = read_json(resolve_project_path(paths["robot_start_points"]))
    equipment_items = regions_metadata["equipment"]
    semantic_catalog = build_semantic_catalog(starts, equipment_items)
    start_catalog = semantic_catalog["robot_start_points"]
    equipment_catalog = semantic_catalog["inspection_equipment"]
    write_json(resolve_project_path(paths["task_semantic_catalog"]), semantic_catalog)

    if args.plan_json:
        plan = load_saved_plan(args.plan_json.expanduser().resolve())
    else:
        deepseek = config["deepseek"]
        task_parser = DeepSeekRouteParser(
            api_key_env=str(deepseek.get("api_key_env", "DEEPSEEK_API_KEY")),
            api_key_file=(
                resolve_project_path(deepseek["api_key_file"])
                if deepseek.get("api_key_file")
                else None
            ),
            base_url=str(deepseek.get("base_url", "https://api.deepseek.com")),
            model=str(deepseek.get("model", "deepseek-v4-pro")),
            timeout_s=float(deepseek.get("timeout_s", 60.0)),
        )
        try:
            plan = task_parser.parse(
                configured_instruction,
                available_start_points=start_catalog,
                available_equipment=equipment_catalog,
            )
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(f"DeepSeek任务解析失败：{exc}") from exc

    equipment_by_name = {str(item["equipment_name"]): item for item in equipment_items}
    try:
        validate_catalog_references(plan, semantic_catalog)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    mode_path = resolve_project_path(paths["movement_mode_dir"]) / f"{plan.movement_mode}.yaml"
    if not mode_path.exists():
        raise SystemExit(f"Movement-mode config does not exist: {mode_path}")
    mode_config = load_yaml_config(mode_path)
    grid = GridSpec.from_dict(planning_metadata["grid"])
    seed = args.random_seed
    if seed is None:
        seed = config.get("start", {}).get("random_seed")
    try:
        with (
            np.load(resolve_project_path(paths["planning_map"])) as map_data,
            np.load(resolve_project_path(paths["goal_regions"])) as region_data,
        ):
            result = plan_route(
                starts=starts,
                start_point=plan.start_point,
                intermediate_points=plan.intermediate_points,
                equipment=equipment_by_name[plan.target_point],
                movement_mode=plan.movement_mode,
                mode_config=mode_config,
                grid=grid,
                map_data=map_data,
                region_data=region_data,
                yaw_deg=float(config.get("start", {}).get("yaw_deg", 0.0)),
                random_seed=None if seed is None else int(seed),
            )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = resolve_project_path(paths["output_dir"])
    output_stem = f"natural_language_route_{timestamp}_{plan.movement_mode}"
    output_json = output_dir / f"{output_stem}.json"
    output_png = output_dir / f"{output_stem}.png"
    payload = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "instruction_plan": plan.to_dict(),
        "movement_mode_config": str(mode_path),
        **result.payload,
        "outputs": {"json": str(output_json), "image": str(output_png)},
    }
    write_json(output_json, payload)
    background = load_aligned_ortho_thumbnail(
        resolve_project_path(paths["ortho_image"]),
        resolve_project_path(paths["ortho_metadata"]),
        resolve_project_path(paths["ortho_thumbnail_2k"]),
        grid,
        max_resolution=int(config.get("display", {}).get("ortho_max_resolution", 2048)),
    )
    rendered = draw_route_segments(
        background,
        result.segment_states,
        result.checkpoints,
        plan.movement_mode,
        output_png,
        int(config.get("display", {}).get("path_line_width", 3)),
    )
    print(f"解析模式：{plan.movement_mode}")
    if plan.movement_mode_reason:
        print(f"模式理由：{plan.movement_mode_reason}")
    print(f"选择起点：{payload['selected_start']['start_point_name']}")
    print(f"规划分段：{len(payload['segments'])}，总长度：{payload['route']['length_m']:.3f} m")
    print(f"结果：{output_json}")
    print(f"展示：{output_png}")
    if not args.no_display:
        display = config.get("display", {})
        scale = min(
            int(display.get("max_window_width", 1400)) / grid.width,
            int(display.get("max_window_height", 1000)) / grid.height,
            1.0,
        )
        shown = cv2.resize(
            rendered,
            (max(1, round(grid.width * scale)), max(1, round(grid.height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        cv2.imshow(str(display.get("window_name", "Natural-language inspection route")), shown)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
