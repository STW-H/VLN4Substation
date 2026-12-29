#!/usr/bin/env python3
"""Verify that all offline mapping, goal-region, model, and annotation prerequisites are ready."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from typing import Any, Mapping

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from substation_vln.common.config.loader import load_tool_config, resolve_project_path
from substation_vln.common.config.paths import (
    ANNOTATIONS_ERFEISHAN_DIR,
    CHECKPOINTS_DIR,
    CONFIGS_DIR,
    DEFAULT_AXIS_CORRECTED_POINTCLOUD,
    ORTHOPHOTO_ERFEISHAN_DIR,
    PLANNING_OUTPUTS_ERFEISHAN_DIR,
)
from substation_vln.common.models import HOST, PORT, QWEN_MODEL
from substation_vln.common.utils.io import read_json
from substation_vln.local_navigation.src.priors.loader import PriorLoader

DEFAULT_CONFIG = CONFIGS_DIR / "local_navigation.yaml"


@dataclass(frozen=True)
class CheckItem:
    stage: str
    name: str
    status: str  # "OK" | "WARN" | "FAIL"
    detail: str
    fix_command: str = ""


def _check_registration_matrix(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"缺少配准文件 {path}"
    try:
        payload = read_json(path)
    except Exception as exc:
        return False, f"配准文件无法解析: {exc}"
    mat = payload.get("final_matrix")
    if mat is None:
        mat = payload.get("transform_gaussian_to_pointcloud")
    if not isinstance(mat, list) or len(mat) != 4 or any(not isinstance(r, list) or len(r) != 4 for r in mat):
        return False, f"配准文件缺少合法 4x4 final_matrix 字段 ({path})"
    key_used = "final_matrix" if "final_matrix" in payload else "transform_gaussian_to_pointcloud"
    return True, f"已就绪 ({key_used})"


def _check_qwen_server(port: int, timeout_s: float = 2.0) -> tuple[bool, str]:
    conn = HTTPConnection(HOST, int(port), timeout=timeout_s)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read().decode(errors="replace")
        if resp.status != 200:
            return False, f"HTTP {resp.status}"
        data = json.loads(body)
        models = [m.get("id") for m in data.get("data", ())]
        return True, f"已启动 (port={port}, models={models})"
    except Exception as exc:
        return False, f"未连接 ({exc})"
    finally:
        conn.close()


def run_prerequisite_checks(
    cfg: Mapping[str, Any],
    *,
    equipment: str | None = None,
    part: str | None = None,
    ablation_mode: str = "full_prior",
    check_qwen_live: bool = False,
    qwen_port: int | None = None,
    axis_corrected_pointcloud: Path | None = None,
    orthophoto_image: Path | None = None,
    merged_annotations: Path | None = None,
    goal_regions_npz: Path | None = None,
    checkpoints_dir: Path | None = None,
) -> list[CheckItem]:
    """Run ordered prerequisite checks for mapping, Stage 1 global nav, and Stage 2 local inspection."""
    paths = cfg["paths"]
    items: list[CheckItem] = []

    # 1. Raw Gaussian & axis-corrected point cloud
    gaussian_path = resolve_project_path(paths["gaussian"])
    items.append(
        CheckItem(
            "1. 场景与配准",
            "原始 3D Gaussian (.ply)",
            "OK" if gaussian_path.is_file() else "FAIL",
            str(gaussian_path) if gaussian_path.is_file() else f"缺失: {gaussian_path}",
            "请将原始 3D Gaussian PLY 放入 substation_vln/data/raw/<site>/gaussian/",
        )
    )

    ply_path = axis_corrected_pointcloud or DEFAULT_AXIS_CORRECTED_POINTCLOUD
    items.append(
        CheckItem(
            "1. 场景与配准",
            "坐标轴校正点云",
            "OK" if ply_path.is_file() else "WARN",
            str(ply_path) if ply_path.is_file() else f"缺失（若已生成地图和几何缓存可继续）: {ply_path}",
            "python substation_vln/mapping/tools/convert_las_to_real_ply.py --axis-correct",
        )
    )

    reg_path = resolve_project_path(paths["registration_json"])
    reg_ok, reg_msg = _check_registration_matrix(reg_path)
    items.append(
        CheckItem(
            "1. 场景与配准",
            "3DGS 与点云配准矩阵",
            "OK" if reg_ok else "FAIL",
            reg_msg,
            "python substation_vln/mapping/tools/register_gaussian_to_pointcloud.py",
        )
    )

    # 2. 2D Orthophoto, merged annotations, and offline planning map
    ortho_path = orthophoto_image or (ORTHOPHOTO_ERFEISHAN_DIR / "axis_corrected_pointcloud_ortho_8k.png")
    items.append(
        CheckItem(
            "2. 二维标注与建图",
            "8K 俯视正射图",
            "OK" if ortho_path.is_file() else "WARN",
            str(ortho_path) if ortho_path.is_file() else f"缺失: {ortho_path}",
            "python substation_vln/mapping/tools/render_pointcloud_ortho_image.py",
        )
    )

    ann_merged = merged_annotations or (ANNOTATIONS_ERFEISHAN_DIR / "annotations_merged.json")
    items.append(
        CheckItem(
            "2. 二维标注与建图",
            "合并二维标注",
            "OK" if ann_merged.is_file() else "WARN",
            str(ann_merged) if ann_merged.is_file() else f"缺失: {ann_merged}",
            "python substation_vln/mapping/tools/annotate.py && python substation_vln/mapping/tools/merge_annotation_files.py",
        )
    )

    plan_npz = resolve_project_path(paths["planning_map"])
    plan_meta = resolve_project_path(paths["planning_metadata"])
    map_ok = plan_npz.is_file() and plan_meta.is_file()
    items.append(
        CheckItem(
            "2. 二维标注与建图",
            "离线规划代价地图",
            "OK" if map_ok else "FAIL",
            f"{plan_npz.name} + {plan_meta.name}" if map_ok else f"缺失: {plan_npz} 或 {plan_meta}",
            "python substation_vln/mapping/tools/build_planning_map.py",
        )
    )

    # 3. Stage 1 inspection goal regions & equipment 3D geometry
    eq_geom_path = resolve_project_path(paths["equipment_geometry"])
    goal_npz = goal_regions_npz or (
        PLANNING_OUTPUTS_ERFEISHAN_DIR / "inspection_goal_regions" / "inspection_goal_regions.npz"
    )
    eq_entry = None
    if eq_geom_path.is_file():
        eq_list = read_json(eq_geom_path)
        geom_detail = f"已就绪（共 {len(eq_list)} 台设备）"
        geom_status = "OK"
        if equipment:
            eq_entry = next((e for e in eq_list if e["equipment_name"] == equipment), None)
            if eq_entry is None:
                geom_status = "FAIL"
                geom_detail = f"未在 equipment_geometry.json 中找到设备 {equipment!r}"
            else:
                geom_detail = f"已找到设备 {equipment} ({eq_entry.get('equipment_type')})"
    else:
        geom_status = "FAIL"
        geom_detail = f"缺失: {eq_geom_path}"
    items.append(
        CheckItem(
            "3. 设备几何与目标区",
            "设备三维几何 (equipment_geometry.json)",
            geom_status,
            geom_detail,
            "python substation_vln/global_navigation/tools/build_inspection_goal_regions.py",
        )
    )
    items.append(
        CheckItem(
            "3. 设备几何与目标区",
            "第一阶段目标位姿区域 (.npz)",
            "OK" if goal_npz.is_file() else "WARN",
            str(goal_npz) if goal_npz.is_file() else f"缺失（仅影响第一阶段全局规划）: {goal_npz}",
            "python substation_vln/global_navigation/tools/build_inspection_goal_regions.py",
        )
    )

    # 4. 3DGS equipment & part annotation priors (Stage 2)
    ann_dir = resolve_project_path(paths["annotations_dir"])
    prior_loader = PriorLoader(ann_dir)
    if equipment:
        dataset = prior_loader.load_dataset(equipment)
        if dataset is None or not dataset.views:
            status = "WARN" if ablation_mode == "online_only" else "FAIL"
            items.append(
                CheckItem(
                    "4. 3DGS 部位先验标注",
                    f"设备 {equipment} 部位标注",
                    status,
                    f"尚未标注 ({prior_loader.dataset_path(equipment)})",
                    f"python substation_vln/mapping/tools/annotate_equipment_parts.py --equipment {equipment}",
                )
            )
        else:
            eq_box_cnt = sum(len(v.equipment_boxes) for v in dataset.views)
            part_names = sorted({p.name_zh for v in dataset.views for p in v.parts})
            if part:
                bundle = prior_loader.retrieve(
                    equipment,
                    str(eq_entry["equipment_type"]) if eq_entry else dataset.equipment_type,
                    part,
                    ablation_mode=ablation_mode,
                )
                has_part = len(bundle.reference_images) > 0 or bundle.expected_xyz is not None
                if ablation_mode == "online_only":
                    items.append(
                        CheckItem(
                            "4. 3DGS 部位先验标注",
                            f"{equipment} / {part}",
                            "OK",
                            f"online_only 模式不强制要求先验标注（已有视角={len(dataset.views)}）",
                        )
                    )
                elif has_part:
                    xyz_info = f"3D={tuple(round(v, 2) for v in bundle.expected_xyz)}" if bundle.expected_xyz else "无3D坐标"
                    items.append(
                        CheckItem(
                            "4. 3DGS 部位先验标注",
                            f"{equipment} / {part}",
                            "OK",
                            f"已标注（匹配视角={len(bundle.prior_snapshots)}，整机框={eq_box_cnt}，{xyz_info}）",
                        )
                    )
                else:
                    items.append(
                        CheckItem(
                            "4. 3DGS 部位先验标注",
                            f"{equipment} / {part}",
                            "FAIL",
                            f"设备已有 {len(dataset.views)} 个视角（已标部位={part_names}），但未找到目标部位 {part!r}",
                            f"python substation_vln/mapping/tools/annotate_equipment_parts.py --equipment {equipment}",
                        )
                    )
            else:
                items.append(
                    CheckItem(
                        "4. 3DGS 部位先验标注",
                        f"设备 {equipment} 部位标注",
                        "OK",
                        f"已标注 {len(dataset.views)} 个视角，整机框={eq_box_cnt}，部位={part_names}",
                    )
                )
    else:
        existing_jsons = sorted(ann_dir.glob("*.json")) if ann_dir.is_dir() else []
        items.append(
            CheckItem(
                "4. 3DGS 部位先验标注",
                "站点设备部位标注库",
                "OK" if existing_jsons else "WARN",
                f"已有 {len(existing_jsons)} 台设备标注: {[p.stem for p in existing_jsons]}"
                if existing_jsons
                else f"目录尚无设备部位标注 ({ann_dir})",
                "python substation_vln/mapping/tools/annotate_equipment_parts.py --equipment <设备名>",
            )
        )

    # 5. Models, upstream repos, and optional live Qwen check
    mem_src = resolve_project_path(cfg["source_dir"]) / "src" / "hierarchy_clustering.py"
    items.append(
        CheckItem(
            "5. 模型与推理服务",
            "3D-Mem 源码",
            "OK" if mem_src.is_file() else "FAIL",
            str(mem_src.parents[1]) if mem_src.is_file() else f"缺失: {mem_src}",
            "git clone https://github.com/UMass-Embodied-AGI/3D-Mem.git external/3D-Mem",
        )
    )

    sam_cfg = cfg["sam31"]
    sam_src = resolve_project_path(sam_cfg["source_dir"]) / "sam3" / "model_builder.py"
    sam_ckpt = resolve_project_path(sam_cfg["checkpoint"])
    sam_ok = sam_src.is_file() and sam_ckpt.is_file()
    items.append(
        CheckItem(
            "5. 模型与推理服务",
            "SAM 3.1 源码与权重",
            "OK" if sam_ok else "FAIL",
            f"已就绪 ({sam_ckpt.name})" if sam_ok else f"缺失源码或权重: {sam_src}, {sam_ckpt}",
            "按 substation_vln/local_navigation/README.md 准备 external/sam3 与 sam3.1_multiplex.pt",
        )
    )

    qwen_dir = (checkpoints_dir or CHECKPOINTS_DIR) / QWEN_MODEL
    qwen_ok = (qwen_dir / "config.json").is_file() and (qwen_dir / "model.safetensors").is_file()
    items.append(
        CheckItem(
            "5. 模型与推理服务",
            "Qwen3.5-9B 本地权重",
            "OK" if qwen_ok else "FAIL",
            str(qwen_dir) if qwen_ok else f"缺失: {qwen_dir}",
            "按 substation_vln/common/models/README.md 下载 Qwen3.5-9B 权重",
        )
    )

    if check_qwen_live:
        port = int(qwen_port or cfg.get("qwen", {}).get("port", PORT))
        live_ok, live_msg = _check_qwen_server(port)
        items.append(
            CheckItem(
                "5. 模型与推理服务",
                "Qwen3.5-9B 在线服务",
                "OK" if live_ok else "FAIL",
                live_msg,
                f"conda activate qwen && python -m substation_vln.common.models.qwen --gpu 1 --port {port}",
            )
        )

    return items


def format_report(items: list[CheckItem]) -> tuple[str, bool]:
    lines = ["=== 变电站巡检前置工作检查结果 ==="]
    current_stage = ""
    fail_items: list[CheckItem] = []
    warn_items: list[CheckItem] = []
    for item in items:
        if item.stage != current_stage:
            current_stage = item.stage
            lines.append(f"\n[{current_stage}]")
        lines.append(f"  [{item.status:<4}] {item.name}: {item.detail}")
        if item.status == "FAIL":
            fail_items.append(item)
        elif item.status == "WARN":
            warn_items.append(item)

    lines.append("\n--- 汇总 ---")
    if not fail_items:
        lines.append(f"前置必选项全部通过（告警 {len(warn_items)} 项），可以直接启动巡视程序。")
        if warn_items:
            lines.append("可选补充项：")
            for w in warn_items:
                if w.fix_command:
                    lines.append(f"  - {w.name}: {w.fix_command}")
        return "\n".join(lines), True

    lines.append(f"存在 {len(fail_items)} 项必选前置工作未完成，请按顺序补齐后再运行巡视：")
    for f in fail_items:
        lines.append(f"  - {f.name}: {f.fix_command or f.detail}")
    return "\n".join(lines), False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--equipment", default=None, help="检查指定设备是否完成几何与3DGS部位标注，如 1#zhubian")
    parser.add_argument("--part", default=None, help="检查指定目标部位是否已标注，如 油位计")
    parser.add_argument(
        "--ablation",
        choices=("online_only", "annotation_only", "full_prior"),
        default="full_prior",
        help="巡视消融模式（online_only 不强制要求部位标注）",
    )
    parser.add_argument(
        "--check-qwen",
        action="store_true",
        help="同时探测本地 Qwen3.5-9B vLLM 推理服务是否已启动",
    )
    parser.add_argument("--qwen-port", type=int, default=None)
    args = parser.parse_args()

    cfg = load_tool_config(args.config)
    items = run_prerequisite_checks(
        cfg,
        equipment=args.equipment,
        part=args.part,
        ablation_mode=args.ablation,
        check_qwen_live=args.check_qwen,
        qwen_port=args.qwen_port,
    )
    report, passed = format_report(items)
    print(report)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
