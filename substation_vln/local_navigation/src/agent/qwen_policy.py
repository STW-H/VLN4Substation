"""Multi-image Qwen3.5-9B exploration policy and final capture verification."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Callable, Sequence

from PIL import Image

from substation_vln.common.models import MAX_IMAGES, PORT
from substation_vln.common.models.vlm_client import chat as default_vlm_chat
from substation_vln.local_navigation.src.priors.schemas import AnnotationPriorBundle
from substation_vln.local_navigation.src.types import (
    Detection3D,
    FrontierStatus,
    LocalFrontier,
    LocalPose,
    LocalSnapshot,
    PolicyDecision,
    SnapshotStatus,
    ZoomConfig,
    parse_zoom_value,
)

VLMChatFn = Callable[..., str]

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


def _resize_for_prompt(src: Path, dst_dir: Path, max_width: int) -> Path:
    if not src.is_file() or max_width <= 0:
        return src
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        if rgb.width <= max_width:
            return src
        new_h = max(1, int(round(rgb.height * (max_width / rgb.width))))
        resample = getattr(Image, "Resampling", Image).LANCZOS
        resized = rgb.resize((int(max_width), new_h), resample)
        dst_dir.mkdir(parents=True, exist_ok=True)
        out = dst_dir / f"vlm_{src.stem}_{max_width}.jpg"
        resized.save(out, format="JPEG", quality=88)
        return out


def _parse_strict_bool(value: object, *, field_name: str, default: bool | None = None) -> bool:
    """Require a true JSON boolean so strings like 'false' can never evaluate to True."""
    if value is None and default is not None:
        return default
    if isinstance(value, bool):
        return value
    raise ValueError(f"Field {field_name!r} must be a JSON boolean (true/false), got {value!r}")


def _extract_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = _JSON_BLOCK_RE.search(cleaned)
    if not match:
        raise ValueError(f"No JSON object found in model output: {text[:200]}")
    return json.loads(match.group(0))


class QwenLocalPolicy:
    """High-level coarse exploration and final capture verification using Qwen3.5-9B."""

    SYSTEM_PROMPT = (
        "你是变电站巡检机器狗的局部视觉语言导航决策模块。"
        "你只负责找到目标设备上的指定巡视部位并引导拍摄，不判断设备故障。"
        "你必须严格输出单个合法 JSON 对象，不要输出任何额外解释或 Markdown 以外的多余文字。"
    )

    def __init__(
        self,
        *,
        port: int = PORT,
        max_images: int = MAX_IMAGES,
        prompt_image_max_width: int = 640,
        max_tokens: int = 512,
        timeout_s: float = 120.0,
        retry_on_parse_error: int = 1,
        vlm_fn: VLMChatFn | None = None,
    ) -> None:
        self.port = int(port)
        self.max_images = max(2, int(max_images))
        self.prompt_image_max_width = int(prompt_image_max_width)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.retry_on_parse_error = max(0, int(retry_on_parse_error))
        self._vlm_fn = vlm_fn or default_vlm_chat
        self.call_count = 0

    def _call_vlm(self, prompt: str, images: Sequence[Path]) -> str:
        self.call_count += 1
        return self._vlm_fn(
            prompt,
            list(images),
            system=self.SYSTEM_PROMPT,
            port=self.port,
            max_tokens=self.max_tokens,
            timeout=self.timeout_s,
            max_images=self.max_images,
        )

    def _heuristic_fallback(
        self,
        pose: LocalPose,
        detections: Sequence[Detection3D],
        snapshots: Sequence[LocalSnapshot],
        frontiers: Sequence[LocalFrontier],
        reason_prefix: str,
    ) -> PolicyDecision:
        target_dets = [i for i, d in enumerate(detections) if d.is_target_part]
        if target_dets:
            return PolicyDecision(
                action_type="enter_fine_align",
                part_visible=True,
                matched_detection_index=target_dets[0],
                reason=f"{reason_prefix}; target detection present -> enter_fine_align",
                used_fallback=True,
            )
        priors = [s for s in snapshots if s.status == SnapshotStatus.PRIOR_UNVERIFIED]
        if priors:
            return PolicyDecision(
                action_type="goto_snapshot",
                part_visible=False,
                target_id=priors[0].snapshot_id,
                reason=f"{reason_prefix}; try top unverified prior snapshot {priors[0].snapshot_id}",
                used_fallback=True,
            )
        unexplored = [f for f in frontiers if f.status == FrontierStatus.UNEXPLORED]
        if unexplored:
            nearest = min(
                unexplored,
                key=lambda f: math.hypot(f.pose.x - pose.x, f.pose.y - pose.y),
            )
            return PolicyDecision(
                action_type="explore_frontier",
                part_visible=False,
                target_id=nearest.frontier_id,
                reason=f"{reason_prefix}; explore nearest unexplored frontier {nearest.frontier_id}",
                used_fallback=True,
            )
        return PolicyDecision(
            action_type="give_up",
            part_visible=False,
            reason=f"{reason_prefix}; no remaining prior snapshots or unexplored frontiers",
            used_fallback=True,
        )

    def decide_coarse_action(
        self,
        *,
        step_index: int,
        pose: LocalPose,
        current_image_path: Path,
        radar_image_path: Path | None,
        prior_bundle: AnnotationPriorBundle,
        detections: Sequence[Detection3D],
        candidate_snapshots: Sequence[LocalSnapshot],
        frontiers: Sequence[LocalFrontier],
        zoom_config: ZoomConfig,
        scratch_dir: Path,
        context_scan_snapshots: Sequence[LocalSnapshot] = (),
    ) -> PolicyDecision:
        """Send multi-image context (independent snapshots + refs + radar + current view) to Qwen3.5-9B."""
        images: list[Path] = []
        image_legend: list[str] = []

        def add_img(path: Path, desc: str) -> None:
            if len(images) >= self.max_images or not path.is_file():
                return
            prepared = _resize_for_prompt(path, scratch_dir, self.prompt_image_max_width)
            images.append(prepared)
            image_legend.append(f"图{len(images)}：{desc}")

        # 1. Current first-person view (always first)
        add_img(current_image_path, f"当前实时画面（yaw={pose.camera_yaw_deg:.0f}°, tilt={pose.tilt_deg:.0f}°, zoom={pose.zoom:.2f}x）")
        # 2. Local 2D radar map
        if radar_image_path is not None:
            add_img(radar_image_path, "设备周边2D俯视方位图（红点=当前机器狗，绿点=未探索扇区F，蓝/青方块=记忆快照S）")
        # 3. User-annotated reference preview images (up to 2)
        for idx, ref_img in enumerate(prior_bundle.existing_reference_images(max_items=2)):
            add_img(ref_img, f"人工标注参考图#{idx + 1}（青框=整机外观，绿框=目标部位位置）")
        # 3b. Initial vertical scan context frames (read-only context, not goto_snapshot targets)
        for scan_snap in context_scan_snapshots:
            if len(images) < self.max_images and Path(scan_snap.image_path).is_file():
                add_img(
                    Path(scan_snap.image_path),
                    f"入场扫视图（仅作环境参考，tilt={scan_snap.pose.tilt_deg:.0f}°, zoom={scan_snap.pose.zoom:.2f}x）",
                )
        # 4. Independent 3D-Mem candidate snapshots (actionable goto_snapshot targets)
        valid_snapshot_ids: set[str] = set()
        snap_lines: list[str] = []
        for idx, snap in enumerate(candidate_snapshots):
            if snap.status == SnapshotStatus.BLOCKED_OR_INVALID:
                continue
            valid_snapshot_ids.add(snap.snapshot_id)
            if len(images) < self.max_images and Path(snap.image_path).is_file():
                add_img(
                    Path(snap.image_path),
                    f"记忆快照 S{idx} (id={snap.snapshot_id}, 来源={snap.source}, 方位={snap.azimuth_deg:.0f}°, zoom={snap.pose.zoom:.2f}x)",
                )
            snap_lines.append(
                f"  - id={snap.snapshot_id} (S{idx}): status={snap.status.value}, az={snap.azimuth_deg:.0f}°, "
                f"dist={snap.distance_m:.1f}m, tilt={snap.pose.tilt_deg:.0f}°, zoom={snap.pose.zoom:.2f}x, labels={snap.visible_labels}"
            )

        valid_frontier_ids = {f.frontier_id for f in frontiers if f.status == FrontierStatus.UNEXPLORED}
        frontier_lines = [
            f"  - id={f.frontier_id}: status={f.status.value}, az={f.azimuth_deg:.0f}°, ring={f.ring}, dist={f.distance_m:.1f}m"
            for f in frontiers
        ]
        det_lines = [
            f"  - [{i}] label={d.label}, target={d.is_target_part}, score={d.score:.2f}, box={list(d.xyxy)}, xyz={d.xyz}"
            for i, d in enumerate(detections)
        ]

        prompt = "\n".join(
            [
                f"=== 第 {step_index} 步 · 局部粗探索决策 ===",
                prior_bundle.format_text_card(),
                "",
                "图片顺序说明：",
                *image_legend,
                "",
                f"当前位姿：x={pose.x:.2f}, y={pose.y:.2f}, body_yaw={pose.yaw_deg:.1f}°, "
                f"pan={pose.pan_deg:.1f}°, tilt={pose.tilt_deg:.1f}°, zoom={pose.zoom:.2f}x（连续变焦范围：{zoom_config.min_zoom:.1f}x-{zoom_config.max_zoom:.1f}x）",
                "当前帧 SAM 3.1 检测结果：",
                *(det_lines or ["  - 无检测"]),
                "可选记忆快照（goto_snapshot）：",
                *(snap_lines or ["  - 无"]),
                "环设备扇区前沿（explore_frontier，仅可选择 status=unexplored）：",
                *(frontier_lines or ["  - 无"]),
                "",
                "决策要求：",
                "1. 若当前实时画面中已明确看到目标巡视部位，请设 part_visible=true 且 action_type=\"enter_fine_align\"（若对应上面某条检测请填 matched_detection_index）。",
                "2. 若画面中隐约看到目标所在区域但太小，可选 set_zoom 放大查看或 scan_gimbal 调整云台。",
                "3. 若当前面看不到目标，优先根据标注参考图、方位图和记忆快照选择 goto_snapshot（优先验证未验证先验快照）或 explore_frontier 绕到目标所在方位；选择 explore_frontier 时请同时给出目标部位大致高度档位 elevation（low=底部/低处约5°，mid=中部约32°，high=顶部/高处约58°）。",
                "4. 若所有合理方向均已探索仍无目标，可选 give_up。",
                "",
                "请严格输出如下 JSON（不要附加其他文字）：",
                '{"part_visible": false, "matched_detection_index": null, '
                '"action_type": "goto_snapshot|explore_frontier|scan_gimbal|set_zoom|enter_fine_align|give_up", '
                '"target_id": "快照id或扇区id或null", '
                '"elevation": "low|mid|high|null", '
                '"gimbal_delta_deg": {"pan": 0.0, "tilt": 0.0}, '
                '"zoom": 1.0, '
                '"reason": "一句简短理由"}',
            ]
        )

        last_err = ""
        for attempt in range(self.retry_on_parse_error + 1):
            try:
                raw = self._call_vlm(prompt, images)
                data = _extract_json_object(raw)
                action_type = str(data.get("action_type", "")).strip()
                if action_type not in (
                    "goto_snapshot",
                    "explore_frontier",
                    "scan_gimbal",
                    "set_zoom",
                    "enter_fine_align",
                    "give_up",
                ):
                    raise ValueError(f"Invalid action_type: {action_type!r}")
                target_id = data.get("target_id")
                target_id = str(target_id).strip() if target_id is not None else None
                if target_id in ("", "null", "None"):
                    target_id = None

                if action_type == "goto_snapshot" and target_id not in valid_snapshot_ids:
                    raise ValueError(f"Snapshot {target_id!r} not in valid ids {sorted(valid_snapshot_ids)}")
                if action_type == "explore_frontier" and target_id not in valid_frontier_ids:
                    raise ValueError(f"Frontier {target_id!r} not in unexplored ids {sorted(valid_frontier_ids)}")

                raw_zoom = data.get("zoom", data.get("zoom_level"))
                zoom_val: float | None = None
                if raw_zoom is not None and str(raw_zoom).strip().lower() not in ("", "null", "none"):
                    zoom_val = zoom_config.clamp_zoom(parse_zoom_value(raw_zoom))
                if action_type == "set_zoom" and zoom_val is None:
                    raise ValueError("set_zoom requires a numeric zoom value")

                raw_elev = data.get("elevation")
                elevation: str | None = None
                if raw_elev is not None:
                    elev_str = str(raw_elev).strip().lower()
                    if elev_str in ("low", "mid", "high"):
                        elevation = elev_str

                gdelta = data.get("gimbal_delta_deg") or {}
                pan_d = float(gdelta.get("pan", 0.0))
                tilt_d = float(gdelta.get("tilt", 0.0))
                m_idx = data.get("matched_detection_index")
                matched_idx = int(m_idx) if isinstance(m_idx, int) and 0 <= m_idx < len(detections) else None

                part_visible = _parse_strict_bool(
                    data.get("part_visible"),
                    field_name="part_visible",
                    default=(action_type == "enter_fine_align"),
                )
                return PolicyDecision(
                    action_type=action_type,
                    part_visible=part_visible,
                    matched_detection_index=matched_idx,
                    target_id=target_id,
                    pan_delta_deg=pan_d,
                    tilt_delta_deg=tilt_d,
                    zoom=zoom_val,
                    elevation=elevation,
                    reason=str(data.get("reason", "")).strip(),
                    raw_response=raw,
                    used_fallback=False,
                )
            except Exception as exc:
                last_err = f"attempt {attempt + 1}: {exc}"

        return self._heuristic_fallback(
            pose, detections, candidate_snapshots, frontiers, f"VLM parse fallback ({last_err})"
        )

    def verify_final_capture(
        self,
        current_image_path: Path,
        prior_bundle: AnnotationPriorBundle,
        scratch_dir: Path,
    ) -> tuple[bool, str]:
        """Final VLM check confirming the captured image clearly shows the requested part."""
        images: list[Path] = []
        if current_image_path.is_file():
            images.append(_resize_for_prompt(current_image_path, scratch_dir, self.prompt_image_max_width))
        for ref_img in prior_bundle.existing_reference_images(max_items=2):
            if len(images) < self.max_images:
                images.append(_resize_for_prompt(ref_img, scratch_dir, self.prompt_image_max_width))
        prompt = "\n".join(
            [
                "请对本次局部巡检拍摄结果做最终审核（只判断是否拍到目标部位、清晰且未严重遮挡/截断，不做故障诊断）。",
                prior_bundle.format_text_card(),
                "图1为当前待验收的巡检照片，后续图片（如有）为人工标注参考图。",
                '请严格输出 JSON：{"approved": true, "reason": "简短说明"}',
            ]
        )
        try:
            raw = self._call_vlm(prompt, images)
            data = _extract_json_object(raw)
            if "approved" not in data:
                return False, "终审输出缺少 approved 布尔字段"
            approved = _parse_strict_bool(data["approved"], field_name="approved")
            return approved, str(data.get("reason", "")).strip()
        except Exception as exc:
            return False, f"终审解析失败: {exc}"
