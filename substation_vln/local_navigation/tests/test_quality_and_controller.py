import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from substation_vln.local_navigation.src.agent.controller import LocalInspectionController
from substation_vln.local_navigation.src.agent.qwen_policy import QwenLocalPolicy
from substation_vln.local_navigation.src.env.local_env import (
    HardSafetyMap,
    LocalInspectionEnv,
)
from substation_vln.local_navigation.src.memory.local_memory import (
    Local3DMem,
    build_dual_ring_sector_frontiers,
)
from substation_vln.local_navigation.src.perception.quality import (
    ZoomVisualServo,
    evaluate_online_quality,
)
from substation_vln.local_navigation.src.priors.schemas import (
    AnnotationPriorBundle,
    QualityProfile,
)
from substation_vln.local_navigation.src.types import (
    Detection3D,
    GimbalLimits,
    LocalInspectionTask,
    LocalPose,
    LocalSnapshot,
    SnapshotStatus,
    ZoomConfig,
)
from substation_vln.mapping.src.map_builder.grid import GridSpec


class _MockRenderer:
    def render_rgbd_pose(self, pose: LocalPose, camera_height_m: float):
        return np.full((720, 1280, 3), 100, dtype=np.uint8), np.full((720, 1280), 4.0, dtype=np.float32)

    def close(self) -> None:
        pass


class _ScriptedDetector:
    """Returns target detection only when robot is on west side (x < 9.0), scaled continuously by zoom."""

    def detect_frame(self, rgb, depth_m, pose: LocalPose, prior_bundle, *, include_context_parts: bool):
        if pose.x >= 9.0:
            return []
        half_side = int(round(35 * pose.zoom))
        cx = 640 - int(pose.pan_deg * 8)
        cy = 360
        x1, y1 = max(0, cx - half_side), max(0, cy - half_side)
        x2, y2 = min(1280, cx + half_side), min(720, cy + half_side)
        return [
            Detection3D(
                label=prior_bundle.part_id,
                is_target_part=True,
                score=0.92,
                xyxy=(x1, y1, x2, y2),
                mask_area_px=(x2 - x1) * (y2 - y1),
                xyz=(9.1, 10.0, 3.0),
                depth_source="rgbd",
            )
        ]


class QualityServoAndControllerTest(unittest.TestCase):
    def test_quality_and_zoom_visual_servo_priority(self):
        qp = QualityProfile(area_ratio_min=0.02, area_ratio_opt=0.08, area_ratio_max=0.30, edge_margin_px=24)
        zoom_cfg = ZoomConfig(min_zoom=0.5, max_zoom=5.0)
        limits = GimbalLimits()
        servo = ZoomVisualServo()
        pose = LocalPose(x=6.0, y=10.0, yaw_deg=0.0, pan_deg=0.0, tilt_deg=25.0, zoom=1.0)

        # 1. Off-center target -> gimbal centers first
        det_right = Detection3D("p", True, 0.9, (900, 320, 960, 380), 3600, None, "rgbd")
        q_right = evaluate_online_quality(det_right, (720, 1280), qp)
        cmd1 = servo.plan(q_right, qp, pose, (720, 1280), zoom_cfg, limits, ["move_forward", "move_backward"])
        self.assertEqual(cmd1.kind, "gimbal")
        self.assertLess(cmd1.pan_delta_deg, 0.0)

        # 2. Centered but small target at 1.0x -> proportional zoom in (> 1.0x)
        det_small = Detection3D("p", True, 0.9, (615, 335, 665, 385), 2500, None, "rgbd")
        q_small = evaluate_online_quality(det_small, (720, 1280), qp)
        cmd2 = servo.plan(q_small, qp, pose, (720, 1280), zoom_cfg, limits, ["move_forward", "move_backward"])
        self.assertEqual(cmd2.kind, "zoom")
        self.assertGreater(cmd2.zoom, 1.0)
        self.assertLessEqual(cmd2.zoom, 5.0)

        # 3. Centered, touching edge at 1.0x -> zooms out into 0.5x-1.0x wide-angle range!
        det_clip = Detection3D("p", True, 0.9, (5, 100, 1200, 620), 600000, None, "rgbd")
        q_clip = evaluate_online_quality(det_clip, (720, 1280), qp)
        self.assertIn("left", q_clip.touches_edges)
        cmd3 = servo.plan(q_clip, qp, pose, (720, 1280), zoom_cfg, limits, ["move_forward", "move_backward"])
        self.assertEqual(cmd3.kind, "zoom")
        self.assertLess(cmd3.zoom, 1.0)
        self.assertGreaterEqual(cmd3.zoom, 0.5)

    def test_controller_blocked_prior_recovery_and_zoom_capture(self):
        grid = GridSpec(0.0, 20.0, 0.0, 20.0, 0.1, 200, 200)
        boundary = np.ones((200, 200), dtype=np.uint8)
        obstacle = np.zeros((200, 200), dtype=np.uint8)
        equipment = np.zeros((200, 200), dtype=np.uint8)
        equipment[90:110, 90:110] = 1
        smap = HardSafetyMap(
            grid, boundary, obstacle, equipment, {"length_m": 0.8, "width_m": 0.4, "safety_margin_m": 0.05, "heading_bins": 16}
        )
        frontiers = build_dual_ring_sector_frontiers(
            smap, (10.0, 10.0), (9.0, 9.0, 0.5), (11.0, 11.0, 5.0), preferred_ring="mid"
        )
        start_pose = LocalPose(x=14.0, y=10.0, yaw_deg=180.0, pan_deg=0.0, tilt_deg=25.0, zoom=1.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            prior_img = tmp_dir / "prior.png"
            Image.fromarray(np.full((64, 64, 3), 80, dtype=np.uint8)).save(prior_img)
            # Bad prior on east side (will see nothing and be invalidated!)
            bad_prior = LocalSnapshot(
                "hist_bad",
                str(prior_img),
                LocalPose(x=13.5, y=10.0, yaw_deg=180.0, pan_deg=0.0, tilt_deg=25.0, zoom=1.0),
                0.0,
                3.5,
                SnapshotStatus.PRIOR_UNVERIFIED,
                "historical",
                quality_score=0.95,
            )
            prior_bundle = AnnotationPriorBundle(
                equipment_name="1#zhubian",
                equipment_type="bianyaqi",
                part_id="油位计",
                part_name_zh="油位计",
                sam31_prompts=("oil level gauge",),
                description="位于西侧",
                expected_xyz=(9.1, 10.0, 3.0),
                height_fraction_range=(0.4, 0.7),
                preferred_ring="mid",
                preferred_zoom=2.0,
                quality_profile=QualityProfile(area_ratio_min=0.02, area_ratio_opt=0.06, area_ratio_max=0.30, edge_margin_px=20),
                reference_images=(prior_img,),
                prior_snapshots=(bad_prior,),
                ablation_mode="full_prior",
            )

            # Scripted VLM responses:
            # 1) Try bad prior hist_bad -> 2) not visible there, explore west frontier F4 -> 3) visible at F4 -> enter_fine_align -> 4) approve final capture
            responses = iter(
                [
                    json.dumps({"part_visible": False, "action_type": "goto_snapshot", "target_id": "hist_bad", "reason": "check prior"}),
                    json.dumps({"part_visible": False, "action_type": "explore_frontier", "target_id": "F4", "reason": "prior blocked, go west"}),
                    json.dumps({"part_visible": True, "matched_detection_index": 0, "action_type": "enter_fine_align", "reason": "part visible"}),
                    json.dumps({"approved": True, "reason": "clear centered gauge"}),
                ]
            )

            def mock_vlm(prompt, images, **kwargs):
                self.assertLessEqual(len(images), 12)
                return next(responses)

            env = LocalInspectionEnv(smap, _MockRenderer(), (10.0, 10.0), 1.5, start_pose)
            mem = Local3DMem((10.0, 10.0), frontiers)
            mem.add_prior_snapshots(prior_bundle.prior_snapshots)
            policy = QwenLocalPolicy(max_images=12, vlm_fn=mock_vlm)
            servo = ZoomVisualServo()

            ctrl = LocalInspectionController(
                env=env,
                detector=_ScriptedDetector(),
                memory=mem,
                policy=policy,
                servo=servo,
                prior_bundle=prior_bundle,
                equipment_bbox_xy=(9.0, 9.0, 11.0, 11.0),
                equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
                equipment_bounds_max_xyz=(11.0, 11.0, 5.0),
                equipment_center_xyz=(10.0, 10.0, 2.75),
                output_dir=tmp_dir / "run_out",
                config={
                    "site": "220kv_erfeishan",
                    "controller": {"max_total_steps": 12, "max_fine_steps": 6},
                    "quality": {"pass_threshold": 0.75, "consecutive_pass_frames": 2, "edge_penalty_per_side": 0.35},
                    "servo": {"max_lost_frames": 2},
                    "memory": {"max_prompt_snapshots": 6},
                },
            )
            task = LocalInspectionTask("1#zhubian", "bianyaqi", "油位计", start_pose, ablation_mode="full_prior")
            result = ctrl.run(task)

            self.assertEqual(result.status, "success")
            # Initial 3-tilt vertical scan ran (5, 32, 58 deg) and populated online 3D-Mem
            self.assertIn("scan_low", mem.online_snapshots)
            self.assertIn("scan_mid", mem.online_snapshots)
            self.assertIn("scan_high", mem.online_snapshots)
            # Bad prior snapshot must have been invalidated automatically
            self.assertEqual(mem.get_snapshot("hist_bad").status, SnapshotStatus.BLOCKED_OR_INVALID)
            # Optical zoom should have scaled up continuously above 1.0x to pass quality
            self.assertGreater(result.final_pose.zoom, 1.5)
            self.assertLessEqual(result.final_pose.zoom, 5.0)
            self.assertTrue((tmp_dir / "run_out" / "inspection_result.json").is_file())

    def test_online_only_qwen_elevation_and_early_scan_stop(self):
        grid = GridSpec(0.0, 20.0, 0.0, 20.0, 0.1, 200, 200)
        boundary = np.ones((200, 200), dtype=np.uint8)
        obstacle = np.zeros((200, 200), dtype=np.uint8)
        equipment = np.zeros((200, 200), dtype=np.uint8)
        equipment[90:110, 90:110] = 1
        smap = HardSafetyMap(
            grid, boundary, obstacle, equipment, {"length_m": 0.8, "width_m": 0.4, "safety_margin_m": 0.05, "heading_bins": 16}
        )
        frontiers = build_dual_ring_sector_frontiers(
            smap, (10.0, 10.0), (9.0, 9.0, 0.5), (11.0, 11.0, 5.0), preferred_ring="mid"
        )
        start_pose = LocalPose(x=14.0, y=10.0, yaw_deg=180.0, pan_deg=0.0, tilt_deg=25.0, zoom=1.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # No 3D prior -> frontier tilt must come from Qwen's qualitative elevation ("high" -> 58 deg)
            prior_bundle = AnnotationPriorBundle(
                equipment_name="1#zhubian",
                equipment_type="bianyaqi",
                part_id="油位计",
                part_name_zh="油位计",
                sam31_prompts=("oil level gauge",),
                description="",
                expected_xyz=None,
                height_fraction_range=(0.25, 0.85),
                preferred_ring="mid",
                preferred_zoom=1.0,
                quality_profile=QualityProfile(area_ratio_min=0.02, area_ratio_opt=0.06, area_ratio_max=0.30, edge_margin_px=20),
                ablation_mode="online_only",
            )
            responses = iter(
                [
                    json.dumps({"part_visible": False, "action_type": "explore_frontier", "target_id": "F4", "elevation": "high", "reason": "gauge is at top"}),
                    json.dumps({"part_visible": True, "matched_detection_index": 0, "action_type": "enter_fine_align", "reason": "found at high angle"}),
                    json.dumps({"approved": True, "reason": "ok"}),
                ]
            )
            env = LocalInspectionEnv(smap, _MockRenderer(), (10.0, 10.0), 1.5, start_pose)
            mem = Local3DMem((10.0, 10.0), frontiers)
            policy = QwenLocalPolicy(max_images=12, vlm_fn=lambda p, imgs, **kw: next(responses))
            ctrl = LocalInspectionController(
                env=env,
                detector=_ScriptedDetector(),
                memory=mem,
                policy=policy,
                servo=ZoomVisualServo(),
                prior_bundle=prior_bundle,
                equipment_bbox_xy=(9.0, 9.0, 11.0, 11.0),
                equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
                equipment_bounds_max_xyz=(11.0, 11.0, 5.0),
                equipment_center_xyz=(10.0, 10.0, 2.75),
                output_dir=tmp_dir / "run_online",
                config={
                    "site": "220kv_erfeishan",
                    "initial_scan": {"enabled": True, "elevation_tilts_deg": {"low": 5.0, "mid": 32.0, "high": 58.0}},
                    "controller": {"max_total_steps": 12, "max_fine_steps": 6},
                    "quality": {"pass_threshold": 0.75, "consecutive_pass_frames": 2, "edge_penalty_per_side": 0.35},
                    "servo": {"max_lost_frames": 2},
                    "memory": {"max_prompt_snapshots": 6},
                },
            )
            res = ctrl.run(LocalInspectionTask("1#zhubian", "bianyaqi", "油位计", start_pose, ablation_mode="online_only"))
            self.assertEqual(res.status, "success")
            # Verify the move to F4 used Qwen's "high" elevation (58 deg)
            move_steps = [s for s in res.steps if s.action_taken.startswith("explore_frontier:F4")]
            self.assertEqual(len(move_steps), 1)
            self.assertIn("qwen_elev:high(tilt=58.0)", move_steps[0].action_taken)
            self.assertAlmostEqual(res.final_pose.tilt_deg, 58.0, delta=0.5)

            # Verify early-stop during initial vertical scan when already facing target on west side
            west_start = LocalPose(x=6.0, y=10.0, yaw_deg=0.0, pan_deg=0.0, tilt_deg=25.0, zoom=1.0)
            env2 = LocalInspectionEnv(smap, _MockRenderer(), (10.0, 10.0), 1.5, west_start)
            mem2 = Local3DMem((10.0, 10.0), frontiers)
            resp2 = iter(
                [
                    json.dumps({"part_visible": True, "matched_detection_index": 0, "action_type": "enter_fine_align", "reason": "found on first scan tilt"}),
                    json.dumps({"approved": True, "reason": "ok"}),
                ]
            )
            ctrl2 = LocalInspectionController(
                env=env2,
                detector=_ScriptedDetector(),
                memory=mem2,
                policy=QwenLocalPolicy(max_images=12, vlm_fn=lambda p, imgs, **kw: next(resp2)),
                servo=ZoomVisualServo(),
                prior_bundle=prior_bundle,
                equipment_bbox_xy=(9.0, 9.0, 11.0, 11.0),
                equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
                equipment_bounds_max_xyz=(11.0, 11.0, 5.0),
                equipment_center_xyz=(10.0, 10.0, 2.75),
                output_dir=tmp_dir / "run_early",
                config={
                    "site": "220kv_erfeishan",
                    "initial_scan": {"enabled": True, "stop_on_target_detected": True},
                    "controller": {"max_total_steps": 10, "max_fine_steps": 6},
                    "quality": {"pass_threshold": 0.75, "consecutive_pass_frames": 2, "edge_penalty_per_side": 0.35},
                    "servo": {"max_lost_frames": 2},
                    "memory": {"max_prompt_snapshots": 6},
                },
            )
            res2 = ctrl2.run(LocalInspectionTask("1#zhubian", "bianyaqi", "油位计", west_start, ablation_mode="online_only"))
            self.assertEqual(res2.status, "success")
            # Stopped immediately after scan_low without scanning mid/high
            self.assertIn("scan_low", mem2.online_snapshots)
            self.assertNotIn("scan_high", mem2.online_snapshots)
            self.assertGreater(res.total_travel_distance_m, 0.0)
            self.assertGreater(len(res.executed_path_xy), 2)

    def test_strict_boolean_parsing_and_stage1_handoff(self):
        from substation_vln.local_navigation.src.handoff import (
            handoff_from_route_payload,
            load_stage1_handoff,
        )

        # String "false" MUST NOT be coerced to True!
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "cap.png"
            Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(img)
            prior = AnnotationPriorBundle(
                equipment_name="1#duanluqi_1",
                equipment_type="duanluqi",
                part_id="压力表",
                part_name_zh="压力表",
                sam31_prompts=("pressure gauge",),
                description="",
                expected_xyz=None,
                height_fraction_range=(0.2, 0.8),
                preferred_ring="near",
                preferred_zoom=1.0,
                quality_profile=QualityProfile(),
                ablation_mode="online_only",
            )
            bad_bool_policy = QwenLocalPolicy(
                vlm_fn=lambda p, imgs, **kw: '{"approved": "false", "reason": "blurry"}'
            )
            approved, reason = bad_bool_policy.verify_final_capture(img, prior, Path(tmp))
            self.assertFalse(approved)
            self.assertIn("解析失败", reason)

        # Stage 1 route JSON handoff parsing
        sample_payload = {
            "instruction_plan": {
                "raw_instruction": "巡视1#duanluqi_1压力表",
                "target_point": "1#duanluqi_1",
                "target_part": "压力表",
            },
            "target": {
                "equipment": {"equipment_name": "1#duanluqi_1", "equipment_type": "duanluqi"},
                "route_segment": {"camera": {"pan_deg": 99.2, "tilt_deg": 44.3}},
            },
            "route": {
                "states": [
                    {"xy": [1.0, 2.0], "yaw_deg": 0.0},
                    {"xy": [519105.1, 3344640.3], "yaw_deg": 247.5},
                ]
            },
        }
        handoff = handoff_from_route_payload(sample_payload)
        self.assertEqual(handoff.equipment_name, "1#duanluqi_1")
        self.assertEqual(handoff.equipment_type, "duanluqi")
        self.assertEqual(handoff.target_part_hint, "压力表")
        self.assertAlmostEqual(handoff.start_pose.x, 519105.1)
        self.assertAlmostEqual(handoff.start_pose.yaw_deg, -112.5)
        self.assertAlmostEqual(handoff.start_pose.pan_deg, 99.2)
        self.assertAlmostEqual(handoff.start_pose.tilt_deg, 44.3)

        # Also verify against the real Stage 1 route file if present in local outputs
        real_route = Path(
            "/home/eai/VLN/substation_vln/outputs/220kv_erfeishan/planning/"
            "natural_language_route/natural_language_route_20260717_222736_safe.json"
        )
        if real_route.is_file():
            real_handoff = load_stage1_handoff(real_route)
            self.assertEqual(real_handoff.equipment_name, "1#duanluqi_1")
            self.assertAlmostEqual(real_handoff.start_pose.tilt_deg, 44.3288, places=2)


if __name__ == "__main__":
    unittest.main()
