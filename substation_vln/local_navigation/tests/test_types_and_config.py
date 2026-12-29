import unittest

from substation_vln.common.config.loader import load_tool_config, load_yaml_config
from substation_vln.common.config.paths import CONFIGS_DIR
from substation_vln.local_navigation.src.types import (
    GimbalLimits,
    LocalInspectionTask,
    LocalPose,
    ZoomConfig,
    parse_zoom_value,
    wrap_deg_180,
)

DEFAULT_LOCAL_CONFIG = CONFIGS_DIR / "local_navigation.yaml"


def _assert_no_unresolved_refs(testcase: unittest.TestCase, obj: object) -> None:
    if isinstance(obj, str):
        testcase.assertFalse(obj.startswith("@"), f"Unresolved config reference: {obj}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_no_unresolved_refs(testcase, v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_unresolved_refs(testcase, v)


class LocalTypesAndConfigTest(unittest.TestCase):
    def test_load_default_local_navigation_yaml(self):
        cfg = load_tool_config(DEFAULT_LOCAL_CONFIG)
        _assert_no_unresolved_refs(self, cfg)
        self.assertEqual(cfg["site"], "220kv_erfeishan")
        self.assertIn("sam31", cfg)
        self.assertIn("source_dir", cfg)
        cam = cfg["camera"]
        zoom = ZoomConfig(
            base_hfov_deg=cam["hfov_deg"],
            min_zoom=cam["min_zoom"],
            max_zoom=cam["max_zoom"],
            default_zoom=cam["default_zoom"],
            step_factor=cam["zoom_step_factor"],
        )
        self.assertAlmostEqual(zoom.min_zoom, 0.5)
        self.assertAlmostEqual(zoom.max_zoom, 5.0)
        self.assertAlmostEqual(zoom.clamp_zoom(0.2), 0.5)
        self.assertAlmostEqual(zoom.clamp_zoom(8.0), 5.0)
        self.assertAlmostEqual(parse_zoom_value("2.5x"), 2.5)
        self.assertAlmostEqual(zoom.hfov_for(1.0), 90.0, places=5)
        self.assertGreater(zoom.hfov_for(0.5), 120.0)
        self.assertLess(zoom.hfov_for(5.0), 25.0)
        self.assertAlmostEqual(zoom.focal_length_px(1280, 1.0), 640.0, places=5)
        self.assertAlmostEqual(zoom.focal_length_px(1280, 5.0), 3200.0, places=5)

    def test_all_centralized_stage_configs_load_and_expand(self):
        stage_sections = [
            (CONFIGS_DIR / "mapping.yaml", "convert_las"),
            (CONFIGS_DIR / "mapping.yaml", "register_gaussian"),
            (CONFIGS_DIR / "mapping.yaml", "render_ortho"),
            (CONFIGS_DIR / "mapping.yaml", "view_pointcloud"),
            (CONFIGS_DIR / "mapping.yaml", "annotate"),
            (CONFIGS_DIR / "mapping.yaml", "merge_annotations"),
            (CONFIGS_DIR / "mapping.yaml", "build_planning_map"),
            (CONFIGS_DIR / "global_navigation.yaml", "build_goal_regions"),
            (CONFIGS_DIR / "global_navigation.yaml", "run_region_goal_astar"),
            (CONFIGS_DIR / "global_navigation.yaml", "run_baseline_astar"),
            (CONFIGS_DIR / "inspection.yaml", "parse_instruction"),
            (CONFIGS_DIR / "inspection.yaml", "run_natural_language_route"),
            (CONFIGS_DIR / "inspection.yaml", "play_planned_route"),
            (CONFIGS_DIR / "inspection.yaml", "view_gaussian"),
            (CONFIGS_DIR / "local_navigation.yaml", None),
        ]
        for path, section in stage_sections:
            cfg = load_tool_config(path, section=section)
            _assert_no_unresolved_refs(self, cfg)
            self.assertEqual(cfg["site"], "220kv_erfeishan")
        for mode in ("normal", "fast", "safe"):
            mode_cfg = load_yaml_config(CONFIGS_DIR / "modes" / f"{mode}.yaml")
            self.assertEqual(mode_cfg["movement_mode"], mode)

    def test_pose_and_gimbal_limits(self):
        limits = GimbalLimits(tilt_min_deg=-15.0, tilt_max_deg=70.0)
        self.assertEqual(limits.clamp_tilt(-40.0), -15.0)
        self.assertEqual(limits.clamp_tilt(85.0), 70.0)
        self.assertAlmostEqual(wrap_deg_180(190.0), -170.0)
        pose = LocalPose(x=1.0, y=2.0, yaw_deg=170.0, pan_deg=30.0, tilt_deg=25.0, zoom=2.75)
        self.assertAlmostEqual(pose.camera_yaw_deg, -160.0)
        self.assertEqual(LocalPose.from_dict(pose.to_dict()), pose)
        legacy = LocalPose.from_dict({"x": 1.0, "y": 2.0, "yaw_deg": 0.0, "zoom_level": "2x"})
        self.assertAlmostEqual(legacy.zoom, 2.0)

    def test_task_validation(self):
        pose = LocalPose(x=0.0, y=0.0, yaw_deg=0.0)
        task = LocalInspectionTask("1#zhubian", "bianyaqi", "油位计", pose)
        self.assertEqual(task.ablation_mode, "full_prior")
        with self.assertRaises(ValueError):
            LocalInspectionTask("1#zhubian", "bianyaqi", "油位计", pose, ablation_mode="bad")
        with self.assertRaises(ValueError):
            ZoomConfig(min_zoom=2.0, max_zoom=1.0)


if __name__ == "__main__":
    unittest.main()
