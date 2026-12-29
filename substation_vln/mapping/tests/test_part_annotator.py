import tempfile
import unittest
from pathlib import Path

import numpy as np

from substation_vln.common.config.loader import load_tool_config
from substation_vln.local_navigation.src.perception.rgbd_projector import RGBDProjector
from substation_vln.local_navigation.src.priors.loader import PriorLoader
from substation_vln.local_navigation.src.priors.schemas import AnnotatedPartBox
from substation_vln.local_navigation.src.types import LocalPose, ZoomConfig
from substation_vln.mapping.tools.annotate_equipment_parts import (
    DEFAULT_CONFIG,
    _is_save_key,
    clear_current_view_boxes,
    compute_action_buttons,
    draw_annotation_preview,
    hit_test_action_button,
    next_view_id,
    save_annotated_view,
)


class AnnotatorToolTest(unittest.TestCase):
    def test_clear_current_view_boxes_resets_all_boxes_and_draft(self):
        state = {
            "eq_boxes": [(10, 20, 100, 120)],
            "unnamed_part_boxes": [(20, 30, 50, 60)],
            "parts": [
                AnnotatedPartBox(
                    part_id="油位计",
                    name_zh="油位计",
                    sam31_prompt="oil level gauge",
                    xyxy=(30, 40, 60, 70),
                )
            ],
            "history_stack": ["equipment", "unnamed_part", "part"],
            "anchor_pt": (15, 25),
            "is_down": True,
            "draft_box": (15, 25, 50, 60),
        }
        self.assertTrue(clear_current_view_boxes(state))
        self.assertEqual(state["eq_boxes"], [])
        self.assertEqual(state["unnamed_part_boxes"], [])
        self.assertEqual(state["parts"], [])
        self.assertEqual(state["history_stack"], [])
        self.assertIsNone(state["anchor_pt"])
        self.assertFalse(state["is_down"])
        self.assertIsNone(state["draft_box"])
        self.assertFalse(clear_current_view_boxes(state))

    def test_action_buttons_hit_test_and_save_keys(self):
        buttons = compute_action_buttons(1280, 720)
        ids = [b[0] for b in buttons]
        self.assertEqual(set(ids), {"save", "rename", "undo", "clear"})
        for action_id, _, (x1, y1, x2, y2) in buttons:
            self.assertEqual(
                hit_test_action_button((x1 + x2) // 2, (y1 + y2) // 2, 1280, 720),
                action_id,
            )
        self.assertIsNone(hit_test_action_button(100, 100, 1280, 720))
        self.assertTrue(_is_save_key(13))
        self.assertTrue(_is_save_key(10))
        self.assertTrue(_is_save_key(32))
        self.assertTrue(_is_save_key(141))
        self.assertTrue(_is_save_key(65421))
        self.assertFalse(_is_save_key(ord("a")))

    def test_resume_appends_without_overwriting_even_after_gap_and_multi_same_part(self):
        rgb = np.full((360, 640, 3), 90, dtype=np.uint8)
        pose = LocalPose(x=6.0, y=10.0, yaw_deg=0.0, pan_deg=0.0, tilt_deg=25.0, zoom=1.5)
        with tempfile.TemporaryDirectory() as tmp:
            loader = PriorLoader(Path(tmp))
            _, v1 = save_annotated_view(
                prior_loader=loader,
                site="220kv_erfeishan",
                equipment_name="1#zhubian",
                equipment_type="bianyaqi",
                equipment_center_xyz=(10.0, 10.0, 2.75),
                equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
                equipment_bounds_max_xyz=(11.0, 11.0, 5.0),
                rgb=rgb,
                pose=pose,
                equipment_boxes=((100, 40, 540, 330),),
                parts=(),
            )
            _, v2 = save_annotated_view(
                prior_loader=loader,
                site="220kv_erfeishan",
                equipment_name="1#zhubian",
                equipment_type="bianyaqi",
                equipment_center_xyz=(10.0, 10.0, 2.75),
                equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
                equipment_bounds_max_xyz=(11.0, 11.0, 5.0),
                rgb=rgb,
                pose=pose,
                equipment_boxes=(),
                parts=(
                    AnnotatedPartBox(
                        part_id="套管接头",
                        name_zh="套管接头",
                        sam31_prompt="metal electrical terminal clamp on insulator bushing",
                        xyxy=(150, 80, 210, 140),
                        xyz_world=(9.8, 10.0, 4.2),
                    ),
                    AnnotatedPartBox(
                        part_id="套管接头",
                        name_zh="套管接头",
                        sam31_prompt="metal electrical terminal clamp on insulator bushing",
                        xyxy=(280, 80, 340, 140),
                        xyz_world=(10.0, 10.0, 4.2),
                    ),
                    AnnotatedPartBox(
                        part_id="套管接头",
                        name_zh="套管接头",
                        sam31_prompt="metal electrical terminal clamp on insulator bushing",
                        xyxy=(410, 80, 470, 140),
                        xyz_world=(10.2, 10.0, 4.2),
                    ),
                ),
            )
            self.assertEqual(v1.view_id, "view_001")
            self.assertEqual(v2.view_id, "view_002")
            self.assertEqual(len(v2.parts), 3)

            # Simulate user deleting view_001 from JSON, then resuming in a new PriorLoader instance:
            # next view_id must be view_003 (never colliding with view_002!).
            ds = loader.load_dataset("1#zhubian")
            self.assertIsNotNone(ds)
            trimmed = ds.__class__(
                site=ds.site,
                equipment_name=ds.equipment_name,
                equipment_type=ds.equipment_type,
                equipment_center_xyz=ds.equipment_center_xyz,
                equipment_bounds_min_xyz=ds.equipment_bounds_min_xyz,
                equipment_bounds_max_xyz=ds.equipment_bounds_max_xyz,
                views=(ds.views[1],),
            )
            loader.save_dataset(trimmed)
            self.assertEqual(next_view_id(trimmed.views), "view_003")

            resumed_loader = PriorLoader(Path(tmp))
            _, v3 = save_annotated_view(
                prior_loader=resumed_loader,
                site="220kv_erfeishan",
                equipment_name="1#zhubian",
                equipment_type="bianyaqi",
                equipment_center_xyz=(10.0, 10.0, 2.75),
                equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
                equipment_bounds_max_xyz=(11.0, 11.0, 5.0),
                rgb=rgb,
                pose=pose,
                equipment_boxes=(),
                parts=(v2.parts[0],),
            )
            self.assertEqual(v3.view_id, "view_003")

            # Multiple boxes of the same part in view_002 must produce only 1 snapshot for view_002.
            bundle = resumed_loader.retrieve("1#zhubian", "bianyaqi", "套管接头", ablation_mode="full_prior")
            self.assertEqual([s.snapshot_id for s in bundle.prior_snapshots], ["view_002", "view_003"])

    def test_annotations_dir_unified_under_data_annotations(self):
        cfg = load_tool_config(DEFAULT_CONFIG)
        self.assertEqual(
            cfg["paths"]["annotations_dir"],
            "substation_vln/data/annotations/220kv_erfeishan/equipment_parts",
        )

    def test_preview_and_save_annotated_view_with_rgbd_3d(self):
        rgb = np.full((360, 640, 3), 90, dtype=np.uint8)
        depth_m = np.full((360, 640), 4.0, dtype=np.float32)
        pose = LocalPose(x=6.0, y=10.0, yaw_deg=0.0, pan_deg=0.0, tilt_deg=26.565, zoom=2.5)
        projector = RGBDProjector((9.0, 9.0, 0.5), (11.0, 11.0, 5.0))
        xyz, src = projector.project_bbox((290, 150, 350, 210), (360, 640), depth_m, pose, 1.0, ZoomConfig())
        self.assertEqual(src, "rgbd")
        self.assertIsNotNone(xyz)

        part = AnnotatedPartBox(
            part_id="油位计",
            name_zh="油位计",
            sam31_prompt="circular dial oil level gauge",
            xyxy=(290, 150, 350, 210),
            xyz_world=xyz,
            description="储油柜端面",
        )
        preview = draw_annotation_preview(
            rgb,
            "1#zhubian",
            [(100, 40, 540, 330)],
            [part],
            unnamed_part_boxes=[(120, 60, 180, 110), (200, 60, 260, 110)],
            pose=pose,
            zoom_config=ZoomConfig(),
            cursor_xy=(320, 180),
            anchor_xy=(290, 150),
            hud_lines=["line1", "line2"],
            status_msg="已保存 view_001，画布已清空",
            show_buttons=True,
        )
        self.assertEqual(preview.shape, rgb.shape)

        with tempfile.TemporaryDirectory() as tmp:
            loader = PriorLoader(Path(tmp))
            json_path, view = save_annotated_view(
                prior_loader=loader,
                site="220kv_erfeishan",
                equipment_name="1#zhubian",
                equipment_type="bianyaqi",
                equipment_center_xyz=(10.0, 10.0, 2.75),
                equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
                equipment_bounds_max_xyz=(11.0, 11.0, 5.0),
                rgb=rgb,
                pose=pose,
                equipment_boxes=((100, 40, 540, 330),),
                parts=(part,),
            )
            self.assertTrue(json_path.is_file())
            self.assertTrue(view.image_path.is_file())
            self.assertTrue(view.annotated_preview_path.is_file())

            bundle = loader.retrieve("1#zhubian", "bianyaqi", "油位计", ablation_mode="full_prior")
            self.assertEqual(len(bundle.prior_snapshots), 1)
            self.assertEqual(len(bundle.existing_reference_images()), 1)
            self.assertIsNotNone(bundle.expected_xyz)


if __name__ == "__main__":
    unittest.main()
