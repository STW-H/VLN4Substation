import tempfile
import unittest
from pathlib import Path

import numpy as np

from substation_vln.local_navigation.src.perception.rgbd_projector import RGBDProjector
from substation_vln.local_navigation.src.priors.loader import PriorLoader
from substation_vln.local_navigation.src.priors.schemas import AnnotatedPartBox
from substation_vln.local_navigation.src.types import LocalPose, ZoomConfig
from substation_vln.local_navigation.tools.annotate_equipment_parts import (
    draw_annotation_preview,
    save_annotated_view,
)


class AnnotatorToolTest(unittest.TestCase):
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
            rgb, "1#zhubian", [(100, 40, 540, 330)], [part], hud_lines=["line1", "line2"]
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
