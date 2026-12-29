import tempfile
import unittest
from pathlib import Path

from substation_vln.local_navigation.src.priors.loader import PriorLoader
from substation_vln.local_navigation.src.priors.schemas import (
    AnnotatedPartBox,
    AnnotatedView,
    EquipmentAnnotationDataset,
    suggest_sam31_prompt,
)
from substation_vln.local_navigation.src.types import LocalPose, SnapshotStatus


class AnnotationPriorsTest(unittest.TestCase):
    def test_prompt_suggestion_and_annotation_roundtrip(self):
        self.assertIn("oil level", suggest_sam31_prompt("油位计"))
        self.assertIn("pressure gauge", suggest_sam31_prompt("SF6压力表"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "images" / "view_001.png"
            prev = root / "images" / "view_001_preview.png"
            img.parent.mkdir(parents=True, exist_ok=True)
            img.write_bytes(b"rgb")
            prev.write_bytes(b"preview")

            pose = LocalPose(x=13.0, y=10.0, yaw_deg=180.0, pan_deg=0.0, tilt_deg=38.0, zoom=2.5)
            dataset = EquipmentAnnotationDataset(
                site="220kv_erfeishan",
                equipment_name="1#zhubian",
                equipment_type="bianyaqi",
                equipment_center_xyz=(10.0, 10.0, 3.0),
                equipment_bounds_min_xyz=(8.5, 8.5, 0.2),
                equipment_bounds_max_xyz=(11.5, 11.5, 5.8),
                views=(
                    AnnotatedView(
                        view_id="view_001",
                        image_path=img,
                        annotated_preview_path=prev,
                        pose=pose,
                        azimuth_deg=0.0,
                        distance_m=3.0,
                        equipment_boxes=((100, 50, 1100, 680),),
                        parts=(
                            AnnotatedPartBox(
                                part_id="油位计",
                                name_zh="油位计",
                                sam31_prompt="circular dial oil level gauge",
                                xyxy=(520, 180, 600, 260),
                                xyz_world=(10.0, 10.2, 4.9),
                                description="位于顶部储油柜端面",
                                quality_score=0.9,
                            ),
                            AnnotatedPartBox(
                                part_id="端子箱",
                                name_zh="端子箱",
                                sam31_prompt="metal electrical control cabinet",
                                xyxy=(400, 480, 560, 640),
                                xyz_world=(10.1, 10.0, 1.5),
                                quality_score=0.85,
                            ),
                        ),
                    ),
                ),
            )
            loader = PriorLoader(root)
            saved = loader.save_dataset(dataset)
            self.assertTrue(saved.is_file())

            full = loader.retrieve("1#zhubian", "bianyaqi", "油位计", ablation_mode="full_prior")
            self.assertEqual(len(full.prior_snapshots), 1)
            self.assertEqual(full.prior_snapshots[0].status, SnapshotStatus.PRIOR_UNVERIFIED)
            self.assertEqual(len(full.context_parts), 1)
            self.assertEqual(full.context_parts[0].name_zh, "端子箱")
            self.assertEqual(full.existing_reference_images(2), [prev.resolve()])
            self.assertIsNotNone(full.expected_xyz)
            self.assertGreater(full.height_fraction_range[0], 0.5)

            ann_only = loader.retrieve("1#zhubian", "bianyaqi", "油位计", ablation_mode="annotation_only")
            self.assertEqual(len(ann_only.prior_snapshots), 0)
            self.assertEqual(len(ann_only.existing_reference_images(2)), 1)

            online_only = loader.retrieve("1#zhubian", "bianyaqi", "油位计", ablation_mode="online_only")
            self.assertEqual(len(online_only.prior_snapshots), 0)
            self.assertEqual(len(online_only.existing_reference_images(2)), 0)
            self.assertEqual(len(online_only.context_parts), 0)

            # Write-back verified capture
            loader.append_verified_view(
                site="220kv_erfeishan",
                equipment_name="1#zhubian",
                equipment_type="bianyaqi",
                equipment_center_xyz=(10.0, 10.0, 3.0),
                equipment_bounds_min_xyz=(8.5, 8.5, 0.2),
                equipment_bounds_max_xyz=(11.5, 11.5, 5.8),
                pose=pose,
                part_id="油位计",
                part_name_zh="油位计",
                sam31_prompt="circular dial oil level gauge",
                xyxy=(540, 200, 620, 280),
                xyz_world=(10.0, 10.2, 4.9),
                quality_score=0.94,
                image_path=img,
            )
            reloaded = loader.load_dataset("1#zhubian")
            self.assertEqual(len(reloaded.views), 2)


if __name__ == "__main__":
    unittest.main()
