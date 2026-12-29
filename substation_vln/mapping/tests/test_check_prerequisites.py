import tempfile
import unittest
from pathlib import Path

from substation_vln.common.utils.io import write_json
from substation_vln.local_navigation.src.priors.loader import PriorLoader
from substation_vln.local_navigation.src.priors.schemas import (
    AnnotatedPartBox,
    AnnotatedView,
    EquipmentAnnotationDataset,
)
from substation_vln.local_navigation.src.types import LocalPose
from substation_vln.mapping.tools.check_prerequisites import (
    format_report,
    run_prerequisite_checks,
)


class CheckPrerequisitesTest(unittest.TestCase):
    def _setup_workspace(self, root: Path, *, with_annotation: bool) -> dict:
        root.mkdir(parents=True, exist_ok=True)
        gaussian = root / "scene.ply"
        gaussian.write_bytes(b"ply")
        reg = root / "reg.json"
        write_json(reg, {"final_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]})
        plan_npz = root / "planning_map.npz"
        plan_npz.write_bytes(b"npz")
        plan_meta = root / "planning_map_metadata.json"
        write_json(plan_meta, {"grid": {}})
        eq_geom = root / "equipment_geometry.json"
        write_json(
            eq_geom,
            [{"equipment_name": "1#zhubian", "equipment_type": "bianyaqi"}],
        )
        mem_dir = root / "3D-Mem"
        (mem_dir / "src").mkdir(parents=True)
        (mem_dir / "src" / "hierarchy_clustering.py").write_text("# mock\n")
        sam_dir = root / "sam3"
        (sam_dir / "sam3").mkdir(parents=True)
        (sam_dir / "sam3" / "model_builder.py").write_text("# mock\n")
        sam_ckpt = root / "sam31.pt"
        sam_ckpt.write_bytes(b"pt")
        mem_cfg = root / "3d_mem.yaml"
        mem_cfg.write_text(
            f"source_dir: {mem_dir}\nsam31:\n  source_dir: {sam_dir}\n  checkpoint: {sam_ckpt}\n"
        )
        qwen_dir = root / "checkpoints" / "Qwen3.5-9B"
        qwen_dir.mkdir(parents=True)
        (qwen_dir / "config.json").write_text("{}")
        (qwen_dir / "model.safetensors").write_bytes(b"w")

        ann_dir = root / "annotations"
        if with_annotation:
            img = ann_dir / "images" / "1#zhubian" / "view_001.png"
            img.parent.mkdir(parents=True)
            img.write_bytes(b"png")
            loader = PriorLoader(ann_dir)
            loader.save_dataset(
                EquipmentAnnotationDataset(
                    site="test",
                    equipment_name="1#zhubian",
                    equipment_type="bianyaqi",
                    equipment_center_xyz=(10.0, 10.0, 3.0),
                    equipment_bounds_min_xyz=(9.0, 9.0, 0.5),
                    equipment_bounds_max_xyz=(11.0, 11.0, 5.5),
                    views=(
                        AnnotatedView(
                            view_id="view_001",
                            image_path=img,
                            annotated_preview_path=img,
                            pose=LocalPose(13.0, 10.0, 180.0, 0.0, 35.0, 2.0),
                            azimuth_deg=0.0,
                            distance_m=3.0,
                            equipment_boxes=((10, 10, 100, 100),),
                            parts=(
                                AnnotatedPartBox(
                                    part_id="油位计",
                                    name_zh="油位计",
                                    sam31_prompt="oil level gauge",
                                    xyxy=(40, 20, 60, 40),
                                    xyz_world=(10.0, 10.0, 4.8),
                                ),
                            ),
                        ),
                    ),
                )
            )

        return {
            "source_dir": str(mem_dir),
            "sam31": {"source_dir": str(sam_dir), "checkpoint": str(sam_ckpt)},
            "paths": {
                "gaussian": str(gaussian),
                "registration_json": str(reg),
                "planning_map": str(plan_npz),
                "planning_metadata": str(plan_meta),
                "equipment_geometry": str(eq_geom),
                "annotations_dir": str(ann_dir),
            },
        }

    def test_complete_and_missing_prerequisites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_ready = self._setup_workspace(root / "ready", with_annotation=True)
            items = run_prerequisite_checks(
                cfg_ready,
                equipment="1#zhubian",
                part="油位计",
                ablation_mode="full_prior",
                checkpoints_dir=root / "ready" / "checkpoints",
            )
            _, passed = format_report(items)
            self.assertTrue(passed)

            # Missing target part annotation fails in full_prior, passes in online_only
            cfg_missing = self._setup_workspace(root / "missing", with_annotation=False)
            items_fail = run_prerequisite_checks(
                cfg_missing,
                equipment="1#zhubian",
                part="油位计",
                ablation_mode="full_prior",
                checkpoints_dir=root / "missing" / "checkpoints",
            )
            report_fail, passed_fail = format_report(items_fail)
            self.assertFalse(passed_fail)
            self.assertIn("annotate_equipment_parts.py", report_fail)

            items_online = run_prerequisite_checks(
                cfg_missing,
                equipment="1#zhubian",
                part="油位计",
                ablation_mode="online_only",
                checkpoints_dir=root / "missing" / "checkpoints",
            )
            _, passed_online = format_report(items_online)
            self.assertTrue(passed_online)


if __name__ == "__main__":
    unittest.main()
