import importlib.util
import unittest

from substation_vln.common.config.loader import load_yaml_config, resolve_project_path
from substation_vln.local_navigation.src.memory.three_d_mem import DEFAULT_CONFIG, cluster_snapshots


class MemoryTest(unittest.TestCase):
    def test_empty_scene(self):
        self.assertEqual(cluster_snapshots({}, {}), {})

    def test_missing_detection(self):
        with self.assertRaisesRegex(ValueError, "No observation"):
            cluster_snapshots({1: (0, 0)}, {"A": {2: 0.9}})

    def test_identical_centers(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            cluster_snapshots({1: (0, 0), 2: (0, 0)}, {"A": {1: 0.6}, "B": {2: 0.7}})

    def test_upstream_prefers_better_frame(self):
        source = resolve_project_path(load_yaml_config(DEFAULT_CONFIG)["source_dir"])
        if not source.exists() or not importlib.util.find_spec("HiPart"):
            self.skipTest("Install the optional 3D-Mem checkout and memory dependencies")
        scores = {"near": {1: 0.9, 2: 0.8}, "far": {1: 0.5, 2: 0.7}}
        self.assertEqual(cluster_snapshots({1: (0, 1), 2: (1, 1)}, scores), {"near": [1, 2]})
