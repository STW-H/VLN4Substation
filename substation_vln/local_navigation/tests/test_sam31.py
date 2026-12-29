import importlib.util
import unittest

import numpy as np

from substation_vln.common.config.loader import load_yaml_config, resolve_project_path
from substation_vln.common.models.sam31 import decode_frame
from substation_vln.local_navigation.src.memory.three_d_mem import DEFAULT_CONFIG, snapshots_from_tracks


def output(ids, scores):
    masks = np.zeros((len(ids), 4, 7), dtype=bool)
    masks[:, 1:, 2:] = True
    return {"out_obj_ids": ids, "out_probs": scores, "out_binary_masks": masks}


class Sam31Test(unittest.TestCase):
    def test_mask_to_box_filter_and_zero_id(self):
        raw = output([0, 1, 2], [0.5, 0.2, 0.9])
        raw["out_binary_masks"][2] = False
        objects = decode_frame(raw, (7, 4), 0.5)
        self.assertEqual([(d.track_id, d.xyxy) for d in objects], [(0, (2, 1, 7, 4))])

    def test_invalid_size_and_duplicate_track(self):
        with self.assertRaisesRegex(ValueError, "original frame"):
            decode_frame(output([0], [0.8]), (4, 7), 0.5)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            decode_frame(output([0, 0], [0.8, 0.9]), (7, 4), 0.5)

    def test_empty_and_mismatched_positions(self):
        self.assertEqual(snapshots_from_tracks({"0": decode_frame(output([], []), (7, 4), 0.5)}), {})
        with self.assertRaisesRegex(ValueError, "track IDs"):
            snapshots_from_tracks({"0": []}, {0: (0, 0)})

    def test_select_rgb_or_cluster_world_xy(self):
        source = resolve_project_path(load_yaml_config(DEFAULT_CONFIG)["source_dir"])
        if not source.exists() or not importlib.util.find_spec("HiPart"):
            self.skipTest("Install the optional 3D-Mem checkout and memory dependencies")
        tracks = {
            "early": decode_frame(output([0, 1], [0.9, 0.5]), (7, 4), 0.5),
            "late": decode_frame(output([0, 1], [0.6, 0.7]), (7, 4), 0.5),
        }
        self.assertEqual(snapshots_from_tracks(tracks), {"early": [0], "late": [1]})
        self.assertEqual(snapshots_from_tracks(tracks, {0: (1, 0), 1: (2, 0)}), {"early": [0, 1]})
