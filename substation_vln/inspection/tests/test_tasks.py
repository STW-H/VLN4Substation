from __future__ import annotations

import unittest

from substation_vln.inspection.src.tasks.instruction_parser import canonicalize_catalog_references
from substation_vln.inspection.src.tasks.schema import RoutePlan


class TaskParsingTest(unittest.TestCase):
    def test_route_plan_validates_mode_and_intermediate_points(self):
        plan = RoutePlan.from_model_response(
            {
                "start_point": "gate_1",
                "movement_mode": "safe",
                "target_point": "1#duanluqi_1",
                "intermediate_points": ["gate_2"],
            },
            raw_instruction="从gate_1经gate_2安全巡视断路器",
            provider="deepseek",
            model="deepseek-v4-pro",
        )
        self.assertEqual(plan.movement_mode, "safe")
        self.assertEqual(plan.start_point, "gate_1")
        self.assertEqual(plan.intermediate_points, ["gate_2"])

    def test_deepseek_catalog_references_are_canonicalized(self):
        payload = canonicalize_catalog_references(
            {
                "start_point": "ＧＡＴＥ－１",
                "target_point": "1",
                "intermediate_points": ["2"],
            },
            [
                {"start_point_index": 1, "start_point_name": "gate_1"},
                {"start_point_index": 2, "start_point_name": "gate_2"},
            ],
            [{"equipment_index": 1, "equipment_name": "1#duanluqi_1"}],
        )
        self.assertEqual(payload["start_point"], "gate_1")
        self.assertEqual(payload["target_point"], "1#duanluqi_1")
        self.assertEqual(payload["intermediate_points"], ["gate_2"])
        plan = RoutePlan.from_model_response(
            {**payload, "movement_mode": "safe"},
            raw_instruction="test",
            provider="deepseek",
            model="deepseek-v4-pro",
        )
        self.assertEqual(plan.target_point, "1#duanluqi_1")
        self.assertEqual(plan.intermediate_points, ["gate_2"])


if __name__ == "__main__":
    unittest.main()
