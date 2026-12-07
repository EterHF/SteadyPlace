from copy import deepcopy
import unittest

from sim.parallel_design import check_splits, design, evaluations, PLANNER_MODES


class ParallelDesignTests(unittest.TestCase):
    def test_disjoint_multisets_seeds_and_noise(self):
        plan = design()
        check_splits(plan)
        self.assertEqual(len(plan["train"]), 768)
        self.assertEqual(len(plan["test"]), 32)
        self.assertEqual(len(set(tuple(sorted(j["items"])) for j in plan["train"])), 46)
        leaked = deepcopy(plan)
        leaked["train"][0]["items"] = list(reversed(plan["test"][0]["items"]))
        with self.assertRaises(ValueError):
            check_splits(leaked)

    def test_exploration_and_evaluation_assignment(self):
        plan = design()
        self.assertEqual(plan, design())
        n = len(plan["train"])
        seeds = [x for stream in plan["exploration"].values() for x in stream]
        self.assertEqual(len(set(seeds)), 3*n)
        specs = evaluations(plan, PLANNER_MODES)
        self.assertEqual(len(specs), 576)
        self.assertEqual(len({s["key"] for s in specs}), 576)
        self.assertTrue(all("action_seed" not in s["job"]["case"] for s in specs))
        for a,b in zip(plan["test"][::2], plan["test"][1::2]):
            self.assertEqual(a["case"], b["case"])
            self.assertEqual(a["items"], b["items"][::-1])
