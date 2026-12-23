"""Exercise the published benchmark design without downloading models."""

import ast
from pathlib import Path
from collections import Counter
import unittest

from run import phase_trial, qwen_trial


class BenchmarkDesign(unittest.TestCase):
    def test_prompts(self):
        self.assertEqual(qwen_trial.MODELS, phase_trial.MODELS)
        self.assertEqual(qwen_trial.PROMPTS, phase_trial.PROMPTS[:12])
        self.assertEqual(len({text for _, text in phase_trial.PROMPTS}), 24)
        self.assertEqual(Counter(cat for cat, _ in phase_trial.PROMPTS),
                         {"format": 8, "code": 8, "prose": 8})

    def test_order(self):
        first = list(phase_trial.plan(1))
        both = list(phase_trial.plan(2))
        self.assertEqual(sorted(i for _, i, _ in first), list(range(24)))
        self.assertEqual(both, first + [(2, i, order[::-1]) for _, i, order in reversed(first)])
        for _, _, order in both:
            self.assertEqual(sorted(order), list("ABC"))
        with self.assertRaises(ValueError):
            list(phase_trial.plan(0))

    def test_lean_inputs(self):
        path = Path(phase_trial.__file__).with_name("Schedule.lean")
        declarations = dict(line[4:].split(" : List Row := ", 1)
                            for line in path.read_text(encoding="utf-8").splitlines()
                            if " : List Row := [" in line)
        labels = ["format", "code", "prose"]
        for rep, name in enumerate(("first", "second"), start=1):
            rows = [(i + 1, labels.index(phase_trial.PROMPTS[i][0]),
                     ["ABC".index(arm) for arm in order])
                    for r, i, order in phase_trial.plan(2) if r == rep]
            self.assertEqual(rows, ast.literal_eval(declarations[name]))


if __name__ == "__main__":
    unittest.main()
