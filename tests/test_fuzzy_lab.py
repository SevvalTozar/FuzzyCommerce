"""Numerical regression tests for laboratory explanations."""
import sys
import unittest
from pathlib import Path
import numpy as np
import skfuzzy as fuzz

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import fuzzy_engine as fe
import fuzzy_lab as lab


class FuzzyLabTest(unittest.TestCase):
    def test_engine_explanations(self):
        for module, config in fe.MODULES.items():
            n = len(config["inputs"])
            for family in lab.FAMILIES:
                for values in ([0]*n, [100]*n, [50]*n, [12, 38, 68, 91][:n], [90, 15, 61, 27][:n]):
                    with self.subTest(module=module, family=family, values=values):
                        mam = fe.infer(module, values, "mamdani", family, detailed=True)
                        sug = fe.infer(module, values, "sugeno", family, detailed=True)
                        np.testing.assert_allclose(mam["degrees"], [fe.fuzzify(v, family) for v in values])
                        heights, clips = lab.mamdani_clips(module, mam)
                        np.testing.assert_allclose(np.max(clips, axis=0), mam["aggregated"])
                        self.assertAlmostEqual(fuzz.defuzz(fe.UNIVERSE, np.max(clips, axis=0), "centroid"), mam["score"])
                        table = lab.active_table(module, sug)
                        self.assertEqual(len(table), sug["active_rule_count"])
                        self.assertAlmostEqual(table["w × z"].sum()/table["w"].sum(), sug["score"])
                        self.assertTrue(np.all((heights >= 0) & (heights <= 1)))
                        self.assertTrue(0 <= mam["score"] <= 100 and 0 <= sug["score"] <= 100)
                        for method in ("mamdani", "sugeno"):
                            x,y,z = lab.decision_grid(module, method, family, tuple(values), 0, n-1, resolution=3)
                            for i,j in np.ndindex(z.shape):
                                changed = list(values)
                                changed[0], changed[-1] = x[i,j], y[i,j]
                                self.assertAlmostEqual(z[i,j], fe.infer(module, changed, method, family))

    def test_total_rules(self):
        self.assertEqual(sum(len(fe.build_rules(m)) for m in fe.MODULES), 243)


if __name__ == "__main__":
    unittest.main()
