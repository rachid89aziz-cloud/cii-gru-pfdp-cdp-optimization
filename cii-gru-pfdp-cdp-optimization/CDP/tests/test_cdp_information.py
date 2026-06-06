from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cdp_solver


class CDPInformationTests(unittest.TestCase):
    def test_each_subproblem_receives_only_observed_information(self):
        captured = []
        original_solver = cdp_solver.solve_flat_dp_subproblem

        def fake_pfdp_solve(return_path, params):
            rp = np.asarray(return_path, dtype=float).copy()
            captured.append(
                {
                    "return_path": rp,
                    "X0": float(params["X0"]),
                    "T": int(params["T"]),
                    "time_offset": int(params["time_offset"]),
                }
            )
            return {
                "c_path": np.zeros(rp.size, dtype=float),
                "b_path": np.zeros(rp.size, dtype=float),
                "rho_path": np.zeros(rp.size, dtype=float),
            }

        cdp_solver.solve_flat_dp_subproblem = fake_pfdp_solve
        try:
            out = cdp_solver.cdp_rollout(
                [0.11, 0.22, 0.33],
                x0=100_000.0,
                params={"r": 0.02},
            )
        finally:
            cdp_solver.solve_flat_dp_subproblem = original_solver

        self.assertEqual(len(captured), 3)
        np.testing.assert_allclose(captured[0]["return_path"], [0.02, 0.02, 0.02])
        np.testing.assert_allclose(captured[1]["return_path"], [0.11, 0.11])
        np.testing.assert_allclose(captured[2]["return_path"], [0.22])
        self.assertEqual([call["time_offset"] for call in captured], [0, 1, 2])
        self.assertEqual([call["T"] for call in captured], [3, 2, 1])

        # With zero risky allocation in the fake policy, realized future returns
        # affect neither the decisions nor the wealth states passed into decisions.
        np.testing.assert_allclose(out["forecast_state_path"], [0.02, 0.11, 0.22])


if __name__ == "__main__":
    unittest.main()
