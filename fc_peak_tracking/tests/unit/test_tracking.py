import itertools
import math
import unittest

import numpy as np

from fc_peak_tracking.assignment.tracking import build_stages, brute_force, solve, transition
from fc_peak_tracking.models import NULL_STATE, PairCandidate
from tests.helpers import cfg


def make_pair(pid, mid, sep, leff, u=0.005, tau=0.45, w=0.75):
    return PairCandidate(sample_id="S", pair_id=pid, ox_id=pid + "-ox", red_id=pid + "-red",
                         cycle_id=1, E_pa_V=mid + sep / 2, E_pc_V=mid - sep / 2, delta_Ep_V=sep,
                         midpoint_V=mid, conventional=True, scores={}, available={},
                         missing_reasons={}, current_ratio=None, L=leff, q=1.0, L_eff=leff,
                         unary=w * (leff - tau), u_midpoint_V=u, u_separation_V=2 * u)


def stages_from(specs, xs):
    entries = [{"sample_id": f"S{i}", "x": x, "pairs": ps} for i, (ps, x) in enumerate(zip(specs, xs))]
    return build_stages(entries)


class DPTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def test_null_state_is_always_present(self):
        st = stages_from([[make_pair("a", 3.1, 0.06, 0.9)]], [0.0])
        self.assertEqual(st[0][0].state_id, NULL_STATE)
        self.assertEqual(len(st[0]), 2)

    def test_null_transition_has_no_continuity_term(self):
        st = stages_from([[make_pair("a", 3.1, 0.06, 0.9)], [make_pair("b", 3.2, 0.06, 0.9)]], [0.0, 0.25])
        self.assertEqual(transition(st[0][0], st[1][1], self.cfg), 0.0)
        self.assertEqual(transition(st[0][1], st[1][0], self.cfg), 0.0)

    def test_transition_is_symmetric_in_direction(self):
        a = make_pair("a", 3.10, 0.06, 0.9)
        b = make_pair("b", 3.25, 0.06, 0.9)
        st = stages_from([[a], [b]], [0.0, 0.25])
        t_fwd = transition(st[0][1], st[1][1], self.cfg)
        st2 = stages_from([[b], [a]], [0.0, 0.25])
        t_rev = transition(st2[0][1], st2[1][1], self.cfg)
        self.assertAlmostEqual(t_fwd, t_rev)

    def test_abstains_when_nothing_scores(self):
        st = stages_from([[make_pair("a", 3.1, 0.06, 0.2)]], [0.0])
        res = solve(st, self.cfg)
        self.assertEqual(res["selected_ids"], [NULL_STATE])

    def test_middle_missing_never_interpolates(self):
        specs = [[make_pair("a", 3.10, 0.06, 0.9)], [], [make_pair("c", 3.30, 0.06, 0.9)]]
        st = stages_from(specs, [0.0, 0.5, 1.0])
        res = solve(st, self.cfg)
        self.assertEqual(res["selected_ids"], [st[0][1].state_id, NULL_STATE, st[2][1].state_id])

    def test_lambda_zero_matches_local_choice(self):
        specs = [[make_pair("a1", 3.10, 0.06, 0.9), make_pair("a2", 3.60, 0.30, 0.5)],
                 [make_pair("b1", 3.80, 0.06, 0.9), make_pair("b2", 3.12, 0.06, 0.85)]]
        st = stages_from(specs, [0.0, 0.25])
        res = solve(st, self.cfg, lam=0.0)
        self.assertEqual(res["selected_ids"], ["a1", "b1"])

    def test_tie_break_is_deterministic(self):
        p = make_pair("a", 3.1, 0.06, 0.45)      # L_eff == tau_pair -> unary 0, same as NULL
        st = stages_from([[p]], [0.0])
        r1 = solve(st, self.cfg)["selected_ids"]
        r2 = solve(st, self.cfg)["selected_ids"]
        self.assertEqual(r1, r2)
        self.assertEqual(r1, [NULL_STATE])

    def test_repeat_runs_identical(self):
        specs = [[make_pair(f"a{i}", 3.1 + 0.02 * i, 0.06, 0.9 - 0.1 * i) for i in range(3)],
                 [make_pair(f"b{i}", 3.15 + 0.02 * i, 0.07, 0.8 - 0.1 * i) for i in range(3)],
                 [make_pair(f"c{i}", 3.2 + 0.02 * i, 0.06, 0.85 - 0.1 * i) for i in range(3)]]
        st = stages_from(specs, [0.0, 0.25, 0.5])
        a = solve(st, self.cfg)
        b = solve(st, self.cfg)
        self.assertEqual(a["selected_ids"], b["selected_ids"])
        self.assertAlmostEqual(a["J"], b["J"], places=12)

    def test_margin_counts_null_as_competitor(self):
        st = stages_from([[make_pair("a", 3.1, 0.06, 0.5)]], [0.0])
        res = solve(st, self.cfg)
        self.assertIn(res["selected_ids"][0], res["margins"])
        if res["selected_ids"][0] == NULL_STATE:
            self.assertAlmostEqual(res["margins"][NULL_STATE], 0.75 * 0.05, places=9)

    def test_matches_brute_force_random(self):
        rng = np.random.default_rng(7)
        for trial in range(25):
            n_stages = int(rng.integers(2, 5))
            specs, xs = [], []
            for k in range(n_stages):
                n_states = int(rng.integers(1, 4))
                mid = 3.1 + 0.05 * k
                ps = []
                for j in range(n_states):
                    ps.append(make_pair(f"s{k}p{j}", mid + float(rng.normal(0, 0.03)),
                                        0.05 + float(rng.normal(0, 0.02)),
                                        float(rng.uniform(0.3, 1.0))))
                specs.append(ps)
                xs.append(float(k) * 0.25)
            st = stages_from(specs, xs)
            dp = solve(st, self.cfg)
            best, paths = brute_force(st, self.cfg)
            self.assertAlmostEqual(dp["J"], best, places=9, msg=f"trial {trial}")
            self.assertIn(dp["selected_ids"], paths, msg=f"trial {trial}")


if __name__ == "__main__":
    unittest.main()
