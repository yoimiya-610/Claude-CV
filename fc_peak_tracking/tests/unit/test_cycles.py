import unittest

import numpy as np

from fc_peak_tracking.models import ANODIC, CATHODIC, CVTrace, SampleMeta
from fc_peak_tracking.preprocessing.cycles import (build_branches, group_cycles, segment_branches,
                                                   find_turning_points)
from tests.helpers import cfg, triangular_program


def trace(E, I=None):
    if I is None:
        I = np.sin(np.asarray(E) * 10.0)
    return CVTrace(meta=SampleMeta(sample_id="S"), potential_V=np.asarray(E, float),
                   current_A=np.asarray(I, float))


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def test_forward_start_single_cycle(self):
        E = triangular_program(2.8, 3.6, 200)
        seg = segment_branches(E, self.cfg)
        self.assertEqual(len(seg.spans), 2)
        self.assertEqual(seg.spans[0].direction, ANODIC)
        self.assertEqual(seg.spans[1].direction, CATHODIC)
        self.assertEqual(seg.spans[0].start, 0)
        self.assertEqual(seg.spans[1].stop, E.size - 1)

    def test_reverse_start_single_cycle(self):
        E = triangular_program(2.8, 3.6, 200, start_low=False)
        seg = segment_branches(E, self.cfg)
        self.assertEqual([s.direction for s in seg.spans], [CATHODIC, ANODIC])

    def test_turning_points(self):
        E = triangular_program(2.8, 3.6, 200)
        verts = find_turning_points(E, 0.05)
        self.assertEqual(len(verts), 1)
        self.assertAlmostEqual(E[verts[0]], 3.6, places=6)

    def test_vertex_jitter_does_not_split(self):
        E = triangular_program(2.8, 3.6, 200)
        E = E + 0.002 * np.sin(np.arange(E.size) * 0.3)
        seg = segment_branches(E, self.cfg)
        self.assertEqual(len(seg.spans), 2)

    def test_hold_at_vertex_is_dropped(self):
        up = np.linspace(2.8, 3.6, 200)
        hold = np.full(40, 3.6)
        down = np.linspace(3.6, 2.8, 200)
        seg = segment_branches(np.concatenate([up, hold, down]), self.cfg)
        self.assertEqual([s.direction for s in seg.spans], [ANODIC, CATHODIC])

    def test_too_short_span_is_discarded(self):
        E = np.concatenate([np.linspace(2.8, 3.6, 200), np.linspace(3.6, 3.58, 30),
                            np.linspace(3.58, 2.8, 200)])
        seg = segment_branches(E, self.cfg)
        self.assertEqual(len(seg.spans), 2)

    def test_flat_trace_produces_no_branch(self):
        seg = segment_branches(np.full(100, 3.0), self.cfg)
        self.assertEqual(seg.spans, [])


class CycleGroupingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()

    def run_pipeline(self, E, source_type="instrument_raw"):
        t = trace(E)
        seg = segment_branches(E, self.cfg)
        branches = build_branches(t, seg, E, self.cfg)
        notes = []
        branches = group_cycles(branches, self.cfg, source_type=source_type, notes=notes)
        return branches, notes

    def test_single_cycle_pairs(self):
        branches, _ = self.run_pipeline(triangular_program(2.8, 3.6, 200))
        self.assertEqual(len({b.cycle_key for b in branches}), 1)
        self.assertEqual({b.direction for b in branches}, {ANODIC, CATHODIC})

    def test_multi_cycle_never_crosses(self):
        E = triangular_program(2.8, 3.6, 150, cycles=3)
        branches, _ = self.run_pipeline(E)
        keys = [b.cycle_key for b in branches]
        self.assertEqual(keys, [1, 1, 2, 2, 3, 3])

    def test_anodic_without_partner(self):
        up = np.linspace(2.8, 3.6, 200)
        branches, notes = self.run_pipeline(up)
        self.assertEqual(len(branches), 1)
        self.assertIsNone(branches[0].cycle_key)
        self.assertTrue(any("no cathodic partner" in n for n in notes))

    def test_raw_index_order_preserved(self):
        E = triangular_program(2.8, 3.6, 120)
        branches, _ = self.run_pipeline(E)
        for b in branches:
            self.assertTrue(np.all(np.diff(b.raw_indices) > 0))
        self.assertEqual(branches[0].raw_indices[0], 0)
        self.assertEqual(branches[-1].raw_indices[-1], E.size - 1)

    def test_reverse_start_partial_branch_orphaned(self):
        E = np.concatenate([np.linspace(3.2, 2.8, 100), np.linspace(2.8, 3.6, 200),
                            np.linspace(3.6, 2.8, 200)])
        branches, _ = self.run_pipeline(E)
        complete = [b for b in branches if b.cycle_key is not None]
        self.assertEqual(len(complete), 2)
        self.assertEqual({b.direction for b in complete}, {ANODIC, CATHODIC})


if __name__ == "__main__":
    unittest.main()
