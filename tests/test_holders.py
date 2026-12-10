"""Acceptance tests for cross-holder global coupling training.

Covers the task's required coverage:
  * fixed seed-18 scenario: 32 sources / 24 targets / 2-D / splits 3,7,22;
  * a local shard containing exactly one cluster (three tight clusters whose
    sizes match the 3/7/22 split) plus duplicate/degenerate local points;
  * empty holders and non-equal / arbitrary partitions;
  * continuous steps after cost-scale updates (three-round momentum chain);
  * late / permuted arrival order and the not-all-arrived quorum rule;
  * the persistent-process backend, including an empty holder process;
  * the wire boundary (only target-sized reductions and scalar contributions
    cross holders; full source features / cost never do);
  * the exact 7.09 ms / 1e-7 acceptance gates via the benchmark measurement.
"""
import json
import math
import random
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from masslab import distances, evaluate, fixture, solve, step  # noqa: E402
import holders  # noqa: E402
from holders import (ACCEPTANCE_ERROR_LIMIT, ACCEPTANCE_SIZES,
                     ACCEPTANCE_TIME_LIMIT_MS, CouplingError,
                     HolderCluster, LocalHolder, NotReadyError,
                     Phase, Assessment, partition_specs)  # noqa: E402
from bench_cross import centralised_chain, compare_chain, measure_backend  # noqa: E402


def central_plan(row, theta=0.0):
    scale = math.exp(theta)
    d = distances(row)
    scaled = [[scale * v for v in row] for row in d]
    return solve(scaled, row["a"], row["b"], row["epsilon"])


def assert_chain_matches(testcase, row, results, chain,
                          limit=ACCEPTANCE_ERROR_LIMIT):
    errors = compare_chain(row, results, chain)
    worst = 0.0
    for entry in errors:
        for key in ("plan_max_abs", "target_potential_max_abs",
                    "target_marginal_max_abs", "gradient_abs",
                    "theta_abs", "velocity_abs"):
            worst = max(worst, entry[key])
        testcase.assertLessEqual(entry["plan_max_abs"], limit,
                                 msg="round %d plan mismatch" % entry["round"])
        testcase.assertLessEqual(entry["theta_abs"], limit)
        testcase.assertLessEqual(entry["velocity_abs"], limit)
    testcase.assertLessEqual(worst, limit,
                             msg="worst target/update error %.3e" % worst)
    return errors, worst


class FixedAcceptanceCase(unittest.TestCase):
    """The mandated seed-18 32x24 / 3-7-22 scenario."""

    @classmethod
    def setUpClass(cls):
        cls.row = fixture(32, 24, seed=18)
        cls.chain = centralised_chain(cls.row, rounds=3)

    def test_data_constants(self):
        self.assertEqual((len(self.row["x"]), len(self.row["y"])), (32, 24))
        self.assertEqual(len(self.row["x"][0]), 2)
        self.assertEqual(tuple(ACCEPTANCE_SIZES), (3, 7, 22))
        self.assertAlmostEqual(self.row["epsilon"], 0.3)

    def test_direct_three_rounds_match_centralised(self):
        cluster = HolderCluster.direct(self.row, ACCEPTANCE_SIZES)
        try:
            self.assertTrue(cluster.ready)
            _, results, times = cluster.train(
                dict(theta=0.0, velocity=0.0, iteration=0), rounds=3)
            errors, worst = assert_chain_matches(self, self.row, results,
                                                self.chain)
            # The distributed solve must stop at the same sweep count.
            self.assertEqual([e["iterations"] for e in errors], [11, 11, 11])
            self.assertLess(worst, 1e-12)  # machine-precision parity
            # The update trajectory equals masslab.step exactly in value.
            final = results[-1].model
            ref_final = self.chain[-1]["model"]
            self.assertAlmostEqual(final["theta"], ref_final["theta"], places=12)
            self.assertAlmostEqual(final["velocity"], ref_final["velocity"],
                                   places=12)
            self.assertEqual(final["iteration"], 3)
            # Each round is a real solve+update, not a reused result.
            self.assertTrue(all(t > 0 for t in times))
        finally:
            cluster.close()

    def test_single_round_scale_step_matches(self):
        # After a scale update the next solve uses exp(theta) and still
        # matches the centralised evaluate at that same scale.
        cluster = HolderCluster.direct(self.row, ACCEPTANCE_SIZES)
        try:
            model = dict(theta=0.0, velocity=0.0, iteration=0)
            r0 = cluster.train_round(model)  # solve at theta=0, then update
            self.assertNotEqual(r0.model["theta"], 0.0)
            scaled_solution = cluster.solve(r0.model["theta"], want_plan=True)
            cen = evaluate(self.row, r0.model["theta"])
            self.assertLess(
                holders.max_plan_error(scaled_solution.plan, cen["plan"]),
                ACCEPTANCE_ERROR_LIMIT)
        finally:
            cluster.close()


class PartitionCoverage(unittest.TestCase):
    def setUp(self):
        self.row = fixture(32, 24, seed=18)
        self.central = central_plan(self.row)

    def _check(self, cluster, label):
        try:
            solution = cluster.solve(0.0, want_plan=True)
            self.assertTrue(solution.converged, label)
            pdiff = holders.max_plan_error(solution.plan, self.central["plan"])
            self.assertLess(pdiff, ACCEPTANCE_ERROR_LIMIT,
                            msg="%s plan diff %.3e" % (label, pdiff))
            gdiff = holders.max_abs_error(solution.target_potential,
                                          self.central["target_potential"])
            self.assertLess(gdiff, ACCEPTANCE_ERROR_LIMIT, msg=label)
            for j, b in enumerate(self.row["b"]):
                self.assertAlmostEqual(solution.columns[j], b, places=9,
                                       msg="%s target marginal %d" % (label, j))
            return pdiff
        finally:
            cluster.close()

    def test_unequal_sizes_including_empty_holders(self):
        for sizes in [(3, 7, 22), (32,), (0, 7, 25), (3, 0, 29),
                      (0, 0, 32), (0, 32), (1, 1, 30), (2, 2, 2, 26),
                      (5, 5, 5, 5, 5, 7)]:
            cluster = HolderCluster.direct(self.row, sizes)
            pdiff = self._check(cluster, "sizes=%r" % (sizes,))
            self.assertLess(pdiff, 1e-9)

    def test_arbitrary_shuffled_partition(self):
        rng = random.Random(2024)
        perm = rng.sample(range(32), 32)
        groups = [perm[0:3], perm[3:10], perm[10:32]]
        # Ensure global index 0 lives in one of the groups (it does by
        # construction of the permutation; partition_specs locates it).
        cluster = HolderCluster.direct(self.row, partition=groups)
        self._check(cluster, "shuffled partition")

    def test_partition_validation(self):
        with self.assertRaises(ValueError):
            partition_specs(self.row, sizes=(3, 7, 21))  # sums to 31
        with self.assertRaises(ValueError):
            partition_specs(self.row, partition=[list(range(31))])  # misses 31
        with self.assertRaises(ValueError):
            partition_specs(self.row, partition=[[0, 0, 1]])  # duplicate
        with self.assertRaises(ValueError):
            partition_specs(self.row, sizes=(3, 7, 22),
                            partition=[list(range(32))])


class SingleClusterShard(unittest.TestCase):
    """A partition where each local shard is exactly one tight cluster."""

    def _clustered_row(self, seed=18, degenerate_first=False):
        rng = random.Random(seed)
        centers = [(0.12, 0.18), (0.86, 0.14), (0.50, 0.88)]
        sizes = (3, 7, 22)
        x = []
        for c, (cx, cy) in enumerate(centers):
            for k in range(sizes[c]):
                if degenerate_first and c == 0:
                    x.append([0.12, 0.18])  # identical local points
                else:
                    x.append([cx + rng.uniform(-0.008, 0.008),
                              cy + rng.uniform(-0.008, 0.008)])
        rng_y = random.Random(99)
        y = [[rng_y.random(), rng_y.random()] for _ in range(24)]
        return dict(id="clusters", x=x, y=y, a=[1 / 32] * 32,
                    b=[1 / 24] * 24, epsilon=0.3)

    def test_one_cluster_per_holder_three_steps(self):
        row = self._clustered_row()
        chain = centralised_chain(row, rounds=3)
        cluster = HolderCluster.direct(row, (3, 7, 22))
        try:
            _, results, _ = cluster.train(rounds=3)
            errors, worst = assert_chain_matches(self, row, results, chain)
            self.assertLess(worst, 1e-10)
            # Same sweep counts as the centralised solver at every scale.
            self.assertEqual([e["iterations"] for e in errors],
                             [c["outcome"]["iterations"] for c in chain])
        finally:
            cluster.close()

    def test_degenerate_duplicate_local_cluster(self):
        row = self._clustered_row(degenerate_first=True)
        cluster = HolderCluster.direct(row, (3, 7, 22))
        try:
            sol = cluster.solve(0.0)
            cen = central_plan(row)
            self.assertTrue(sol.converged)
            self.assertLess(holders.max_plan_error(sol.plan, cen["plan"]),
                            ACCEPTANCE_ERROR_LIMIT)
        finally:
            cluster.close()


class ArrivalAndQuorum(unittest.TestCase):
    def setUp(self):
        self.row = fixture(32, 24, seed=18)

    def test_not_ready_cannot_solve_or_update(self):
        cluster = HolderCluster(self.row, (3, 7, 22))
        self.assertEqual(cluster.expected_ids,
                         ["holder-0", "holder-1", "holder-2"])
        self.assertFalse(cluster.ready)
        self.assertEqual(cluster.missing_ids, cluster.expected_ids)
        with self.assertRaises(NotReadyError):
            cluster.solve()
        with self.assertRaises(NotReadyError):
            cluster.train_round(dict(theta=0.0, velocity=0.0, iteration=0))
        cluster.close()

    def test_arrival_permutation_is_order_independent(self):
        def build(perm):
            cluster = HolderCluster(self.row, (3, 7, 22))
            for rank in perm:
                spec = cluster.specs[rank]
                ep = LocalHolder(spec.hid, spec.x, spec.a, cluster.y,
                                 cluster.b, cluster.epsilon,
                                 indices=spec.indices,
                                 anchor_pos=spec.anchor_pos)
                cluster.arrive(ep)
                if len(cluster.arrived_ids) < 3:
                    self.assertFalse(cluster.ready)
            self.assertTrue(cluster.ready)
            return cluster

        late = build((2, 0, 1))  # holder-2 arrives first, anchor last-ish
        canonical = HolderCluster.direct(self.row, (3, 7, 22))
        try:
            sol_late = late.solve(0.0)
            sol_canon = canonical.solve(0.0)
            self.assertEqual(sol_late.iterations, sol_canon.iterations)
            self.assertLess(
                holders.max_plan_error(sol_late.plan, sol_canon.plan), 1e-12)

            _, late_results, _ = late.train(
                dict(theta=0.0, velocity=0.0, iteration=0), rounds=3)
            _, canon_results, _ = canonical.train(
                dict(theta=0.0, velocity=0.0, iteration=0), rounds=3)
            for a, b in zip(late_results, canon_results):
                self.assertLess(abs(a.model["theta"] - b.model["theta"]), 1e-12)
                self.assertLess(abs(a.model["velocity"] - b.model["velocity"]),
                                1e-12)
                self.assertLess(
                    holders.max_plan_error(a.solution.plan,
                                           b.solution.plan), 1e-12)
        finally:
            late.close()
            canonical.close()

    def test_duplicate_and_unknown_arrival_rejected(self):
        cluster = HolderCluster(self.row, (3, 7, 22))
        spec = cluster.specs[0]
        ep = LocalHolder(spec.hid, spec.x, spec.a, cluster.y, cluster.b,
                         cluster.epsilon, indices=spec.indices,
                         anchor_pos=spec.anchor_pos)
        cluster.arrive(ep)
        with self.assertRaises(ValueError):
            cluster.arrive(ep)  # duplicate
        fake = type("FakeHolder", (), {"hid": "holder-9"})()
        with self.assertRaises(ValueError):
            cluster.arrive(fake)
        cluster.close()

    def test_arrival_order_validation(self):
        with self.assertRaises(ValueError):
            HolderCluster.direct(self.row, (3, 7, 22), arrival_order=(0, 0, 1))
        with self.assertRaises(ValueError):
            HolderCluster.process(self.row, (3, 7, 22),
                                  arrival_order=(3, 0, 1))


class ProcessBackend(unittest.TestCase):
    """Real persistent OS holder processes with preloaded shards."""

    def _run_three_rounds(self, sizes, arrival_order=None):
        row = fixture(32, 24, seed=18)
        chain = centralised_chain(row, rounds=3)
        cluster = HolderCluster.process(row, sizes, arrival_order=arrival_order)
        self.addCleanup(cluster.close)
        self.assertTrue(cluster.ready)
        self.assertEqual(len(cluster._endpoints), len(sizes))
        for ep in cluster._endpoints.values():
            self.assertIsNotNone(ep._proc)
            self.assertTrue(ep._proc.is_alive())
        _, results, times = cluster.train(
            dict(theta=0.0, velocity=0.0, iteration=0), rounds=3)
        errors, worst = assert_chain_matches(self, row, results, chain)
        self.assertLess(worst, 1e-10)
        self.assertTrue(all(t < 50.0 for t in times))  # generous smoke bound
        return row, results, errors

    def test_process_3_7_22_three_rounds(self):
        self._run_three_rounds((3, 7, 22))

    def test_process_empty_holder(self):
        self._run_three_rounds((0, 7, 25))

    def test_process_permuted_arrival(self):
        row, results, _ = self._run_three_rounds(
            (3, 7, 22), arrival_order=(2, 1, 0))
        # Permuted process start/arrival must give the canonical trajectory.
        canonical = HolderCluster.direct(row, (3, 7, 22))
        self.addCleanup(canonical.close)
        _, canon_results, _ = canonical.train(
            dict(theta=0.0, velocity=0.0, iteration=0), rounds=3)
        for a, b in zip(results, canon_results):
            self.assertLess(abs(a.model["theta"] - b.model["theta"]), 1e-12)
            self.assertLess(
                holders.max_plan_error(a.solution.plan, b.solution.plan), 1e-12)


class WireBoundary(unittest.TestCase):
    """The coordinator protocol must never carry full features/cost."""

    class RecordingHolder:
        def __init__(self, inner):
            self._inner = inner
            self.hid = inner.hid
            self.indices = inner.indices
            self.n = inner.n
            self.shape_log = []

        def kickoff(self, g, scale):
            self.shape_log.append(("kickoff_in", len(g)))
            phase = self._inner.kickoff(g, scale)
            self.shape_log.append(("phase_lse", len(phase.lse)))
            return phase

        def tick(self, g_shift, shift, scale):
            self.shape_log.append(("tick_in_g", len(g_shift)))
            self.shape_log.append(("tick_in_shift", type(shift).__name__))
            assessment, nxt = self._inner.tick(g_shift, shift, scale)
            self.shape_log.append(("cols", len(assessment.cols)))
            self.shape_log.append(("grad_scalar", type(assessment.grad).__name__))
            self.shape_log.append(("next_lse", len(nxt.lse)))
            return assessment, nxt

        def fetch_plan(self):
            plan = self._inner.fetch_plan()
            self.shape_log.append(("plan", len(plan),
                                   len(plan[0]) if plan else 0))
            return plan

        def close(self):
            self._inner.close()

    def test_only_target_sized_vectors_cross_per_sweep(self):
        row = fixture(32, 24, seed=18)
        specs = partition_specs(row, (3, 7, 22))
        recorders = []
        for spec in specs:
            inner = LocalHolder(spec.hid, spec.x, spec.a, row["y"], row["b"],
                                row["epsilon"], indices=spec.indices,
                                anchor_pos=spec.anchor_pos)
            recorders.append(self.RecordingHolder(inner))
        try:
            result = solve_global_wrapper(recorders, row)
            self.assertTrue(result.converged)
            # Per-sweep control payloads are target-sized (m=24) or scalars.
            for rec, spec in zip(recorders, specs):
                per_sweep = [entry for entry in rec.shape_log
                             if entry[0] in ("kickoff_in", "tick_in_g",
                                            "phase_lse", "cols", "next_lse")]
                self.assertTrue(per_sweep)
                for entry in per_sweep:
                    self.assertEqual(entry[1], 24, msg=(spec.hid, entry))
                plan_entries = [e for e in rec.shape_log if e[0] == "plan"]
                self.assertEqual(len(plan_entries), 1)
                _, nh, mw = plan_entries[0]
                self.assertEqual((nh, mw), (len(spec.indices), 24))
            # The assembled global result has the full plan but the solver
            # never exposed a 32x2 feature matrix or 32x24 cost in messages.
            self.assertEqual(len(result.plan), 32)
            self.assertEqual(len(result.plan[0]), 24)
        finally:
            for rec in recorders:
                rec.close()


def solve_global_wrapper(recorders, row):
    return holders.solve_global(recorders, row["b"], row["epsilon"],
                                scale=1.0, tol=1e-10, limit=2000,
                                want_plan=True)


class AcceptanceGates(unittest.TestCase):
    """Run the exact benchmark measurement used for the 7.09 ms gate."""

    def test_direct_benchmark_meets_gates(self):
        row = fixture(32, 24, seed=18)
        report = measure_backend("direct", row, ACCEPTANCE_SIZES, repeats=3)
        self.assertTrue(report["error_gate_pass"],
                        msg="max error %.3e" % report["max_acceptance_error"])
        self.assertLessEqual(report["max_acceptance_error"],
                             ACCEPTANCE_ERROR_LIMIT)
        # Direct in-process path has huge margin; use the stated limit.
        self.assertLessEqual(report["median_three_round_total_ms"],
                             ACCEPTANCE_TIME_LIMIT_MS)

    def test_benchmark_cli_process_backend(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "bench_cross.py"),
             "--backend", "process", "--repeats", "5"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0,
                         msg="stdout:\n%s\nstderr:\n%s"
                         % (proc.stdout[-4000:], proc.stderr[-2000:]))
        report = json.loads(proc.stdout)
        self.assertTrue(report["all_gates_pass"])
        self.assertIn("PASS", proc.stderr)
        self.assertIn("median 3-round total", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
