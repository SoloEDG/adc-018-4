#!/usr/bin/env python3
"""Acceptance benchmark for the cross-holder global coupling training.

Fixed task scenario
-------------------
seed 18, 32 source points and 24 target points in 2-D, three holders owning
contiguous shards of sizes 3 / 7 / 22.  Holder processes are started once and
their shards preloaded BEFORE the timed region.  Every timed trial runs three
continuous solve+update rounds from the initial model
(theta=0, velocity=0, rate=0.01, momentum=0.8, epsilon=0.3) with the cost
scale evolving after each update.

Acceptance gates (from the task statement)
------------------------------------------
* median three-round wall time after process start/preload <= 7.09 ms;
* target (full coupling plan, target potentials and realised target
  marginals) and update (gradient, theta, velocity) errors versus the
  centralised ``masslab`` chain <= 1e-7.

Usage:
    python3 bench_cross.py                 # process backend, 11 trials
    python3 bench_cross.py --backend direct
    python3 bench_cross.py --backend both --repeats 21
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from masslab import evaluate, fixture, step  # noqa: E402
import holders  # noqa: E402
from holders import (ACCEPTANCE_ERROR_LIMIT, ACCEPTANCE_SIZES,
                     ACCEPTANCE_TIME_LIMIT_MS, HolderCluster,
                     max_abs_error, max_plan_error)

SEED = 18
N_SOURCES = 32
N_TARGETS = 24
DIM = 2
ROUNDS = 3
RATE = 0.01
MOMENTUM = 0.8
EPSILON = 0.3  # fixture(32, 24, 18) uses epsilon=0.3


def centralised_chain(row: Dict[str, Any], rounds: int = ROUNDS,
                       rate: float = RATE) -> List[Dict[str, Any]]:
    """Reference trajectory produced by the existing centralised step()."""
    model = dict(theta=0.0, velocity=0.0, iteration=0)
    chain: List[Dict[str, Any]] = []
    for _ in range(rounds):
        theta_before = model["theta"]
        outcome = evaluate(row, theta_before)
        updated = step(model, [row], 1, rate=rate)
        chain.append(dict(theta_before=theta_before, outcome=outcome,
                          model=updated))
        model = updated
    return chain


def compare_chain(row: Dict[str, Any], results: List[Any],
                  chain: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    errors: List[Dict[str, float]] = []
    for k, round_result in enumerate(results):
        solution = round_result.solution
        reference = chain[k]
        cen_out = reference["outcome"]
        cen_model = reference["model"]
        errors.append({
            "round": k,
            "iterations": solution.iterations,
            "solver_residual": solution.residual,
            "plan_max_abs": max_plan_error(solution.plan, cen_out["plan"]),
            "target_potential_max_abs": max_abs_error(
                solution.target_potential, cen_out["target_potential"]),
            "target_marginal_max_abs": max(
                abs(solution.columns[j] - row["b"][j])
                for j in range(len(row["b"]))),
            "gradient_abs": abs(solution.gradient - cen_out["gradient"]),
            "theta_abs": abs(round_result.model["theta"] - cen_model["theta"]),
            "velocity_abs": abs(round_result.model["velocity"]
                                 - cen_model["velocity"]),
        })
    return errors


def measure_backend(backend: str, row: Dict[str, Any],
                    sizes: Tuple[int, ...], repeats: int,
                    rounds: int = ROUNDS,
                    arrival_order: Tuple[int, ...] | None = None
                    ) -> Dict[str, Any]:
    # ---- process startup + one-time preload (excluded from timing) ----
    t_start = time.perf_counter_ns()
    if backend == "process":
        cluster = HolderCluster.process(row, sizes, arrival_order=arrival_order,
                                        rate=RATE, momentum=MOMENTUM)
    elif backend == "direct":
        cluster = HolderCluster.direct(row, sizes, arrival_order=arrival_order,
                                      rate=RATE, momentum=MOMENTUM)
    else:
        raise ValueError(backend)
    startup_ms = (time.perf_counter_ns() - t_start) / 1e6

    try:
        # Untimed warm-up / correctness sequence from the same initial model.
        warm_model = dict(theta=0.0, velocity=0.0, iteration=0)
        _, warm_results, warm_round_ms = cluster.train(warm_model, rounds=rounds)

        sequence_ms: List[float] = []
        round_ms: List[float] = []
        for _ in range(repeats):
            model = dict(theta=0.0, velocity=0.0, iteration=0)
            t0 = time.perf_counter_ns()
            _, results, rtimes = cluster.train(model, rounds=rounds)
            sequence_ms.append((time.perf_counter_ns() - t0) / 1e6)
            round_ms.extend(rtimes)

        chain = centralised_chain(row, rounds=rounds)
        errors = compare_chain(row, warm_results, chain)
        max_error = max(
            max(entry[key] for entry in errors)
            for key in ("plan_max_abs", "target_potential_max_abs",
                        "target_marginal_max_abs", "gradient_abs",
                        "theta_abs", "velocity_abs"))
        return {
            "backend": backend,
            "holder_count": len(sizes),
            "sizes": list(sizes),
            "process_start_and_preload_ms": startup_ms,
            "warm_round_ms": [round(v, 6) for v in warm_round_ms],
            "trials": repeats,
            "three_round_total_ms": [round(v, 6) for v in sequence_ms],
            "median_three_round_total_ms": statistics.median(sequence_ms),
            "min_three_round_total_ms": min(sequence_ms),
            "max_three_round_total_ms": max(sequence_ms),
            "median_single_round_ms": statistics.median(round_ms),
            "median_warm_single_round_ms": statistics.median(warm_round_ms),
            "errors": errors,
            "max_acceptance_error": max_error,
            "time_gate_pass": statistics.median(sequence_ms)
            <= ACCEPTANCE_TIME_LIMIT_MS,
            "error_gate_pass": max_error <= ACCEPTANCE_ERROR_LIMIT,
        }
    finally:
        cluster.close()


def run(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["process", "direct", "both"],
                        default="process")
    parser.add_argument("--repeats", type=int, default=11,
                        help="number of timed three-round sequences")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(ACCEPTANCE_SIZES))
    parser.add_argument("--arrival-order", type=int, nargs="+", default=None,
                        help="optional permutation of holder ranks at arrival")
    args = parser.parse_args(argv)

    row = fixture(N_SOURCES, N_TARGETS, SEED)
    if row["epsilon"] != EPSILON:
        raise RuntimeError("unexpected fixture epsilon: %r" % row["epsilon"])
    sizes = tuple(args.sizes)
    if sum(sizes) != N_SOURCES:
        parser.error("--sizes must sum to %d" % N_SOURCES)
    order = tuple(args.arrival_order) if args.arrival_order else None
    if order is not None and sorted(order) != list(range(len(sizes))):
        parser.error("--arrival-order must be a permutation of holder ranks 0..%d"
                     % (len(sizes) - 1))

    backends = ["process", "direct"] if args.backend == "both" else [args.backend]
    reports = [measure_backend(b, row, sizes, args.repeats,
                               arrival_order=order) for b in backends]
    report = {
        "scenario": {
            "seed": SEED, "sources": N_SOURCES, "targets": N_TARGETS,
            "dimension": DIM, "holder_sizes": list(sizes),
            "rounds": ROUNDS, "rate": RATE, "momentum": MOMENTUM,
            "epsilon": row["epsilon"], "cost_scale_initial": 1.0,
            "initial_model": {"theta": 0.0, "velocity": 0.0},
            "arrival_order": list(order) if order else list(range(len(sizes))),
        },
        "gates": {
            "median_three_round_time_ms_limit": ACCEPTANCE_TIME_LIMIT_MS,
            "target_and_update_error_limit": ACCEPTANCE_ERROR_LIMIT,
            "timing_metric": "median wall time of one continuous 3-round "
                             "solve+update sequence, measured after holder "
                             "process start and shard preload",
        },
        "backends": reports,
        "all_gates_pass": all(r["time_gate_pass"] and r["error_gate_pass"]
                              for r in reports),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    print("\n=== acceptance summary ===", file=sys.stderr)
    for r in reports:
        print("[%s] median 3-round total = %.4f ms (limit %.2f ms) %s"
              % (r["backend"], r["median_three_round_total_ms"],
                 ACCEPTANCE_TIME_LIMIT_MS,
                 "PASS" if r["time_gate_pass"] else "FAIL"), file=sys.stderr)
        print("[%s] max target/update error = %.3e (limit %.0e) %s"
              % (r["backend"], r["max_acceptance_error"],
                 ACCEPTANCE_ERROR_LIMIT,
                 "PASS" if r["error_gate_pass"] else "FAIL"), file=sys.stderr)
        for e in r["errors"]:
            print("    round %d: plan %.2e g %.2e marg %.2e grad %.2e "
                  "theta %.2e vel %.2e (iters %d, resid %.1e)"
                  % (e["round"], e["plan_max_abs"],
                     e["target_potential_max_abs"], e["target_marginal_max_abs"],
                     e["gradient_abs"], e["theta_abs"], e["velocity_abs"],
                     e["iterations"], e["solver_residual"]), file=sys.stderr)
    return 0 if report["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(run())
