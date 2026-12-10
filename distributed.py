"""Distributed / cross-holder global coupling training entry point.

This module is a thin, stable vocabulary alias for :mod:`holders`, which
contains the implementation.  The key distinction from the original
data-parallel ``masslab.step(..., workers=N)`` is that all holder shards
solve ONE global coupling together: the shared target marginals ``b`` are
contested once across all sources instead of being reused independently by
each device.

Typical use (fixed acceptance scenario, seed 18, 32x24, splits 3/7/22)::

    from distributed import CrossHolderCluster
    from masslab import fixture

    row = fixture(32, 24, seed=18)
    cluster = CrossHolderCluster.process(row, (3, 7, 22))  # starts processes
    model, rounds, times = cluster.train(rounds=3)        # solve + update
    cluster.close()

Run the measured acceptance check with ``python3 bench_cross.py`` or
``make bench-cross``.
"""
from holders import (  # noqa: F401
    ACCEPTANCE_ERROR_LIMIT,
    ACCEPTANCE_SIZES,
    ACCEPTANCE_TIME_LIMIT_MS,
    Assessment,
    CouplingError,
    CouplingResult,
    DirectTransport,
    HolderCluster,
    LocalHolder,
    NotReadyError,
    Phase,
    ProcessHolder,
    ProcessTransport,
    RoundResult,
    ShardSpec,
    acceptance_row,
    as_transport,
    combine_local_lse,
    cross_holder_train,
    load_native,
    max_abs_error,
    max_plan_error,
    partition_specs,
    solve_global,
)

# Vocabulary aliases for callers that name the concept "distributed holder
# training" rather than "holder cluster".
DistributedHolder = LocalHolder
DistributedHolderProcess = ProcessHolder
DistributedCluster = HolderCluster
CrossHolderCluster = HolderCluster
CrossHolderTrainer = HolderCluster
GlobalCouplingTrainer = HolderCluster

__all__ = [
    "ACCEPTANCE_ERROR_LIMIT", "ACCEPTANCE_SIZES",
    "ACCEPTANCE_TIME_LIMIT_MS", "Assessment", "CouplingError",
    "CouplingResult", "DirectTransport", "HolderCluster", "LocalHolder",
    "NotReadyError", "Phase", "ProcessHolder", "ProcessTransport",
    "RoundResult", "ShardSpec", "acceptance_row", "as_transport",
    "combine_local_lse", "cross_holder_train", "load_native",
    "max_abs_error", "max_plan_error", "partition_specs", "solve_global",
    "DistributedHolder", "DistributedHolderProcess", "DistributedCluster",
    "CrossHolderCluster", "CrossHolderTrainer", "GlobalCouplingTrainer",
]
