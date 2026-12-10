"""Cross-holder global coupling training (one global match, sharded sources).

The problem is the same entropy-regularised optimal coupling as
:mod:`masslab` (see ``native.cpp:balance``): one joint coupling between all
``n`` source points and the shared ``m`` target points, with the ORIGINAL
target marginals ``b`` satisfied exactly once.

The source set is partitioned into disjoint shards, one per *holder*.  Each
holder keeps only its local source features ``x_h`` and masses ``a_h``; the
targets ``y``/``b`` are shared.  No holder and no coordinator ever sees the
complete source feature matrix or the complete cost matrix:

* each global Sinkhorn sweep, a holder evaluates its local source potentials
  from the shared target potentials and returns a target-sized local
  log-sum-exp vector (``m`` doubles);
* the coordinator combines the shard reductions into the single global target
  update and applies the shared gauge anchor;
* at convergence each holder contributes its scalar gradient contribution
  ``sum scale*d*p`` (computed from its local plan) and, only when requested,
  its local plan rows.

The recurrence, operation order and convergence rule mirror
``native.cpp:balance`` iteration for iteration, so the returned coupling,
target potentials and the momentum/scale update are identical to the
centralised :func:`masslab.evaluate` / :func:`masslab.step` trajectory well
inside the ``1e-7`` acceptance tolerance.

Two transports share the same protocol:

* :class:`LocalHolder` / :class:`HolderCluster.direct` — in-process holders
  (deterministic, no IPC, used by tests and the fast timing gate);
* :class:`ProcessHolder` / :class:`HolderCluster.process` — one persistent
  OS process per holder, started once and preloaded with its shard; all
  solve/update rounds reuse the same processes.

Arrival semantics: a cluster declares its ordered shard plan up front.  A
holder is only eligible once it has *arrived* (registered / completed its
preload handshake).  Solving or updating before every expected holder has
arrived raises :class:`NotReadyError`.  Registration (arrival) order never
changes the canonical shard order and therefore never changes the result.
"""
from __future__ import annotations

import ctypes as ct
import math
import multiprocessing as mp
import os
import subprocess
from collections import namedtuple
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Native library loading (the same build product as masslab.py)
# ---------------------------------------------------------------------------

_LIB: Optional[ct.CDLL] = None
_PTR = ct.POINTER(ct.c_double)


class CouplingError(RuntimeError):
    """The distributed coupling could not be solved or the protocol failed."""


class NotReadyError(CouplingError):
    """A solve/update was requested before every expected holder arrived."""


def load_native() -> ct.CDLL:
    """Load the shard kernels, building ``native.cpp`` on demand."""
    global _LIB
    if _LIB is not None:
        return _LIB
    candidates: List[Path] = []
    env_lib = os.environ.get("MASSLAB_LIB")
    if env_lib:
        candidates.append(Path(env_lib))
    candidates.extend([
        ROOT / "build" / "libmass.dylib",
        ROOT / "build" / "libmass.so",
        ROOT / "build" / "libmass.dll",
    ])
    lib_path = next((p for p in candidates if p.exists()), None)
    if lib_path is None:
        build_dir = ROOT / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        lib_path = build_dir / ("libmass" + (".dll" if os.name == "nt" else
                                             ".dylib" if sys_platform_is_darwin()
                                             else ".so"))
        compile_cmd = [
            os.environ.get("CXX", "c++"),
            "-O3", "-std=c++20", "-fPIC", "-shared",
            str(ROOT / "native.cpp"), "-o", str(lib_path),
        ]
        try:
            subprocess.run(compile_cmd, check=True, capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise CouplingError("could not build native shard library: %s" % exc)
    lib = ct.CDLL(str(lib_path))
    lib.holder_phase.argtypes = [
        ct.c_int, ct.c_int, _PTR, _PTR, _PTR,
        ct.c_double, ct.c_double, _PTR, _PTR, _PTR, ct.c_int,
    ]
    lib.holder_phase.restype = ct.c_int
    lib.holder_assess.argtypes = [
        ct.c_int, ct.c_int, _PTR, _PTR, _PTR, _PTR,
        ct.c_double, ct.c_double, ct.c_double, ct.c_int,
        _PTR, _PTR, _PTR, _PTR,
    ]
    lib.holder_assess.restype = ct.c_int
    _LIB = lib
    return lib


def sys_platform_is_darwin() -> bool:
    import sys
    return sys.platform == "darwin"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

#: One canonical shard: stable holder id, global source indices owned, and the
#: holder-private local features/masses (only these rows are ever shipped to
#: a holder process).  ``anchor_pos`` is the local row mapping to global source
#: index 0 (the gauge anchor used by the centralised solver).
ShardSpec = namedtuple("ShardSpec", ["hid", "indices", "x", "a", "anchor_pos"])

Phase = namedtuple("Phase", ["lse", "anchor_f"])
Assessment = namedtuple("Assessment", ["row_res", "cols", "grad"])
RoundResult = namedtuple("RoundResult", ["solution", "model", "gradient",
                                         "normalized_gradient", "round_ms"])


def partition_specs(row: Dict[str, Any],
                    sizes: Optional[Sequence[int]] = None,
                    partition: Optional[Sequence[Sequence[int]]] = None,
                    id_prefix: str = "holder-") -> List[ShardSpec]:
    """Build the ordered canonical shard plan for a record.

    Either ``sizes`` gives contiguous slices in source order (the acceptance
    scenario uses ``(3, 7, 22)``), or ``partition`` gives explicit global
    index lists per holder (which may be empty).  The first shard containing
    global index ``0`` owns the gauge anchor.
    """
    x, a = row["x"], row["a"]
    n = len(x)
    if partition is not None:
        index_groups = [list(map(int, group)) for group in partition]
        if sizes is not None:
            raise ValueError("pass either sizes or partition, not both")
    else:
        if sizes is None:
            sizes = (n,)
        sizes = tuple(int(s) for s in sizes)
        if any(s < 0 for s in sizes) or sum(sizes) != n:
            raise ValueError("sizes must be non-negative and sum to %d" % n)
        index_groups = []
        off = 0
        for size in sizes:
            index_groups.append(list(range(off, off + size)))
            off += size
    seen = []
    for group in index_groups:
        for idx in group:
            if idx < 0 or idx >= n:
                raise ValueError("source index out of range: %r" % idx)
            if idx in seen:
                raise ValueError("source %d assigned to two holders" % idx)
            seen.append(idx)
    if len(seen) != n:
        missing = [i for i in range(n) if i not in set(seen)]
        raise ValueError("partition omits source indices %r" % missing[:10])
    specs: List[ShardSpec] = []
    for h, indices in enumerate(index_groups):
        local_x = [x[i] for i in indices]
        local_a = [float(a[i]) for i in indices]
        anchor_pos = indices.index(0) if 0 in indices else -1
        specs.append(ShardSpec("%s%d" % (id_prefix, h), indices,
                              local_x, local_a, anchor_pos))
    if not any(s.anchor_pos >= 0 for s in specs):
        raise ValueError("partition must contain global source index 0")
    return specs


# ---------------------------------------------------------------------------
# In-process holder (the protocol worker logic; reused inside processes)
# ---------------------------------------------------------------------------

class LocalHolder:
    """A holder living in the current process.

    Holds only its local source points/masses plus the shared targets.  The
    local squared-distance matrix is derived once at preload and never leaves
    the holder.
    """

    def __init__(self, hid: str, x: Sequence[Sequence[float]],
                 a: Sequence[float], y: Sequence[Sequence[float]],
                 b: Sequence[float], epsilon: float,
                 indices: Optional[Sequence[int]] = None,
                 anchor_pos: int = -1, lib: Optional[ct.CDLL] = None):
        self.hid = hid
        self.x = [list(map(float, row)) for row in x]
        self.a = [float(v) for v in a]
        self.y = [list(map(float, row)) for row in y]
        self.b = [float(v) for v in b]
        self.epsilon = float(epsilon)
        self.indices = list(range(len(self.x))) if indices is None else list(indices)
        self.anchor_pos = int(anchor_pos)
        self.n = len(self.x)
        self.m = len(self.y)
        if len(self.a) != self.n:
            raise ValueError("holder %s: mass/source shape mismatch" % hid)
        if self.m == 0 or any(len(row) != len(self.y[0]) if self.y else True
                              for row in self.x + self.y):
            raise ValueError("holder %s: embedding shape mismatch" % hid)
        if self.anchor_pos >= 0 and not (0 <= self.anchor_pos < self.n):
            raise ValueError("holder %s: bad anchor position" % hid)
        self._lib = lib or load_native()
        # Local unscaled squared distances, same expression/order as
        # masslab.distances (math.fsum per row).
        self.d = [[math.fsum((u - v) ** 2 for u, v in zip(xi, yj))
                   for yj in self.y] for xi in self.x]
        self._d_arr = (ct.c_double * max(1, self.n * self.m))(
            *(v for row in self.d for v in row)) if self.n else \
            (ct.c_double * 0)()
        self._a_arr = (ct.c_double * max(1, self.n))(*self.a) if self.n else \
            (ct.c_double * 0)()
        self._g_arr = (ct.c_double * self.m)()
        self._f_arr = (ct.c_double * max(1, self.n))()
        self._lse_arr = (ct.c_double * self.m)()
        self._p_arr = (ct.c_double * max(1, self.n * self.m))()
        self._cols_arr = (ct.c_double * self.m)()

    # -- protocol steps ----------------------------------------------------
    def kickoff(self, g: Sequence[float], scale: float) -> Phase:
        return self.phase(g, scale)

    def phase(self, g: Sequence[float], scale: float) -> Phase:
        if len(g) != self.m:
            raise CouplingError("holder %s: target potential width mismatch" % self.hid)
        self._g_arr[:] = [float(v) for v in g]
        anchor = ct.c_double(0.0)
        anchor_arg = ct.byref(anchor) if self.anchor_pos >= 0 else None
        rc = self._lib.holder_phase(
            self.n, self.m, self._d_arr, self._a_arr, self._g_arr,
            self.epsilon, float(scale), self._f_arr, self._lse_arr,
            anchor_arg, self.anchor_pos)
        if rc < 0:
            raise CouplingError("holder %s: phase kernel failed (%d)" % (self.hid, rc))
        return Phase(lse=[self._lse_arr[j] for j in range(self.m)],
                     anchor_f=anchor.value if self.anchor_pos >= 0 else None)

    def assess(self, g_shift: Sequence[float], shift: float,
               scale: float) -> Assessment:
        """Build this shard's plan for the converged/current sweep and
        aggregate the local residual, target columns and gradient."""
        if len(g_shift) != self.m:
            raise CouplingError("holder %s: target potential width mismatch" % self.hid)
        self._g_arr[:] = [float(v) for v in g_shift]
        row_res = ct.c_double(0.0)
        grad_native = ct.c_double(0.0)
        rc = self._lib.holder_assess(
            self.n, self.m, self._d_arr, self._a_arr, self._f_arr,
            self._g_arr, float(shift), self.epsilon, float(scale), 1,
            self._p_arr, self._cols_arr, ct.byref(row_res), ct.byref(grad_native))
        if rc < 0:
            raise CouplingError("holder %s: assess kernel failed (%d)" % (self.hid, rc))
        cols = [self._cols_arr[j] for j in range(self.m)]
        # The kernel accumulates sum(scale*d*p) in the same row-major edge
        # order as masslab.evaluate; double accumulation differs from its
        # exact math.fsum only at ~1e-16 relative, far inside the 1e-7 gate.
        return Assessment(row_res=row_res.value, cols=cols, grad=grad_native.value)

    def tick(self, g_shift: Sequence[float], shift: float,
             scale: float) -> Tuple[Assessment, Phase]:
        """Fused one-round-trip step: assess sweep k with the retained f_k,
        then compute phase A/B for sweep k+1 (which overwrites f).  The plan
        of sweep k stays in ``_p_arr`` until the next assess."""
        assessment = self.assess(g_shift, shift, scale)
        nxt = self.phase(g_shift, scale)
        return assessment, nxt

    def fetch_plan(self) -> List[List[float]]:
        """Return the plan rows written by the most recent assess."""
        m = self.m
        flat = list(self._p_arr)
        return [flat[i * m:(i + 1) * m] for i in range(self.n)]

    def close(self) -> None:  # pragma: no cover - nothing to release in-process
        return None


# ---------------------------------------------------------------------------
# Persistent OS-process holder
# ---------------------------------------------------------------------------

def _holder_worker(conn: Any, spec: ShardSpec, y: Sequence[Sequence[float]],
                   b: Sequence[float], epsilon: float,
                   lib_path: Optional[str]) -> None:
    """Child process entry: preload one shard, then serve protocol messages."""
    holder: Optional[LocalHolder] = None
    try:
        lib = ct.CDLL(lib_path) if lib_path else load_native()
        holder = LocalHolder(spec.hid, spec.x, spec.a, y, b, epsilon,
                             indices=spec.indices, anchor_pos=spec.anchor_pos,
                             lib=lib)
        conn.send(("ready", spec.hid))
        while True:
            message = conn.recv()
            kind = message[0]
            if kind == "stop":
                break
            if kind == "kickoff":
                _, g, scale = message
                phase = holder.kickoff(g, scale)
                conn.send(("phase", phase.lse, phase.anchor_f))
            elif kind == "tick":
                _, g_shift, shift, scale = message
                assessment, nxt = holder.tick(g_shift, shift, scale)
                conn.send(("tick", assessment.row_res, assessment.cols,
                           assessment.grad, nxt.lse, nxt.anchor_f))
            elif kind == "plan":
                conn.send(("plan", holder.fetch_plan()))
            else:
                conn.send(("error", "unknown holder command %r" % (kind,)))
    except Exception as exc:  # report any failure to the coordinator
        try:
            conn.send(("error", "%s: %s" % (type(exc).__name__, exc)))
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


class ProcessHolder:
    """Client proxy for one long-lived holder process with a private shard."""

    def __init__(self, spec: ShardSpec, y: Sequence[Sequence[float]],
                 b: Sequence[float], epsilon: float,
                 lib_path: Optional[str] = None, ready_timeout: float = 60.0):
        self.hid = spec.hid
        self.spec = spec
        self.indices = list(spec.indices)
        self.n = len(spec.indices)
        self._y = y
        self._b = b
        self._epsilon = epsilon
        self._lib_path = lib_path or os.environ.get("MASSLAB_LIB")
        self._ready_timeout = ready_timeout
        self._proc: Optional[mp.Process] = None
        self._conn: Any = None
        self.started = False

    def start(self) -> "ProcessHolder":
        ctx = mp.get_context()
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        self._proc = ctx.Process(
            target=_holder_worker,
            args=(child_conn, self.spec, self._y, self._b, self._epsilon,
                  self._lib_path),
            name="holder-%s" % self.hid, daemon=True)
        self._proc.start()
        child_conn.close()
        self._conn = parent_conn
        message = self._recv()
        if not (isinstance(message, tuple) and message[0] == "ready"
                and message[1] == self.hid):
            raise CouplingError("holder %s failed preload handshake: %r"
                                % (self.hid, message))
        self.started = True
        return self

    def _send(self, payload: Any) -> None:
        self._conn.send(payload)

    def _recv(self) -> Any:
        if not self._conn.poll(self._ready_timeout):
            raise CouplingError("holder %s timed out waiting for reply" % self.hid)
        message = self._conn.recv()
        if isinstance(message, tuple) and message and message[0] == "error":
            raise CouplingError("holder %s: %s" % (self.hid, message[1]))
        return message

    # Split send/recv so the coordinator can fan out to every holder first
    # and then collect replies (wall time per sweep is one RTT, not H).
    def send_kickoff(self, g: Sequence[float], scale: float) -> None:
        self._send(("kickoff", [float(v) for v in g], float(scale)))

    def recv_phase(self) -> Phase:
        _, lse, anchor_f = self._recv()
        return Phase(lse=lse, anchor_f=anchor_f)

    def send_tick(self, g_shift: Sequence[float], shift: float,
                  scale: float) -> None:
        self._send(("tick", [float(v) for v in g_shift], float(shift),
                    float(scale)))

    def recv_tick(self) -> Tuple[Assessment, Phase]:
        message = self._recv()
        _, row_res, cols, grad, lse, anchor_f = message
        return Assessment(row_res=row_res, cols=cols, grad=grad), \
            Phase(lse=lse, anchor_f=anchor_f)

    def send_plan(self) -> None:
        self._send(("plan",))

    def recv_plan(self) -> List[List[float]]:
        _, plan = self._recv()
        return plan

    def kickoff(self, g: Sequence[float], scale: float) -> Phase:
        self.send_kickoff(g, scale)
        return self.recv_phase()

    def tick(self, g_shift: Sequence[float], shift: float,
             scale: float) -> Tuple[Assessment, Phase]:
        self.send_tick(g_shift, shift, scale)
        return self.recv_tick()

    def fetch_plan(self) -> List[List[float]]:
        self.send_plan()
        return self.recv_plan()

    def close(self) -> None:
        proc, conn = self._proc, self._conn
        if conn is not None:
            try:
                conn.send(("stop",))
            except Exception:
                pass
        if proc is not None:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self._proc = None
        self._conn = None
        self.started = False

    def __enter__(self) -> "ProcessHolder":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Global coupling coordinator
# ---------------------------------------------------------------------------

class CouplingResult(namedtuple("CouplingResult",
                                ["plan", "target_potential", "columns",
                                 "residual", "iterations", "converged",
                                 "gradient", "scale"])):
    __slots__ = ()


def combine_local_lse(vectors: Sequence[Sequence[float]], m: int) -> List[float]:
    """Global column log-sum-exp from per-shard log-LSE vectors.

    Empty shards report ``-inf`` and are skipped.  The stable two-level
    reduction is mathematically the global LSE and differs from a single
    global pass only by rounding.
    """
    combined: List[float] = []
    for j in range(m):
        values = [vec[j] for vec in vectors if math.isfinite(vec[j])]
        if not values:
            raise CouplingError("target %d has no source mass" % j)
        peak = max(values)
        combined.append(peak + math.log(math.fsum(math.exp(v - peak) for v in values)))
    return combined


class DirectTransport:
    """Fan-out over in-process :class:`LocalHolder` endpoints."""

    def __init__(self, holders: Sequence[Any]):
        self.holders = list(holders)
        self.indices = [list(h.indices) for h in self.holders]
        self.ns = [h.n for h in self.holders]

    def kickoff(self, g: Sequence[float], scale: float) -> List[Phase]:
        return [h.kickoff(g, scale) for h in self.holders]

    def tick(self, g_shift: Sequence[float], shift: float,
             scale: float) -> List[Tuple[Assessment, Phase]]:
        return [h.tick(g_shift, shift, scale) for h in self.holders]

    def plans(self) -> List[List[List[float]]]:
        return [h.fetch_plan() for h in self.holders]


class ProcessTransport:
    """Fan-out over persistent :class:`ProcessHolder` proxies.

    All commands are written before any reply is read so the holder processes
    work concurrently; each sweep costs one synchronisation round rather than
    one round per holder.
    """

    def __init__(self, holders: Sequence[ProcessHolder]):
        self.holders = list(holders)
        self.indices = [list(h.indices) for h in self.holders]
        self.ns = [h.n for h in self.holders]

    def kickoff(self, g: Sequence[float], scale: float) -> List[Phase]:
        for h in self.holders:
            h.send_kickoff(g, scale)
        return [h.recv_phase() for h in self.holders]

    def tick(self, g_shift: Sequence[float], shift: float,
             scale: float) -> List[Tuple[Assessment, Phase]]:
        for h in self.holders:
            h.send_tick(g_shift, shift, scale)
        return [h.recv_tick() for h in self.holders]

    def plans(self) -> List[List[List[float]]]:
        for h in self.holders:
            h.send_plan()
        return [h.recv_plan() for h in self.holders]


def as_transport(endpoints: Sequence[Any]) -> Any:
    if isinstance(endpoints, (DirectTransport, ProcessTransport)):
        return endpoints
    if endpoints and isinstance(endpoints[0], ProcessHolder):
        return ProcessTransport(endpoints)
    return DirectTransport(endpoints)


def solve_global(endpoints: Sequence[Any], b: Sequence[float], epsilon: float,
                 scale: float = 1.0, tol: float = 1e-10,
                 limit: int = 2000, want_plan: bool = True) -> CouplingResult:
    """Run the single global coupling over all holder shards.

    ``endpoints`` follow the canonical shard plan order and implement the
    holder protocol (or is a :class:`DirectTransport` /
    :class:`ProcessTransport`).  The coordinator only exchanges target-sized
    reductions, scalar contributions and (at convergence) local plan rows;
    it never receives the complete source features or complete cost matrix.
    """
    transport = as_transport(endpoints)
    holders = transport.holders
    if not holders:
        raise ValueError("at least one holder is required")
    m = len(b)
    if m < 1:
        raise ValueError("at least one target is required")
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid iteration limit")
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("invalid tolerance")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("cost scale must be positive finite")
    eps = float(epsilon)

    g0 = [0.0] * m
    phases = transport.kickoff(g0, scale)
    anchors = [p.anchor_f for p in phases if p.anchor_f is not None]
    if len(anchors) != 1:
        raise CouplingError("expected exactly one gauge-anchor holder, got %d"
                            % len(anchors))
    anchor_f = anchors[0]
    lse_vecs = [p.lse for p in phases]
    residual = math.inf
    assessments: List[Assessment] = []

    for it in range(1, limit + 1):
        global_lse = combine_local_lse(lse_vecs, m)
        # Centralised update: g_raw = eps*(log b - LSE_col(f)).
        g_raw = [eps * (math.log(b[j]) - global_lse[j]) for j in range(m)]
        # Gauge convention identical to native.cpp: shift = f[global source 0],
        # f <- f - shift (inside the assess kernel), g <- g_raw + shift.
        shift = anchor_f
        g_shift = [value + shift for value in g_raw]

        replies = transport.tick(g_shift, shift, scale)
        assessments = [reply[0] for reply in replies]
        next_phases = [reply[1] for reply in replies]

        row_residual = max(a.row_res for a in assessments)
        columns = [math.fsum(a.cols[j] for a in assessments) for j in range(m)]
        col_residual = max(abs(columns[j] - b[j]) for j in range(m))
        residual = max(row_residual, col_residual)

        if residual <= tol:
            plan: Optional[List[Optional[List[float]]]] = None
            if want_plan:
                local_plans = transport.plans()
                total_n = sum(transport.ns)
                plan = [None] * total_n
                for ep_indices, local_plan in zip(transport.indices, local_plans):
                    for local_row, global_idx in enumerate(ep_indices):
                        plan[global_idx] = local_plan[local_row]
                if any(row is None for row in plan):
                    raise CouplingError("failed to assemble complete global plan")
            gradient = math.fsum(a.grad for a in assessments)
            return CouplingResult(
                plan=plan if want_plan else None,
                target_potential=g_shift,
                columns=columns,
                residual=residual,
                iterations=it,
                converged=True,
                gradient=gradient,
                scale=scale)

        lse_vecs = [p.lse for p in next_phases]
        next_anchors = [p.anchor_f for p in next_phases if p.anchor_f is not None]
        if len(next_anchors) != 1:
            raise CouplingError("gauge anchor disappeared at iteration %d" % it)
        anchor_f = next_anchors[0]

    return CouplingResult(plan=None, target_potential=None, columns=None,
                          residual=residual, iterations=limit, converged=False,
                          gradient=math.fsum(a.grad for a in assessments),
                          scale=scale)


# ---------------------------------------------------------------------------
# Cluster: canonical plan + arrival/quorum + training loop
# ---------------------------------------------------------------------------

class HolderCluster:
    """A set of holders bound to one source record and a shared target set.

    Build with :meth:`direct` or :meth:`process`.  The ordered ``specs`` are
    the canonical partition; endpoints are registered via :meth:`arrive` and
    the cluster only solves/updates once every expected holder has arrived.
    """

    def __init__(self, row: Dict[str, Any],
                 sizes: Optional[Sequence[int]] = (3, 7, 22),
                 partition: Optional[Sequence[Sequence[int]]] = None,
                 rate: float = 0.01, momentum: float = 0.8,
                 tol: float = 1e-10, limit: int = 2000):
        self.row = row
        self.y = row["y"]
        self.b = [float(v) for v in row["b"]]
        self.epsilon = float(row["epsilon"])
        self.rate = float(rate)
        self.momentum = float(momentum)
        self.tol = float(tol)
        self.limit = int(limit)
        # A caller-supplied explicit partition takes precedence over sizes;
        # the classmethod default sizes must not be forwarded alongside it.
        effective_sizes = None if partition is not None else sizes
        self.specs: List[ShardSpec] = partition_specs(
            row, effective_sizes, partition)
        self.expected_ids: List[str] = [spec.hid for spec in self.specs]
        self.mass = math.fsum(float(v) for spec in self.specs for v in spec.a)
        self._endpoints: Dict[str, Any] = {}
        self._closed = False

    # -- construction backends --------------------------------------------
    @classmethod
    def direct(cls, row: Dict[str, Any], sizes: Optional[Sequence[int]] = (3, 7, 22),
               partition: Optional[Sequence[Sequence[int]]] = None,
               arrival_order: Optional[Sequence[int]] = None,
               **kwargs: Any) -> "HolderCluster":
        """Create an in-process cluster; holders are constructed and arrived
        in ``arrival_order`` (default: canonical spec order)."""
        cluster = cls(row, sizes=sizes, partition=partition, **kwargs)
        order = list(range(len(cluster.specs))) if arrival_order is None \
            else list(arrival_order)
        if sorted(order) != list(range(len(cluster.specs))):
            raise ValueError("arrival_order must be a permutation of holder ranks")
        for rank in order:
            spec = cluster.specs[rank]
            endpoint = LocalHolder(spec.hid, spec.x, spec.a, cluster.y,
                                   cluster.b, cluster.epsilon,
                                   indices=spec.indices,
                                   anchor_pos=spec.anchor_pos)
            cluster.arrive(endpoint)
        return cluster

    @classmethod
    def process(cls, row: Dict[str, Any], sizes: Optional[Sequence[int]] = (3, 7, 22),
                 partition: Optional[Sequence[Sequence[int]]] = None,
                 arrival_order: Optional[Sequence[int]] = None,
                 **kwargs: Any) -> "HolderCluster":
        """Start one persistent OS process per holder and preload each shard.

        All processes are up and have completed their preload handshake when
        this returns, so benchmark timing can start immediately afterwards.
        """
        cluster = cls(row, sizes=sizes, partition=partition, **kwargs)
        order = list(range(len(cluster.specs))) if arrival_order is None \
            else list(arrival_order)
        if sorted(order) != list(range(len(cluster.specs))):
            raise ValueError("arrival_order must be a permutation of holder ranks")
        started: List[ProcessHolder] = []
        try:
            for rank in order:
                spec = cluster.specs[rank]
                endpoint = ProcessHolder(spec, cluster.y, cluster.b,
                                         cluster.epsilon)
                endpoint.start()
                started.append(endpoint)
                cluster.arrive(endpoint)
        except BaseException:
            for endpoint in started:
                endpoint.close()
            raise
        return cluster

    # -- arrival / eligibility --------------------------------------------
    def arrive(self, endpoint: Any) -> None:
        hid = endpoint.hid
        if hid not in self.expected_ids:
            raise ValueError("unknown holder id %r" % hid)
        if hid in self._endpoints:
            raise ValueError("holder %r already arrived" % hid)
        self._endpoints[hid] = endpoint

    @property
    def arrived_ids(self) -> List[str]:
        return [hid for hid in self.expected_ids if hid in self._endpoints]

    @property
    def missing_ids(self) -> List[str]:
        return [hid for hid in self.expected_ids if hid not in self._endpoints]

    @property
    def ready(self) -> bool:
        return not self.missing_ids

    def _ordered_endpoints(self) -> List[Any]:
        if not self.ready:
            raise NotReadyError(
                "cannot solve: holders not arrived: %s" % self.missing_ids)
        return [self._endpoints[spec.hid] for spec in self.specs]

    # -- solving / training -------------------------------------------------
    def solve(self, theta: float = 0.0, scale: Optional[float] = None,
               want_plan: bool = True) -> CouplingResult:
        if scale is None:
            scale = math.exp(float(theta))
        result = solve_global(self._ordered_endpoints(), self.b, self.epsilon,
                             scale=scale, tol=self.tol, limit=self.limit,
                             want_plan=want_plan)
        if not result.converged:
            raise CouplingError("global coupling did not converge "
                                "(residual=%r)" % result.residual)
        return result

    def train_round(self, model: Dict[str, float],
                    want_plan: bool = True) -> RoundResult:
        """One solve at ``model["theta"]`` followed by the exact
        masslab.step momentum/scale update (rate 0.01, momentum 0.8)."""
        result = self.solve(model["theta"], want_plan=want_plan)
        normalized = result.gradient / self.mass
        velocity = self.momentum * float(model["velocity"]) + normalized
        theta = float(model["theta"]) - self.rate * velocity
        if not (math.isfinite(velocity) and math.isfinite(theta)):
            raise CouplingError("non-finite update")
        new_model = dict(theta=theta, velocity=velocity,
                         iteration=int(model.get("iteration", 0)) + 1)
        return RoundResult(solution=result, model=new_model,
                           gradient=result.gradient,
                           normalized_gradient=normalized, round_ms=0.0)

    def train(self, model: Optional[Dict[str, float]] = None,
              rounds: int = 3, want_plan: bool = True
              ) -> Tuple[Dict[str, float], List[RoundResult], List[float]]:
        """Run ``rounds`` continuous solve+update steps.

        Returns ``(final_model, round_results, round_times_ms)``.  The wall
        time of each round is measured around solve+update only; process
        startup and one-time preload happen at cluster construction.
        """
        import time
        if model is None:
            model = dict(theta=0.0, velocity=0.0, iteration=0)
        model = dict(model)
        results: List[RoundResult] = []
        times_ms: List[float] = []
        for _ in range(int(rounds)):
            t0 = time.perf_counter_ns()
            round_result = self.train_round(model, want_plan=want_plan)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            times_ms.append(elapsed_ms)
            results.append(round_result._replace(round_ms=elapsed_ms))
            model = round_result.model
        return model, results, times_ms

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for endpoint in self._endpoints.values():
            close = getattr(endpoint, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> "HolderCluster":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Acceptance scenario helper (exact fixed parameters from the task)
# ---------------------------------------------------------------------------

def acceptance_row(seed: int = 18, n: int = 32, m: int = 24,
                   dim: int = 2) -> Dict[str, Any]:
    """The mandated fixture: seed 18, 32 sources, 24 targets, 2-D.

    Uses :func:`masslab.fixture` so the data is byte-identical to the
    centralised reference used by the acceptance checks.
    """
    from masslab import fixture
    if dim != 2:
        raise ValueError("the acceptance scenario is two-dimensional")
    return fixture(n=n, m=m, seed=seed)


ACCEPTANCE_SIZES: Tuple[int, ...] = (3, 7, 22)
ACCEPTANCE_TIME_LIMIT_MS = 7.09
ACCEPTANCE_ERROR_LIMIT = 1e-7


def max_plan_error(actual: Optional[Sequence[Sequence[float]]],
                   expected: Sequence[Sequence[float]]) -> float:
    if actual is None:
        return math.inf
    return max(abs(actual[i][j] - expected[i][j])
               for i in range(len(expected)) for j in range(len(expected[0])))


def max_abs_error(actual: Sequence[float], expected: Sequence[float]) -> float:
    return max(abs(a - b) for a, b in zip(actual, expected))


def cross_holder_train(row: Optional[Dict[str, Any]] = None,
                      sizes: Sequence[int] = ACCEPTANCE_SIZES, *,
                      seed: int = 18, rounds: int = 3,
                      backend: str = "process",
                      rate: float = 0.01, momentum: float = 0.8,
                      arrival_order: Optional[Sequence[int]] = None,
                      want_plan: bool = True) -> Dict[str, Any]:
    """One-call entry point for cross-holder global coupling training.

    Builds the canonical shard cluster (persistent processes by default,
    started and preloaded before the timed work), runs ``rounds`` continuous
    solve+update steps from the initial model, and returns the final model,
    per-round :class:`RoundResult` objects and per-round wall times.  The
    caller owns the returned cluster only through this function; the cluster
    is always closed.  Use :class:`HolderCluster` directly when the cluster
    must stay alive across externally timed rounds.
    """
    if row is None:
        row = acceptance_row(seed=seed)
    factory = HolderCluster.process if backend == "process" else HolderCluster.direct
    cluster = factory(row, sizes, arrival_order=arrival_order,
                      rate=rate, momentum=momentum)
    try:
        model, results, round_times_ms = cluster.train(
            dict(theta=0.0, velocity=0.0, iteration=0),
            rounds=rounds, want_plan=want_plan)
        return dict(model=model, rounds=results, round_times_ms=round_times_ms,
                    sizes=list(sizes), backend=backend)
    finally:
        cluster.close()
