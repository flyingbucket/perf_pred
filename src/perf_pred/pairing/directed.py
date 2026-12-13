"""The ``directed`` rule: explicit machine pairs, bench and phase matching.

Frequency is never a match key.  Every benchmark shared by both machines is
expanded over all frequency combinations and all allowed phase combinations;
the chosen frequencies travel on the ``Pair`` as floats for model modulation.

The rule emits raw data only.  Static vectors, condition encoding and probe
banks are looked up by machine in the pipeline dataset.
"""

from __future__ import annotations

import warnings

from perf_pred.data.schemas import MachineData, Pair
from perf_pred.pairing.common import _freq_key, freq_ghz, phase_combinations
from perf_pred.pairing.spec import MachinePair, PairingContext, PairingSpec


def pair_machines(
    src_md: MachineData,
    dst_md: MachineData,
    pair: MachinePair,
) -> list[Pair]:
    """All pairs for one machine pair, sorted and deterministic.

    A benchmark needs both machines.  A phase combination needs both sides to
    have that phase at the chosen frequency.
    """
    out: list[Pair] = []
    for bench in sorted(set(src_md.data) & set(dst_md.data)):
        src_freqs = src_md.data[bench]
        dst_freqs = dst_md.data[bench]
        for src_freq in sorted(src_freqs, key=_freq_key):
            for dst_freq in sorted(dst_freqs, key=_freq_key):
                phases = phase_combinations(
                    src_freqs[src_freq],
                    dst_freqs[dst_freq],
                    pair.phase_match,
                    pair.length_tol,
                )
                for src_phase, dst_phase in phases:
                    out.append(
                        Pair(
                            src_rate=src_freqs[src_freq][src_phase].rates,
                            dst_rate=dst_freqs[dst_freq][dst_phase].rates,
                            src_machine=pair.src,
                            dst_machine=pair.dst,
                            bench_name=bench,
                            src_freq_float=freq_ghz(src_freq),
                            dst_freq_float=freq_ghz(dst_freq),
                            src_phase=src_phase,
                            dst_phase=dst_phase,
                        )
                    )
    out.sort(
        key=lambda p: (
            p.bench_name,
            p.src_phase,
            p.dst_phase,
            p.src_freq_float,
            p.dst_freq_float,
        )
    )
    return out


def directed_pairs(ctx: PairingContext) -> list[Pair]:
    """Walk every configured machine pair in order; skip missing machines."""
    out: list[Pair] = []
    for pair in ctx.cfg.pairs:
        missing = [name for name in (pair.src, pair.dst) if name not in ctx.machines]
        if missing:
            warnings.warn(
                f"machine pair {pair.src!r} -> {pair.dst!r} skipped: "
                f"missing machine(s) {missing}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        out.extend(
            pair_machines(
                ctx.machines[pair.src],
                ctx.machines[pair.dst],
                pair,
            )
        )
    return out


DIRECTED_SPEC = PairingSpec(
    name="directed",
    build=directed_pairs,
    description="explicit src->dst pairs over shared benches and phases",
)
