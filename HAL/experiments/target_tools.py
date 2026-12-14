"""
Diagnostic helpers for comparing Targets (used by the T1 experiment).

target_discrepancy answers 'do these two Targets actually carry the same
numbers?' directly, without running a transpile. add_native_timing builds
the oracle for 'what would gate durations buy?': it copies durations and
dt from the native Target onto a reconstructed one. Harness-only; nothing
in the qos_hal package uses either.
"""

from __future__ import annotations

import copy

from qiskit.transpiler import InstructionProperties, Target

_EPS = 1e-12


def _error(props) -> float | None:
    return props.error if props is not None else None


def _duration(props) -> float | None:
    return props.duration if props is not None else None


def target_discrepancy(a: Target, b: Target) -> dict:
    """Compare per-(operation, qubits) error values of two Targets.

    Only operations present in both are compared; operations present in
    one are listed. For a pair that both Targets carry, 'differs' counts
    a numeric difference above 1e-12 or one side having a value while the
    other has None.
    """
    ops_a, ops_b = set(a.operation_names), set(b.operation_names)
    by_operation = {}
    compared = differs = one_sided = only_a = only_b = 0
    duration_differs = 0
    abs_diffs: list[float] = []

    for name in sorted(ops_a & ops_b):
        pa, pb = a[name], b[name]
        only_a += len(set(pa) - set(pb))
        only_b += len(set(pb) - set(pa))
        op_compared = op_differs = 0
        op_max = 0.0
        for qargs in set(pa) & set(pb):
            ea, eb = _error(pa[qargs]), _error(pb[qargs])
            op_compared += 1
            da, db = _duration(pa[qargs]), _duration(pb[qargs])
            if (da is None) != (db is None) or (da is not None and abs(da - db) > _EPS):
                duration_differs += 1
            if ea is None and eb is None:
                continue
            if ea is None or eb is None:
                op_differs += 1
                one_sided += 1
                continue
            d = abs(ea - eb)
            abs_diffs.append(d)
            if d > _EPS:
                op_differs += 1
                op_max = max(op_max, d)
        compared += op_compared
        differs += op_differs
        by_operation[name] = {"compared": op_compared, "differs": op_differs, "max_abs_diff": op_max}

    return {
        "operations_only_in_first": sorted(ops_a - ops_b),
        "operations_only_in_second": sorted(ops_b - ops_a),
        "pairs_compared": compared,
        "pairs_with_different_error": differs,
        "pairs_where_one_side_has_no_value": one_sided,
        "pairs_with_different_duration": duration_differs,
        "pairs_only_in_first": only_a,
        "pairs_only_in_second": only_b,
        "max_abs_error_diff": max(abs_diffs) if abs_diffs else 0.0,
        "mean_abs_error_diff": sum(abs_diffs) / len(abs_diffs) if abs_diffs else 0.0,
        "by_operation": by_operation,
    }


def duration_coverage(target: Target) -> dict:
    """How many (operation, qubits) pairs carry a duration."""
    pairs = with_duration = 0
    for name in target.operation_names:
        for props in target[name].values():
            pairs += 1
            if props is not None and props.duration is not None:
                with_duration += 1
    return {"pairs": pairs, "with_duration": with_duration, "dt": target.dt}


def add_native_timing(target: Target, native: Target) -> Target:
    """Copy of `target` with durations (and dt) taken from `native`.

    Errors are left exactly as they were. Only pairs that `native` also
    carries a duration for are touched.
    """
    out = copy.deepcopy(target)
    for name in list(out.operation_names):
        if name not in native.operation_names:
            continue
        native_props = native[name]
        for qargs, props in list(out[name].items()):
            n = native_props.get(qargs)
            if n is None or n.duration is None:
                continue
            out.update_instruction_properties(
                name, qargs, InstructionProperties(duration=n.duration, error=_error(props))
            )
    out.dt = native.dt
    return out


def add_native_only_operations(target: Target, native: Target, only_global: bool) -> tuple[Target, list[str], list[tuple[str, str]]]:
    """Copy of `target` with the operations that only `native` carries.

    only_global=True adds just the global operations registered by class
    (control flow: if_else, while_loop, ...). only_global=False adds every
    native-only operation, including vendor-specific ones with per-qubit
    properties. Returns (new target, names added, (name, reason) failures).
    """
    out = copy.deepcopy(target)
    added: list[str] = []
    failed: list[tuple[str, str]] = []
    for name in sorted(set(native.operation_names) - set(out.operation_names)):
        op = native.operation_from_name(name)
        is_global = isinstance(op, type)
        if only_global and not is_global:
            continue
        try:
            if is_global:
                out.add_instruction(op, None, name=name)
            else:
                out.add_instruction(op, {q: copy.deepcopy(p) for q, p in native[name].items()}, name=name)
            added.append(name)
        except Exception as e:
            failed.append((name, f"{type(e).__name__}: {e}"[:120]))
    return out, added, failed
