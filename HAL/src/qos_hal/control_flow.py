"""
Control-flow operations a backend Target can carry.

A real IBM Target lists dynamic-circuit control flow (if_else, ...) as
*global* operations registered by class, not as gates with per-qubit
properties. They cannot be passed as basis_gates= names (the basis
translator has no equivalence-library entry for them), which is why the
gate filter drops them from Topology.basis_gates. They can, however, be
carried by a Target, and omitting them changes how the transpiler behaves
(measured in the T1 experiment: the reconstructed Target only matched the
native one once they were present). So the daemon reports their names in
Topology.control_flow_operations and the client re-registers them by class
when it rebuilds the Target.

One table is the single source of truth for both directions: the backend
side uses the names to recognise them, the client side uses the classes to
instantiate them.
"""

from __future__ import annotations

from qiskit.circuit import (
    BoxOp,
    BreakLoopOp,
    ContinueLoopOp,
    ForLoopOp,
    IfElseOp,
    SwitchCaseOp,
    WhileLoopOp,
)

CONTROL_FLOW_CLASSES: dict[str, type] = {
    "box": BoxOp,
    "break": BreakLoopOp,
    "continue": ContinueLoopOp,
    "for_loop": ForLoopOp,
    "if_else": IfElseOp,
    "switch_case": SwitchCaseOp,
    "while_loop": WhileLoopOp,
}
