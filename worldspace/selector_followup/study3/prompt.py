"""Pure prompt construction for the prospective NAS information-context ablation."""

import json
from collections.abc import Iterable
from typing import TypeAlias

Genotype: TypeAlias = tuple[str, ...]
OPS = ("none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3")
_OP_CODE = {op: str(i) for i, op in enumerate(OPS)}

# Byte-identical to the frozen Study 2 NAS templates. Fixtures verify this.
SYSTEM = """You edit discrete convolutional cells.

A cell is a directed acyclic graph with 4 nodes and 6 edges.
Edge order is fixed and must not be reordered:
1. node 1 from node 0
2. node 2 from node 0
3. node 2 from node 1
4. node 3 from node 0
5. node 3 from node 1
6. node 3 from node 2

Each edge uses exactly one operation from this closed list:
- none
- skip_connect
- nor_conv_1x1
- nor_conv_3x3
- avg_pool_3x3

Return only one JSON object of this shape:
{"ops":["op","op","op","op","op","op"]}

Replace each placeholder op with one name from the list. No other keys.
No commentary, no markdown, no extra fields.
"""

BASE_USER = """Parent cell as a JSON object with six operations in the edge order above:
{parent_json}

Propose a neighboring cell: change one or more operations. Returning the parent unchanged is not useful. Return the ops JSON object only.
"""

EXPLICIT_GOAL = """Search objective:
The search maximizes the sum of CIFAR-10 validation accuracies of the archive elites. Cells group architectures by parameter count and FLOPs on a logarithmic grid. An architecture can contribute by filling an empty cell or by exceeding the accuracy of the current elite in its cell.
"""

HISTORY_HEADER = """Architectures already evaluated in this run (six-digit IDs in the edge order above):
0=none, 1=skip_connect, 2=nor_conv_1x1, 3=nor_conv_3x3, 4=avg_pool_3x3.
"""


def canonical_id(ops: Genotype) -> str:
    """Encode the ordered six-edge genotype without merging graph equivalents."""
    if len(ops) != 6 or any(not isinstance(op, str) or op not in _OP_CODE for op in ops):
        raise ValueError("expected six operations from the NAS-Bench-201 vocabulary")
    return "".join(_OP_CODE[op] for op in ops)


def render_user(
    parent: Genotype,
    prior_evaluations: Iterable[Genotype],
    *,
    goal: bool,
    history: bool,
) -> str:
    """Render a prompt from prior evaluations on this arm only."""
    canonical_id(parent)
    parent_json = json.dumps({"ops": parent}, separators=(",", ":"), sort_keys=True)
    text = BASE_USER.replace("{parent_json}", parent_json)
    if goal:
        text += "\n" + EXPLICIT_GOAL
    if history:
        ids = sorted({canonical_id(ops) for ops in prior_evaluations})
        text += "\n" + HISTORY_HEADER + json.dumps(ids, separators=(",", ":")) + "\n"
    return text
