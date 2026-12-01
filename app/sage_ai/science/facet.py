from __future__ import annotations

from typing import Any


def final_facet_record(
    source_miller: list[int] | tuple[int, int, int] | None,
    *,
    relaxed: bool,
) -> dict[str, Any]:
    """Record what is known without pretending that a facet was reclassified.

    A substitution does not change the slab lattice vectors by itself, so the
    source Miller index is retained as the working facet. A relaxed or
    reconstructed surface still needs a later, explicit verification rule.
    """
    return {
        "miller": list(source_miller) if source_miller is not None else None,
        "basis": "source_slab_miller_index",
        "status": "working_assignment",
        "substitution_assumption": "facet_preserved_before_reconstruction",
        "relaxation_performed": bool(relaxed),
        "requires_post_relaxation_check": True,
    }
