import numpy as np
from ase.build import fcc111

from ocp_app.core.structure_engineering import (
    build_substitution_candidate_at_index,
    enumerate_substitution_candidates,
    radius_guided_substitution_initialization,
)


def _mean_first_shell(meta):
    return (
        float(meta["mean_first_shell_distance_before_A"]),
        float(meta["mean_first_shell_distance_after_A"]),
    )


def test_smaller_dopant_contracts_local_first_shell():
    slab = fcc111("Ag", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
    target = max(range(len(slab)), key=lambda i: slab.positions[i, 2])
    child, meta = radius_guided_substitution_initialization(
        slab,
        target_index=target,
        host="Ag",
        dopant="Cu",
        strength=0.50,
        shells=2,
    )
    before, after = _mean_first_shell(meta)
    assert child[target].symbol == "Cu"
    assert np.allclose(child.positions[target], slab.positions[target])
    assert after < before
    assert meta["n_moved_atoms"] > 0


def test_larger_dopant_expands_local_first_shell():
    slab = fcc111("Cu", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
    target = max(range(len(slab)), key=lambda i: slab.positions[i, 2])
    child, meta = radius_guided_substitution_initialization(
        slab,
        target_index=target,
        host="Cu",
        dopant="Ag",
        strength=0.50,
        shells=2,
    )
    before, after = _mean_first_shell(meta)
    assert child[target].symbol == "Ag"
    assert after > before


def test_displacement_is_bounded():
    slab = fcc111("Cu", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
    target = max(range(len(slab)), key=lambda i: slab.positions[i, 2])
    _, meta = radius_guided_substitution_initialization(
        slab,
        target_index=target,
        host="Cu",
        dopant="K",
        strength=1.0,
        shells=2,
        max_displacement_A=0.10,
    )
    assert meta["max_applied_displacement_A"] <= 0.1000001


def test_manual_candidate_records_initialization_metadata():
    slab = fcc111("Ag", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
    target = max(range(len(slab)), key=lambda i: slab.positions[i, 2])
    cand = build_substitution_candidate_at_index(
        slab,
        host="Ag",
        dopant="Cu",
        target_index=target,
        depth="surface",
    )
    meta = cand.recipe.parameters["local_geometry_adjustment"]
    assert meta["method"] == "metallic_radius_guided_local_initialization"
    assert meta["n_moved_atoms"] > 0


def test_automatic_candidates_apply_initialization_to_every_candidate():
    slab = fcc111("Ag", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
    candidates = enumerate_substitution_candidates(
        slab,
        host="Ag",
        dopant="Cu",
        depth="surface",
    )
    assert candidates
    assert all(
        c.recipe.parameters["local_geometry_adjustment"]["method"]
        == "metallic_radius_guided_local_initialization"
        for c in candidates
    )
