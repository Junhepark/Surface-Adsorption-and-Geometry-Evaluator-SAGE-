from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class XYDecision:
    nx: int
    ny: int
    atoms_before: int
    atoms_after: int
    length_a_A: float
    length_b_A: float
    area_A2: float
    reason: str

    def as_dict(self) -> dict:
        return asdict(self)


def choose_xy_repeat(
    atoms,
    *,
    atom_limit: int = 200,
    min_length_a_A: float = 8.0,
    min_length_b_A: float = 8.0,
    min_area_A2: float = 70.0,
    max_repeat: int = 4,
) -> tuple[object, XYDecision]:
    """Choose the smallest feasible in-plane repeat deterministically."""
    import numpy as np

    cell = atoms.get_cell()
    a0 = float(np.linalg.norm(np.asarray(cell[0], dtype=float)))
    b0 = float(np.linalg.norm(np.asarray(cell[1], dtype=float)))
    area0 = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    candidates: list[tuple[tuple, int, int, float, float, float, int]] = []
    for nx in range(1, int(max_repeat) + 1):
        for ny in range(1, int(max_repeat) + 1):
            n_atoms = int(len(atoms) * nx * ny)
            if n_atoms > int(atom_limit):
                continue
            a_len = a0 * nx
            b_len = b0 * ny
            area = area0 * nx * ny
            if (
                a_len + 1e-9 < float(min_length_a_A)
                or b_len + 1e-9 < float(min_length_b_A)
                or area + 1e-9 < float(min_area_A2)
            ):
                continue
            score = (n_atoms, nx * ny, abs(nx - ny), nx, ny)
            candidates.append((score, nx, ny, a_len, b_len, area, n_atoms))

    if not candidates:
        minimum_atoms = int(len(atoms))
        raise ValueError(
            "No XY repeat satisfies the surface-size rules within the atom limit: "
            f"base_atoms={minimum_atoms}, atom_limit={atom_limit}, "
            f"minimum_lengths=({min_length_a_A}, {min_length_b_A}), "
            f"minimum_area={min_area_A2}."
        )

    _, nx, ny, a_len, b_len, area, n_atoms = min(candidates, key=lambda item: item[0])
    expanded = atoms.copy() if (nx, ny) == (1, 1) else atoms.repeat((nx, ny, 1))
    reason = (
        "original_surface_cell_already_sufficient"
        if (nx, ny) == (1, 1)
        else "smallest_repeat_meeting_length_area_and_atom_limit"
    )
    decision = XYDecision(
        nx=int(nx),
        ny=int(ny),
        atoms_before=int(len(atoms)),
        atoms_after=int(n_atoms),
        length_a_A=float(a_len),
        length_b_A=float(b_len),
        area_A2=float(area),
        reason=reason,
    )
    return expanded, decision
