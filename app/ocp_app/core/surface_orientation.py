"""Detect and orient uploaded slabs before adding vacuum.

Axes refer to lattice-plane families (a/b/c), not a guessed longest Cartesian
cell vector. Positions and the cell undergo the same proper rigid rotation.
No chemistry, termination or MOF pore-surface direction is inferred here.
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
from ase.constraints import FixAtoms

ORIENTATION_SCHEMA = 1
ORIENTATION_KEY = "surface_orientation"
MIN_AUTO_VACUUM_A = 6.0


def _validate(atoms):
    if (atoms is None or not len(atoms) or not np.isfinite(atoms.positions).all()
            or not np.isfinite(atoms.cell.array).all()
            or abs(float(np.linalg.det(atoms.cell.array))) < 1e-8):
        raise ValueError("Surface orientation requires finite atoms and a nonsingular cell.")


def orientation_fingerprint(atoms):
    """Identify raw coordinates/cell/constraints; annotations are not recursive."""
    _validate(atoms)
    data = {"numbers": atoms.numbers.tolist(), "positions": atoms.positions.tolist(),
            "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(),
            "constraints": [constraint.todict() for constraint in atoms.constraints]}
    return hashlib.sha256(json.dumps(data, sort_keys=True,
        default=lambda value: value.tolist(), allow_nan=False).encode()).hexdigest()


def _axis_report(atoms, axis, fractional, inverse):
    reciprocal = inverse[:, axis]
    spacing = 1.0 / float(np.linalg.norm(reciprocal))
    normal = reciprocal * spacing
    projected = fractional[:, axis]
    if atoms.pbc[axis]:
        wrapped = np.mod(projected, 1.0)
        ordered = np.sort(wrapped)
        gaps = np.diff(np.r_[ordered, ordered[0] + 1.0])
        gap_index = int(np.argmax(gaps))
        gap_fraction = float(gaps[gap_index])
        start = float(ordered[(gap_index + 1) % len(ordered)])
        occupied = max(0.0, 1.0 - gap_fraction) * spacing
    else:
        occupied = float(np.ptp(projected)) * spacing
        gap_fraction = max(0.0, 1.0 - occupied / spacing)
        start = float(np.min(projected))
    gap = gap_fraction * spacing
    return {"axis": int(axis), "axis_label": "abc"[axis],
            "normal_cartesian": normal.tolist(), "spacing_A": spacing,
            "vacuum_gap_A": gap, "occupied_span_A": occupied,
            "gap_fraction": gap_fraction, "occupied_fraction_start": start,
            "periodic_axis": bool(atoms.pbc[axis]),
            "vacuum_candidate": bool(gap >= MIN_AUTO_VACUUM_A)}


def inspect_surface_orientation(atoms):
    """Return JSON-compatible evidence and an axis only when unambiguous.

    For 3D-periodic uploaded CIFs the largest *periodic empty interval* along
    each reciprocal normal supplies vacuum evidence. Two large gaps indicate
    a wire/cluster or ambiguous cell, not an automatic choice of the longest.
    Two periodic directions explicitly identify the nonperiodic slab normal.
    Fully periodic pore MOFs must use local adsorption-site frames instead.
    """
    _validate(atoms)
    cell = np.asarray(atoms.cell.array)
    inverse = np.linalg.inv(cell)
    fractional = atoms.positions @ inverse
    candidates = [_axis_report(atoms, axis, fractional, inverse) for axis in range(3)]
    result = {"schema": ORIENTATION_SCHEMA, "candidates": candidates,
              "detected_axis": None, "detected_axis_label": None,
              "ambiguous": True, "reason": "", "minimum_auto_vacuum_A": MIN_AUTO_VACUUM_A,
              "source_fingerprint": orientation_fingerprint(atoms)}
    preparation = atoms.info.get("mof_preparation", {})
    if isinstance(preparation, dict) and preparation.get("route") == "periodic_pore":
        result["reason"] = "Periodic MOF pores require local site directions, not a global slab normal."
        return result
    periodic = np.asarray(atoms.pbc, dtype=bool)
    if np.count_nonzero(periodic) == 2:
        selected = int(np.flatnonzero(~periodic)[0])
        vacuum_axes = [row["axis"] for row in candidates if row["vacuum_candidate"]]
        if len(vacuum_axes) == 1 and vacuum_axes[0] != selected:
            result["reason"] = ("PBC metadata and the unique vacuum gap indicate different surface directions. "
                                "Select the surface plane explicitly and check the periodic-axis metadata.")
            return result
        result["reason"] = "The two periodic directions define the nonperiodic surface normal."
    elif np.count_nonzero(periodic) == 3:
        eligible = [row["axis"] for row in candidates if row["vacuum_candidate"]]
        if len(eligible) != 1:
            result["reason"] = ("No unique slab-vacuum direction was detected. Select the surface plane explicitly."
                if not eligible else "Several directions contain large empty gaps. Select the surface plane explicitly.")
            return result
        selected = eligible[0]
        result["reason"] = "A unique periodic empty interval identifies the slab-vacuum direction."
    else:
        result["reason"] = "A slab needs two periodic directions or an explicitly selected surface plane."
        return result
    result.update(detected_axis=selected, detected_axis_label="abc"[selected], ambiguous=False)
    return result


def _selected_axis(axis, inspection):
    if isinstance(axis, str):
        if axis.lower() == "auto":
            if inspection["detected_axis"] is None:
                raise ValueError(inspection["reason"])
            return inspection["detected_axis"], "automatic"
        if axis.lower() in {"a", "b", "c"}:
            return "abc".index(axis.lower()), "manual"
    if isinstance(axis, (int, np.integer)) and not isinstance(axis, (bool, np.bool_)) and axis in range(3):
        return int(axis), "manual"
    raise ValueError("Choose auto or a surface-normal lattice axis a, b or c.")


def orient_surface(atoms, axis="auto", flip=False):
    """Return (oriented copy, transform record) without changing the input.

    The chosen reciprocal-plane normal becomes +Z. ``flip`` chooses the
    opposite physical face and is implemented by a proper rotation plus
    equivalent lattice-vector sign changes. Only whole cell-vector image
    shifts are used to unwrap a slab crossing the periodic vacuum boundary.
    FixAtoms indices, atom order and scalar per-atom data remain unchanged.
    Other constraint types need an explicit direction/mask transformation and
    are rejected rather than silently reinterpreted.
    """
    inspection = inspect_surface_orientation(atoms)
    selected, mode = _selected_axis(axis, inspection)
    if not isinstance(flip, (bool, np.bool_)):
        raise ValueError("Surface-face flip must be a boolean.")
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise ValueError("Surface rotation currently preserves FixAtoms only. Resolve directional constraints before reorientation.")
    preparation = atoms.info.get("mof_preparation", {})
    if isinstance(preparation, dict) and preparation.get("route") == "periodic_pore":
        raise ValueError("A periodic MOF pore host must retain its cell and use local adsorption-site directions.")
    cell = np.asarray(atoms.cell.array, float)
    # Prefer the shorter in-plane lattice vector; unlike Cartesian X/Y this
    # choice is invariant to a rigid input rotation and unequal-axis relabeling.
    others = [i for i in range(3) if i != selected]
    first, second = sorted(others, key=lambda i: (round(float(np.linalg.norm(cell[i])), 10), i))
    if np.dot(np.cross(cell[first], cell[second]), cell[selected]) < 0:
        first, second = second, first
    order = [first, second, selected]
    signs = np.array([1.0, -1.0, -1.0]) if flip else np.ones(3)
    ordered = cell[order] * signs[:, None]
    normal = np.cross(ordered[0], ordered[1])
    normal /= np.linalg.norm(normal)
    tangent = ordered[0] / np.linalg.norm(ordered[0])
    transverse = np.cross(normal, tangent)
    rotation = np.column_stack([tangent, transverse, normal])
    new_cell = ordered @ rotation
    # Remove roundoff only, never an actual skew component of the vacuum vector.
    new_cell[np.abs(new_cell) < 1e-12] = 0.0
    lattice_shifts = np.zeros((len(atoms), 3), dtype=int)
    if atoms.pbc[selected]:
        fractional = atoms.positions @ np.linalg.inv(cell)
        start = inspection["candidates"][selected]["occupied_fraction_start"]
        lattice_shifts[:, selected] = -np.floor(fractional[:, selected] - start + 1e-10).astype(int)
    unwrapped = atoms.positions + lattice_shifts @ cell
    positions = unwrapped @ rotation
    span = float(np.ptp(positions[:, 2]))
    translation = np.array([0.0, 0.0, .5 * (float(new_cell[2, 2]) - span) - float(positions[:, 2].min())])
    positions += translation
    output = atoms.copy()
    output.set_cell(new_cell, scale_atoms=False, apply_constraint=False)
    output.set_positions(positions, apply_constraint=False)
    output.set_pbc(np.asarray(atoms.pbc)[order])
    for name in ("momenta", "initial_magmoms"):
        if name in output.arrays and output.arrays[name].shape == (len(output), 3):
            output.arrays[name] = np.asarray(output.arrays[name]) @ rotation
    record = {"schema": ORIENTATION_SCHEMA, "selection_mode": mode,
              "selected_axis": selected, "selected_axis_label": "abc"[selected],
              "flip": bool(flip), "axis_order": order, "axis_signs": signs.astype(int).tolist(),
              "rotation_matrix": rotation.tolist(), "inverse_rotation_matrix": rotation.T.tolist(),
              "translation_A": translation.tolist(), "atom_lattice_shifts": lattice_shifts.tolist(),
              "input_cell_A": cell.tolist(), "output_cell_A": new_cell.tolist(),
              "input_pbc": atoms.pbc.tolist(), "output_pbc": output.pbc.tolist(),
              "normal_before": normal.tolist(), "normal_after": [0.0, 0.0, 1.0],
              "vacuum_gap_A": inspection["candidates"][selected]["vacuum_gap_A"],
              "occupied_span_A": span,
              "vacuum_vector_has_inplane_component": bool(np.linalg.norm(new_cell[2, :2]) > 1e-8),
              "source_fingerprint": inspection["source_fingerprint"],
              "transform_convention": "p_out=(p_in+image_shifts@cell_in)@rotation+translation; cell_out=(cell_in[axis_order]*axis_signs)@rotation",
              "scope": "geometric surface orientation only; no facet chemistry or adsorption stability inferred"}
    record["prepared_fingerprint"] = orientation_fingerprint(output)
    output.info[ORIENTATION_KEY] = copy.deepcopy(record)
    return output, record
