"""Whole-sheet MOF surfaces, with an explicit periodic bond-graph audit.

This route cuts only between disconnected, parallel, two-periodic framework
sheets. It never crops a sphere, deletes part of a ligand, or invents caps.
Bond identification is a declared geometric heuristic, not an oxidation-state
or termination assignment. Unsupported networks retain the bulk-pore route.
"""
from __future__ import annotations

from collections import Counter
import copy

import numpy as np
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list


SURFACE_SCHEMA = 1
GRAPH_FACTOR = 1.20
GRAPH_CRITERION = "1.20 covalent-radii sum; H contacts <1.25 A; checked at 1.15 and 1.25"
DEFAULT_VACUUM_A = 20.0


def _graph(atoms, factor=GRAPH_FACTOR):
    ii, jj, shifts, distances = neighbor_list(
        "ijSd", atoms, factor * covalent_radii[atoms.numbers])
    edges = set()
    adjacency = [[] for _ in atoms]
    for i, j, shift, distance in zip(ii, jj, shifts, distances):
        i, j = int(i), int(j)
        if (atoms[i].symbol == "H" or atoms[j].symbol == "H") and distance >= 1.25:
            continue
        edge = (i, j, tuple(int(v) for v in shift))
        reverse = (j, i, tuple(int(-v) for v in shift))
        edges.add(min(edge, reverse))
    for i, j, shift in sorted(edges):
        shift = np.asarray(shift, int)
        adjacency[i].append((j, shift))
        adjacency[j].append((i, -shift))
    seen, components = set(), []
    for root in range(len(atoms)):
        if root in seen:
            continue
        assigned, queue, cycles = {root: np.zeros(3, int)}, [root], []
        seen.add(root)
        while queue:
            i = queue.pop()
            for j, shift in adjacency[i]:
                wanted = assigned[i] + shift
                if j in assigned:
                    cycles.append(wanted - assigned[j])
                else:
                    assigned[j] = wanted
                    seen.add(j)
                    queue.append(j)
        cycle_array = np.asarray(cycles, int).reshape(-1, 3)
        rank = int(np.linalg.matrix_rank(cycle_array.astype(float))) if len(cycle_array) else 0
        components.append({"indices": sorted(assigned), "assigned": assigned,
                           "cycles": cycle_array, "rank": rank})
    return {"edges": edges, "components": components, "adjacency": adjacency}


def _component_signature(graph):
    return sorted((tuple(row["indices"]), row["rank"]) for row in graph["components"])


def _analyse(atoms):
    from .mof_preparation import _validate_input
    _validate_input(atoms)
    if not np.all(atoms.pbc):
        raise ValueError("Layer detection requires the original fully periodic framework cell.")
    if any(not isinstance(item, FixAtoms) for item in atoms.constraints):
        raise ValueError("Layered MOF preparation supports FixAtoms constraints only.")
    graph = _graph(atoms)
    components = graph["components"]
    if not components or any(row["rank"] != 2 for row in components):
        raise ValueError("The framework is not a set of complete two-periodic sheets; preserve the periodic pore host.")
    for factor in (1.15, 1.25):
        if _component_signature(_graph(atoms, factor)) != _component_signature(graph):
            raise ValueError("Layer connectivity changes with the bond cutoff; automatic interlayer cleavage is ambiguous.")
    normals = []
    for component in components:
        vectors = component["cycles"] @ atoms.cell.array
        normals.append(np.linalg.svd(vectors, full_matrices=True)[2][-1])
    normal = normals[0] / np.linalg.norm(normals[0])
    if any(abs(float(np.dot(normal, other))) < 1. - 1e-7 for other in normals[1:]):
        raise ValueError("The periodic framework sheets are not parallel.")
    lengths = np.linalg.norm(atoms.cell.array, axis=1)
    inplane = [i for i in range(3) if abs(float(atoms.cell[i] @ normal)) < 1e-7 * lengths[i]]
    if len(inplane) != 2:
        raise ValueError("No two native cell vectors span the sheet plane; a reviewed lattice-basis change is required.")
    axis = next(i for i in range(3) if i not in inplane)
    order = [(axis + 1) % 3, (axis + 2) % 3]
    normal = np.cross(atoms.cell[order[0]], atoms.cell[order[1]])
    normal /= np.linalg.norm(normal)
    if float(atoms.cell[axis] @ normal) < 0:
        order.reverse()
        normal *= -1.
    period = float(atoms.cell[axis] @ normal)
    if period < 1e-6:
        raise ValueError("The sheet-normal repeat distance is singular.")
    positions = atoms.positions.copy()
    image_shifts = np.zeros((len(atoms), 3), int)
    layers = []
    for component in components:
        indices = component["indices"]
        for i in indices:
            image_shifts[i, axis] = component["assigned"][i][axis]
        points = positions[indices] + image_shifts[indices] @ atoms.cell.array
        center = float(np.mean(points @ normal))
        shift = -int(np.floor(center / period + 1e-10))
        image_shifts[indices, axis] += shift
        points += shift * atoms.cell[axis]
        heights = points @ normal
        layers.append({"indices": indices, "center": float(heights.mean()),
                       "low": float(heights.min()), "high": float(heights.max())})
    layers.sort(key=lambda row: row["center"])
    gaps = [layers[(i + 1) % len(layers)]["low"] + (period if i == len(layers)-1 else 0.)
            - row["high"] for i, row in enumerate(layers)]
    if min(gaps) < .75:
        raise ValueError("Parallel components overlap or have no clear interlayer gap; automatic cleavage is ambiguous.")
    # Start immediately after the largest chemical-bond-free gap. Only whole
    # cell images move; neither the in-plane lattice nor any sheet is strained.
    cut_after = int(np.argmax(gaps))
    start = (cut_after + 1) % len(layers)
    ordered = layers[start:] + layers[:start]
    for row in layers[:start]:
        image_shifts[row["indices"], axis] += 1
    return {"graph": graph, "normal": normal, "axis": axis, "inplane_order": order,
            "period_A": period, "layers": ordered, "image_shifts": image_shifts,
            "interlayer_gaps_A": gaps, "cut_gap_A": float(gaps[cut_after])}


def inspect_layered_mof(atoms):
    """Return a JSON inspection; unsupported/ambiguous networks are not cut."""
    result = {"schema": SURFACE_SCHEMA, "supported": False, "reason": "",
              "layer_count": 0, "layer_atom_counts": [], "periodic_rank": None,
              "normal_cartesian": None, "recommended_vacuum_A": DEFAULT_VACUUM_A,
              "available_layer_counts": [], "graph_criterion": GRAPH_CRITERION}
    try:
        analysis = _analyse(atoms)
    except (ValueError, TypeError, np.linalg.LinAlgError) as error:
        result["reason"] = str(error)
        return result
    layers = analysis["layers"]
    result.update(supported=True, reason="Complete parallel two-periodic sheets; cleavage does not cross the declared bond graph.",
                  layer_count=len(layers), layer_atom_counts=[len(row["indices"]) for row in layers],
                  normal_cartesian=analysis["normal"].tolist(), periodic_rank=2,
                  normal_cell_axis=analysis["axis"], interlayer_gaps_A=analysis["interlayer_gaps_A"],
                  cut_gap_A=analysis["cut_gap_A"], native_atoms_preserved=True)
    # Retained for older callers; preparation preserves every native sheet.
    # The input can contain any supported number of complete layers.
    return result


def _coordination_signature(atoms, graph, atom):
    return sorted((atoms[j].symbol, round(float(np.linalg.norm(
        atoms.positions[j] + shift @ atoms.cell.array - atoms.positions[atom])), 6))
        for j, shift in graph["adjacency"][atom])


def _edge_multiplicity(graph):
    counts = Counter((i, j) for i, j, shift in graph["edges"])
    return {f"{i}:{j}": value for (i, j), value in sorted(counts.items())}


def validate_layered_surface_record(atoms, record=None):
    """Validate whole-sheet topology after legitimate fixed-cell relaxation.

    Corrugation and changed bond lengths are allowed. Complete sheet identity,
    connectivity, periodic rank, the top/bottom labels and vacuum are checked;
    the preparation guard separately verifies the updated geometry fingerprint.
    """
    record = atoms.info.get("mof_preparation") if record is None else record
    if not isinstance(record, dict) or record.get("route") != "layered_surface":
        raise ValueError("A layered-surface preparation record is required.")
    layers = record.get("layer_indices", [])
    flat = [i for layer in layers for i in layer]
    if (not layers or len(layers) != record.get("layer_count")
            or any(type(i) is not int for i in flat)
            or sorted(flat) != list(range(len(atoms)))
            or record.get("top_layer_indices") != layers[-1]
            or record.get("bottom_layer_indices") != layers[0]):
        raise ValueError("Layered surface atom/layer mapping is incomplete or changed.")
    cell = atoms.cell.array
    if (not np.all(atoms.pbc) or not np.isfinite(atoms.positions).all()
            or not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1e-6
            or not np.allclose(cell[:2, 2], 0., atol=1e-6)
            or not np.allclose(cell[2, :2], 0., atol=1e-6) or cell[2, 2] <= 0):
        raise ValueError("Layered surface requires its aligned in-plane cell and positive Z vacuum cell.")
    graph = _graph(atoms)
    if (any(row["rank"] != 2 for row in graph["components"])
            or sorted(tuple(row["indices"]) for row in graph["components"]) !=
               sorted(tuple(sorted(layer)) for layer in layers)
            or any(shift[2] for i, j, shift in graph["edges"])
            or _edge_multiplicity(graph) != record.get("cut_audit", {}).get("framework_edge_multiplicity")):
        raise ValueError("Layered surface framework connectivity or sheet boundary changed.")
    centers = [float(np.mean(atoms.positions[layer, 2])) for layer in layers]
    if any(after <= before for before, after in zip(centers, centers[1:])):
        raise ValueError("The selected top/bottom sheet ordering changed.")
    fractions = np.sort(np.mod(atoms.positions[:, 2] / cell[2, 2], 1.))
    gap = float(np.max(np.diff(np.r_[fractions, fractions[0] + 1.])) * cell[2, 2])
    if gap < 3.:
        raise ValueError("Layered surface no longer has a separated vacuum region.")
    return {"framework_connectivity_preserved": True, "layer_count": len(layers),
            "vacuum_gap_A": gap, "top_layer_indices": list(layers[-1])}


def prepare_layered_mof(atoms, *, vacuum_A=DEFAULT_VACUUM_A, flip=False,
                        layer_count=None, max_atoms=10000):
    """Prepare all native sheets and retain an auditable atom/image mapping.

    ``layer_count`` is a compatibility argument only. It may confirm the native
    count, but cannot repeat or remove sheets from the physical input.
    """
    from .mof_preparation import PREPARATION_SCHEMA, preparation_fingerprint
    analysis = _analyse(atoms)
    if isinstance(vacuum_A, (bool, np.bool_)) or not np.isfinite(vacuum_A) or not 5. <= float(vacuum_A) <= 80.:
        raise ValueError("MOF surface vacuum must be between 5 and 80 A.")
    if not isinstance(flip, (bool, np.bool_)):
        raise ValueError("MOF surface flip must be boolean.")
    layers = analysis["layers"]
    native_count = len(layers)
    if layer_count is not None and (type(layer_count) is not int or layer_count != native_count):
        raise ValueError("MOF surface preparation preserves the native layer count; sheets cannot be added or removed.")
    target = native_count
    selected = []
    for number, row in enumerate(layers):
        for source in row["indices"]:
            shift = analysis["image_shifts"][source].copy()
            selected.append((source, shift, number))
    if len(selected) > max(max_atoms, len(atoms)):
        raise ValueError("The whole-layer surface exceeds the atom budget.")
    selected.sort(key=lambda item: item[0])
    source_indices = [row[0] for row in selected]
    shifts = np.asarray([row[1] for row in selected], int)
    atom_layers = np.asarray([row[2] for row in selected], int)
    prepared = atoms[source_indices].copy()
    prepared.info = copy.deepcopy(atoms.info)
    for key in ("mof_preparation", "surface_orientation"):
        prepared.info.pop(key, None)
    order = list(analysis["inplane_order"])
    normal = analysis["normal"].copy()
    if flip:
        order.reverse()
        normal *= -1.
        atom_layers = target - 1 - atom_layers
    first = np.asarray(atoms.cell[order[0]], float).copy()
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    rotation = np.column_stack((first, second, normal))
    positions = (atoms.positions[source_indices] + shifts @ atoms.cell.array) @ rotation
    low, high = float(positions[:, 2].min()), float(positions[:, 2].max())
    translation = np.array([0., 0., .5 * float(vacuum_A) - low])
    positions += translation
    cell = np.vstack((atoms.cell[order[0]] @ rotation, atoms.cell[order[1]] @ rotation,
                      [0., 0., high - low + float(vacuum_A)]))
    cell[:2, 2] = 0.  # Round-off only: planarity was checked above.
    prepared.set_cell(cell, scale_atoms=False)
    prepared.positions[:] = positions
    prepared.set_pbc(True)
    fixed_source = {int(i) for constraint in atoms.constraints for i in constraint.get_indices()}
    fixed_output = [i for i, source in enumerate(source_indices) if source in fixed_source]
    prepared.set_constraint(FixAtoms(indices=fixed_output) if fixed_output else [])
    rotated_arrays = []
    for name in ("momenta", "initial_magmoms"):
        if name in prepared.arrays and prepared.arrays[name].shape == (len(prepared), 3):
            prepared.arrays[name] = prepared.arrays[name] @ rotation
            rotated_arrays.append(name)
    # ASE CIF occupancy refers to kinds. Source kinds and full occupancies
    # remain valid because all native atoms and their species are retained.
    graph_after = _graph(prepared)
    changed = [i for i, source in enumerate(source_indices)
               if _coordination_signature(prepared, graph_after, i) !=
                  _coordination_signature(atoms, analysis["graph"], source)]
    crossing_z = [edge for edge in graph_after["edges"] if edge[2][2] != 0]
    components_after = graph_after["components"]
    if (changed or crossing_z or len(components_after) != target
            or any(row["rank"] != 2 for row in components_after)):
        raise ValueError("The proposed sheet surface changes framework bonds or coordination; no surface was accepted.")
    layer_indices = [np.flatnonzero(atom_layers == number).tolist() for number in range(target)]
    counts_before = Counter(source_indices)
    record = {
        "schema": PREPARATION_SCHEMA, "route": "layered_surface", "geometry": "layered_surface",
        "source_fingerprint": preparation_fingerprint(atoms),
        "prepared_fingerprint": preparation_fingerprint(prepared),
        "source_atoms": len(atoms), "prepared_atoms": len(prepared), "repeat": [1, 1, 1],
        "source_layer_count": native_count, "layer_count": target,
        "layer_atom_counts": [len(ids) for ids in layer_indices],
        "atom_layer_indices": atom_layers.tolist(), "top_layer_indices": layer_indices[-1],
        "bottom_layer_indices": layer_indices[0], "layer_indices": layer_indices,
        "source_atom_indices": source_indices, "atom_lattice_shifts": shifts.tolist(),
        "native_atoms_removed": len(atoms) - len(counts_before),
        "native_atoms_repeated": len(prepared) - len(counts_before),
        "native_ligands_and_OH_preserved": True, "automatic_termination": False,
        "chemical_cut_verified": True, "periodic_capture_allowed": True,
        "pore_capture_allowed": False, "surface_capture_allowed": True,
        "normal_before": normal.tolist(), "normal_cartesian": [0., 0., 1.],
        "normal_after": [0., 0., 1.], "normal_cell_axis_before": analysis["axis"],
        "inplane_cell_axes_before": order, "surface_periodic_axes": [0, 1], "vacuum_axis": 2,
        "vacuum_A": float(vacuum_A), "native_normal_repeat_A": analysis["period_A"],
        "native_interlayer_gaps_A": analysis["interlayer_gaps_A"], "cut_gap_A": analysis["cut_gap_A"],
        "flip": bool(flip), "input_pbc": atoms.pbc.tolist(), "output_pbc": prepared.pbc.tolist(),
        "calculator_boundary_conditions": "XYZ periodic; isolated sheet stack separated by explicit Z vacuum",
        "rotation_matrix": rotation.tolist(), "inverse_rotation_matrix": rotation.T.tolist(),
        "translation_A": translation.tolist(), "input_cell_A": atoms.cell.array.tolist(),
        "output_cell_A": cell.tolist(), "rotated_vector_arrays": rotated_arrays,
        "transform_convention": "p_out=(p_source+atom_lattice_shifts@input_cell)@rotation_matrix+translation_A",
        "cut_audit": {"criterion": GRAPH_CRITERION, "component_periodic_rank": 2,
                      "framework_edge_multiplicity": _edge_multiplicity(graph_after),
                      "source_component_sizes": [len(row["indices"]) for row in analysis["graph"]["components"]],
                      "output_component_sizes": [len(row["indices"]) for row in components_after],
                      "all_atom_coordination_and_bond_lengths_preserved": not changed,
                      "chemical_bonds_across_vacuum": len(crossing_z),
                      "partial_ligand_or_coordination_cuts": 0},
        "scope": "whole-sheet MOF external basal surface; separate from periodic-pore capture",
    }
    prepared.info["mof_preparation"] = copy.deepcopy(record)
    validate_layered_surface_record(prepared, record)
    return prepared, record
