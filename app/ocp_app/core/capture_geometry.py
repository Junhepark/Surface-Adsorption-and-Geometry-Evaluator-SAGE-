"""Generate atom-tracked CO2/OH/water states and classify relaxed structures.

An O-H structural state is NOT automatically assigned a metal oxidation state.
Carbonate construction reuses a surface O; only C and two O are added as CO2.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from itertools import combinations, islice

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import find_mic, get_distances
from ase.neighborlist import neighbor_list

from .capture_registry import CAPTURE_BINDING_MODES, CaptureCandidate, CaptureSettings

NONMETALS = frozenset({"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Se", "Br", "Kr", "Te", "I", "Xe", "At", "Rn"})
INTERFACE_METADATA_KEYS = (
    "interface_comparison", "environment_id", "environment_type", "dry_parent_id",
    "water_count", "water_variant", "water_seed", "water_height_A", "water_depth_A",
    "water_molecule_indices", "surface_oh_indices", "hydroxylation_mode",
    "surface_o_indices", "oxidation_mode", "requested_surface_o_coverage", "actual_surface_o_coverage",
    "requested_surface_oh_coverage", "actual_surface_oh_coverage", "interface_model_scope",
    "water_layer_z_bounds_A", "surface_top_z_A", "water_loading_g_cm3",
    "oh_o_index", "oh_h_index", "oh_support_metal_index",
    "reactive_single_water", "reactive_water_indices", "reactive_water_count",
)


def structure_fingerprint(atoms: Atoms) -> str:
    data = {"symbols": atoms.get_chemical_symbols(),
            "positions": np.round(atoms.positions, 8).tolist(),
            "cell": np.round(atoms.cell.array, 8).tolist(), "pbc": atoms.pbc.tolist()}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def displacement(atoms, p, q):
    vector, _ = find_mic(np.asarray(q) - np.asarray(p), atoms.cell, [bool(atoms.pbc[0]), bool(atoms.pbc[1]), False])
    return np.asarray(vector)


def distance(atoms, i, j):
    return float(np.linalg.norm(displacement(atoms, atoms.positions[i], atoms.positions[j])))


def _hbond_geometry(atoms, donor, hydrogen, acceptor):
    first = displacement(atoms, atoms.positions[hydrogen], atoms.positions[donor])
    second = displacement(atoms, atoms.positions[hydrogen], atoms.positions[acceptor])
    lengths = float(np.linalg.norm(first)), float(np.linalg.norm(second))
    if min(lengths) < 1e-8:
        return False, lengths[1], 0.
    angle = math.degrees(math.acos(float(np.clip(np.dot(first, second) / np.prod(lengths), -1., 1.))))
    return (lengths[0] < 1.25 and 1.30 <= lengths[1] <= 2.50 and angle >= 140.), lengths[1], angle


def _binding_mode_review(candidate, atoms, distances=None):
    dist = (lambda i, j: float(distances[i, j])) if distances is not None else (lambda i, j: distance(atoms, i, j))
    initial = candidate.metadata.get("binding_mode")
    if not initial:
        return {}
    review = capture_attachment_review(candidate, atoms, distances=distances)
    retained = bool(review["all_selected_contacts_near"])
    metals = [i for i, atom in enumerate(atoms)
              if candidate.origins[i] == "input_slab" and atom.symbol not in NONMETALS]
    final, hbond_modes, observed = "desorbed", [], []
    if candidate.co2_indices:
        carbon, *oxygens = candidate.co2_indices
        c_metals = [m for m in metals if dist(carbon, m) <= covalent_radii[6] + covalent_radii[atoms.numbers[m]] + .35]
        o_metals = [m for o in oxygens for m in metals
                    if dist(o, m) <= covalent_radii[8] + covalent_radii[atoms.numbers[m]] + .35]
        observed.extend((carbon, m) for m in c_metals)
        observed.extend((o, m) for o in oxygens for m in metals
                        if dist(o, m) <= covalent_radii[8] + covalent_radii[atoms.numbers[m]] + .35)
        vectors = [displacement(atoms, atoms.positions[carbon], atoms.positions[o]) for o in oxygens]
        angle = math.degrees(math.acos(float(np.clip(np.dot(*vectors) / np.prod([np.linalg.norm(v) for v in vectors]), -1., 1.))))
        normal = _surface_basis(atoms)[2]
        parallel = all(abs(float(np.dot(_unit(vector), normal))) < .4 for vector in vectors)
        if c_metals and o_metals:
            final = "side_on_CO"
        elif o_metals:
            final = "O_bound"
        elif c_metals:
            final = "flat_control" if angle >= 160. and parallel else "C_bound"
        elif any(dist(atom, m) <= covalent_radii[atoms.numbers[atom]] + covalent_radii[atoms.numbers[m]] + .5
                 for atom in candidate.co2_indices for m in metals):
            final = "molecular_near_surface"
            observed.extend((atom, m) for atom in candidate.co2_indices for m in metals
                            if dist(atom, m) <= covalent_radii[atoms.numbers[atom]] + covalent_radii[atoms.numbers[m]] + .5)
    elif candidate.kind == "water_ads":
        oxygen, *hydrogens = candidate.metadata["water_indices"]
        if len(_attached_h(atoms, oxygen, distances)) != 2:
            final = "dissociated_water"
        else:
            bound = any(dist(oxygen, m) <= covalent_radii[8] + covalent_radii[atoms.numbers[m]] + .5 for m in metals)
            observed.extend((oxygen, m) for m in metals
                            if dist(oxygen, m) <= covalent_radii[8] + covalent_radii[atoms.numbers[m]] + .5)
            surface_o = [i for i, atom in enumerate(atoms) if atom.symbol == "O" and i != oxygen
                         and (candidate.origins[i] == "input_slab"
                              or i in candidate.metadata.get("surface_oh_indices", [])
                              or i == candidate.metadata.get("oh_o_index"))]
            for target in surface_o:
                donated = [h for h in hydrogens if 1.3 <= dist(h, target) <= 2.5 and _hbond_geometry(atoms, oxygen, h, target)[0]]
                accepted = [h for h in _attached_h(atoms, target, distances) if 1.3 <= dist(h, oxygen) <= 2.5 and _hbond_geometry(atoms, target, h, oxygen)[0]]
                if donated:
                    hbond_modes.append("water_H_donor")
                    observed.extend((h, target) for h in donated)
                if accepted:
                    hbond_modes.append("water_H_acceptor")
                    observed.extend((oxygen, h) for h in accepted)
            hbond_modes = list(dict.fromkeys(hbond_modes))
            final = "water_O_bound" if bound else (hbond_modes[0] if hbond_modes else "desorbed")
    return {"initial_binding_mode": initial, "final_binding_mode": final,
            "adsorption_contact_retained": final not in ("desorbed", "dissociated_water"),
            "binding_mode_initial": initial, "binding_mode_final": final,
            "binding_mode_changed": final != initial, "declared_contacts_retained": retained,
            "molecular_attachment_retained": final not in ("desorbed", "dissociated_water"),
            "observed_hydrogen_bond_modes": hbond_modes, "water_hbond_retained": bool(hbond_modes),
            "observed_contact_pairs": [list(pair) for pair in dict.fromkeys(observed)],
            "observed_molecular_anchor_indices": list(dict.fromkeys(pair[0] for pair in observed)),
            "observed_surface_support_indices": list(dict.fromkeys(pair[1] for pair in observed)),
            "attachment_site_changed": bool(observed) and not set(candidate.metadata.get("surface_support_indices", [])).intersection(pair[1] for pair in observed),
            "attachment_scope": "geometric endpoint only; adsorption ranking also requires force convergence and matched energies"}


def capture_attachment_review(candidate, atoms=None, *, distances=None):
    """Measure declared adsorbate/support contacts without creating bonds.

    This is a geometry diagnostic, shared with the relaxed-geometry classifier's
    radius-sum + 0.5 A proximity convention. It is not an adsorption-energy,
    bond-order, force-convergence, or equilibrium-structure assessment.
    Cartesian and XY minimum-image distances are both retained so a periodic
    image contact cannot silently look like a direct in-cell bond in the UI.
    """
    atoms = candidate.atoms if atoms is None else atoms
    dist = (lambda i, j: float(distances[i, j])) if distances is not None else (lambda i, j: distance(atoms, i, j))
    result = {"contacts": [], "all_selected_contacts_near": None,
              "scope": "geometric_proximity_only; no bond order or adsorption energy assigned"}
    if (len(atoms) != len(candidate.atoms) or not np.isfinite(atoms.positions).all()
            or atoms.get_chemical_symbols() != candidate.atoms.get_chemical_symbols()):
        return {**result, "reason": "Atom identity or finite coordinates are required."}

    def add_contact(label, adsorbate_indices, support, declared=None):
        if support is None or not 0 <= int(support) < len(atoms):
            return
        support = int(support)
        ids = [int(i) for i in adsorbate_indices if 0 <= int(i) < len(atoms) and int(i) != support]
        if not ids:
            return
        adsorbate = int(declared["guest_atom"]) if declared else min(ids, key=lambda i: dist(i, support))
        mic_distance = dist(adsorbate, support)
        direct_distance = float(np.linalg.norm(atoms.positions[adsorbate] - atoms.positions[support]))
        radius_sum = float(covalent_radii[atoms.numbers[adsorbate]] + covalent_radii[atoms.numbers[support]])
        lower, upper = max(.52, .48 * radius_sum), radius_sum + .5
        interaction = declared.get("interaction_type", "coordination") if declared else "coordination"
        angle = None
        if interaction == "hydrogen_bond":
            valid, _, angle = _hbond_geometry(atoms, declared["donor_atom"], declared["hydrogen_atom"], declared["acceptor_atom"])
            lower, upper = 1.3, 2.5
        else:
            if declared and interaction == "proximity_control":
                upper = max(upper, float(declared["target_distance_A"]) + .5)
            valid = lower <= mic_distance <= upper
        result["contacts"].append({
            "species": label, "adsorbate_index": adsorbate, "support_index": support,
            "label": {"CO2": "CO₂", "H2O": "H₂O"}.get(label, label),
            "host_atom": support, "guest_atom": adsorbate, "guest_indices": ids,
            "pbc": [bool(atoms.pbc[0]), bool(atoms.pbc[1]), False],
            "adsorbate_element": atoms[adsorbate].symbol, "support_element": atoms[support].symbol,
            "distance_A": mic_distance, "cartesian_distance_A": direct_distance,
            "periodic_image_contact": abs(direct_distance - mic_distance) > 1e-5,
            "near_contact": bool(valid), "interaction_type": interaction,
            "hydrogen_bond_angle_deg": angle,
            "contact_valid": bool(valid), "contact_limit_A": upper,
            "noncolliding": mic_distance >= lower,
        })

    declared_contacts = candidate.metadata.get("intended_contacts", [])
    if declared_contacts:
        guest_ids = list(candidate.co2_indices or candidate.metadata.get("water_indices", []))
        label = "CO2" if candidate.co2_indices else "H2O"
        for contact in declared_contacts:
            add_contact(label, guest_ids, contact["host_atom"], contact)
    elif candidate.co2_indices:
        add_contact("CO2", candidate.co2_indices, candidate.anchor_index)
    if candidate.co2_indices:
        oxygen = candidate.metadata.get("oh_o_index")
        occupied = candidate.metadata.get("oh_support_metal_index", candidate.metadata.get("occupied_metal_index"))
        if oxygen is None and occupied is not None:
            available = candidate.metadata.get("surface_oh_indices", [])
            if available:
                oxygen = min(available, key=lambda o: dist(int(o), int(occupied)))
        if oxygen is not None and occupied is not None:
            add_contact("OH", [oxygen] + _attached_h(atoms, int(oxygen), distances), occupied)
    elif candidate.kind == "water_ads" and not declared_contacts:
        add_contact("H2O", candidate.metadata.get("water_indices", []), candidate.anchor_index)
    elif candidate.kind == "oh_ads":
        oxygen = candidate.metadata.get("oh_o_index")
        add_contact("OH", [] if oxygen is None else [oxygen] + _attached_h(atoms, int(oxygen)), candidate.anchor_index)
    elif candidate.kind == "surface_h":
        hydrogen = candidate.metadata.get("h_index")
        add_contact("H", [] if hydrogen is None else [hydrogen], candidate.anchor_index)
    if result["contacts"]:
        result["all_selected_contacts_near"] = all(row["near_contact"] for row in result["contacts"])
    return result


def validate_slab(atoms):
    if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError("A nonempty, finite slab is required.")
    if abs(atoms.cell.volume) < 1e-6:
        raise ValueError("The slab needs a nondegenerate periodic cell.")
    occupancy = atoms.info.get("occupancy", {})
    if occupancy and any(len(values) != 1 or any(abs(float(x) - 1.0) > 1e-8 for x in values.values())
                         for values in occupancy.values()):
        raise ValueError("Resolve partial/disordered CIF occupancies before atomistic capture screening.")
    for key in ("charge", "total_charge"):
        if key in atoms.info and float(atoms.info[key]) != 0.0:
            raise ValueError("This UMA periodic capture workflow requires neutral cells; charged-electrode states need external DFT.")
    if max(abs(atoms.cell.array[0, 2]), abs(atoms.cell.array[1, 2])) > 1e-5 or atoms.cell.array[2, 2] <= 0:
        raise ValueError("Capture screening expects the surface in XY and the vacuum along Z. Reorient the slab first.")
    span = float(np.ptp(atoms.positions[:, 2]))
    if abs(float(atoms.cell.array[2, 2])) - span < 6.0:
        raise ValueError("The structure lacks at least 6 Å total Z vacuum. Prepare a slab before capture screening.")


def exposed_indices(atoms, *, oxygen=False, depth=3.0):
    heavy = [i for i, a in enumerate(atoms) if a.symbol != "H"]
    if not heavy:
        return []
    # Batch the identical XY minimum-image operation. Calling find_mic for
    # every individual atom pair repeatedly reduced the cell thousands of
    # times during mode enumeration without changing the exposure criterion.
    vectors = get_distances(atoms.positions[heavy], cell=atoms.cell,
                            pbc=[bool(atoms.pbc[0]), bool(atoms.pbc[1]), False])[0]
    # A tall deposited metal cluster must not hide every exposed support O
    # merely because the cluster's maximum Z is above the oxide surface.
    tops = {}
    for i in heavy:
        symbol = atoms[i].symbol
        tops[symbol] = max(tops.get(symbol, -math.inf), float(atoms.positions[i, 2]))
    result = []
    for row, i in enumerate(heavy):
        symbol = atoms[i].symbol
        if (symbol != "O" if oxygen else symbol in NONMETALS):
            continue
        if atoms.positions[i, 2] < tops[symbol] - depth:
            continue
        blocked = False
        for column, j in enumerate(heavy):
            if i == j:
                continue
            delta = vectors[row, column]
            if delta[2] > 0.45 and np.linalg.norm(delta[:2]) < 1.0:
                blocked = True
                break
        if not blocked:
            result.append(i)
    return sorted(result, key=lambda i: (-float(atoms.positions[i, 2]), i))


def _select_sites(atoms, indices, budget):
    """Diverse local environments first, then spatially separated sites."""
    selected, seen = [], set()
    for index in indices:
        neighbors = Counter(atoms[j].symbol for j in range(len(atoms))
                            if j != index and atoms[j].symbol != "H" and distance(atoms, index, j) < 3.0)
        signature = (atoms[index].symbol, tuple(sorted(neighbors.items())))
        if signature not in seen:
            selected.append(index)
            seen.add(signature)
        if len(selected) == budget:
            return selected
    while len(selected) < min(budget, len(indices)):
        remaining = [i for i in indices if i not in selected]
        selected.append(max(remaining, key=lambda i: (round(min(distance(atoms, i, j) for j in selected), 8), -i)))
    return selected


def select_capture_sites(atoms, settings):
    """The geometry anchors shared by the site preview and capture seeds."""
    validate_slab(atoms)
    settings.validate()
    oxygen_all = exposed_indices(atoms, oxygen=True, depth=settings.surface_depth_A)
    metals = _select_sites(atoms, _interface_metal_sites(atoms, settings), settings.max_sites)
    oxygens = _select_sites(atoms, oxygen_all, settings.max_sites)
    return oxygen_all, oxygens, metals


def capture_site_review(atoms, settings):
    """Describe nearest opposite-ion shells; do not change slab or anchors.

    Periodic images count as neighbors. The 1.20 shell tolerance is a local
    geometric descriptor, not an oxidation-state or surface-validity test.
    """
    oxygen_all, oxygens, metals = select_capture_sites(atoms, settings)
    all_sites = oxygen_all + exposed_indices(atoms, depth=settings.surface_depth_A)
    probe = atoms.copy()
    probe.set_pbc([bool(atoms.pbc[0]), bool(atoms.pbc[1]), False])
    ii, jj, dd = neighbor_list("ijd", probe, 3.5)
    rows = []
    for index in all_sites:
        opposite = [(int(j), float(d)) for i, j, d in zip(ii, jj, dd) if i == index
                    and (atoms[j].symbol not in NONMETALS if atoms[index].symbol == "O"
                         else atoms[j].symbol == "O")]
        if not opposite and atoms[index].symbol != "O":
            opposite = [(int(j), float(d)) for i, j, d in zip(ii, jj, dd) if i == index
                        and atoms[j].symbol not in NONMETALS]
        nearest = min((d for _, d in opposite), default=None)
        shell = [(j, d) for j, d in opposite if nearest is not None and d <= nearest * 1.20 + 1e-6]
        neighbors = dict(sorted(Counter(atoms[j].symbol for j, _ in shell).items()))
        rows.append({"atom_index": index, "element": atoms[index].symbol,
                     "coordination": len(shell), "neighbor_elements": neighbors,
                     "nearest_neighbor_A": nearest, "selected": index in oxygens + metals,
                     "z_A": float(atoms.positions[index, 2]), "kind": "O" if index in oxygen_all else "metal"})
    signature = lambda r: (r["element"], r["coordination"], tuple(r["neighbor_elements"].items()))
    selected = {signature(r) for r in rows if r["selected"]}
    omitted = {signature(r) for r in rows if not r["selected"]} - selected
    return {"sites": rows, "omitted_environment_count": len(omitted),
            "coordination_method": "XY-periodic nearest opposite-ion shell, distance <= 1.20 * nearest; fallback metal shell"}


def _unit(v):
    return np.asarray(v, dtype=float) / np.linalg.norm(v)


def _axes(azimuth, tilt=35.0):
    a, t = np.radians([azimuth, tilt])
    u = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])
    v = np.array([-np.sin(a), np.cos(a), 0.0])
    return u, v


def _surface_basis(atoms):
    """A right-handed cell-attached frame, covariant under rigid rotation."""
    tangent = _unit(atoms.cell[0])
    normal = _unit(np.cross(atoms.cell[0], atoms.cell[1]))
    if np.dot(normal, atoms.cell[2]) < 0:
        normal = -normal
    return tangent, _unit(np.cross(normal, tangent)), normal


def _local_frame(parent, anchor, azimuth=0.0):
    tangent, across, normal = _surface_basis(parent.atoms)
    # Estimate an open direction from the *original* support neighborhood.
    # Solvent molecules are steric obstacles, not a new definition of surface.
    probe = parent.atoms.copy()
    probe.set_pbc([bool(probe.pbc[0]), bool(probe.pbc[1]), False])
    ii, jj, vectors = neighbor_list("ijD", probe, 3.2)
    outward = normal.copy()
    for i, j, delta in zip(ii, jj, vectors):
        if i != anchor or parent.origins[int(j)] != "input_slab" or probe[int(j)].symbol == "H":
            continue
        length = float(np.linalg.norm(delta))
        if length > 1e-6:
            outward -= .35 * delta / length ** 3
    # Keep the open-direction estimate in the selected outward hemisphere.
    outward += max(0., .5 - float(np.dot(outward, normal))) * normal
    normal = _unit(outward)
    tangent = _unit(tangent - np.dot(tangent, normal) * normal)
    across = _unit(np.cross(normal, tangent))
    angle = math.radians(azimuth)
    return (math.cos(angle) * tangent + math.sin(angle) * across,
            -math.sin(angle) * tangent + math.cos(angle) * across, normal)


def _surface_axes(atoms, azimuth, tilt=35.0):
    tangent, across, normal = _surface_basis(atoms)
    angle, tilt = np.radians([azimuth, tilt])
    lateral = math.cos(angle) * tangent + math.sin(angle) * across
    return math.sin(tilt) * lateral + math.cos(tilt) * normal, -math.sin(angle) * tangent + math.cos(angle) * across


def _pose_metadata(mode, ids, contacts, direction, pose_id, **extra):
    declared = []
    for contact in contacts:
        row = dict(contact)
        row["guest_atom"] = int(ids[row.pop("guest_local")])
        for field in ("donor_local", "hydrogen_local", "acceptor_local"):
            if field in row:
                row[field.replace("_local", "_atom")] = int(ids[row.pop(field)])
        declared.append(row)
    return {"binding_mode": mode, "binding_mode_label": CAPTURE_BINDING_MODES[mode]["label"],
            "molecular_anchor_indices": list(dict.fromkeys(row["guest_atom"] for row in declared)),
            "surface_support_indices": list(dict.fromkeys(row["host_atom"] for row in declared)),
            "local_direction": np.asarray(direction).tolist(),
            "target_distances_A": [row["target_distance_A"] for row in declared],
            "intended_contacts": declared, "pose_id": pose_id,
            "placement_scope": "exploratory_initial_pose; no fixed bonding constraint or equilibrium assignment",
            **extra}


def _metal_distance(atoms, support, element, offset=0.0, floor=0.0):
    from ase.data import atomic_numbers
    return max(floor, float(covalent_radii[atoms.numbers[support]] + covalent_radii[atomic_numbers[element]] + offset))


def _co2_pose_options(parent, support, mode, angle, *, frame=None, eligible_metals=None,
                      co2_angle_deg=135.0, o_approach_tilt_deg=0.0):
    """Yield rigid molecular poses with explicit C/O-to-support identities."""
    tangent, across, normal = _local_frame(parent, support, angle) if frame is None else frame
    position = parent.atoms.positions[support]
    dc = _metal_distance(parent.atoms, support, "C")
    do = _metal_distance(parent.atoms, support, "O", .15)
    def contact(guest, host, target, interaction="coordination"):
        return {"guest_local": guest, "host_atom": int(host), "interaction_type": interaction,
                "target_distance_A": float(target)}
    if mode == "flat_control":
        height = _metal_distance(parent.atoms, support, "C", .25, 2.4)
        carbon = position + height * normal
        yield (Atoms("COO", positions=[carbon, carbon + 1.18 * across, carbon - 1.18 * across]),
               [contact(0, support, height, "proximity_control")], normal, "flat")
    elif mode == "C_bound":
        carbon = position + dc * normal
        half = math.radians(co2_angle_deg / 2.0)
        yield (Atoms("COO", positions=[carbon,
                    carbon + 1.22 * (math.cos(half) * normal + math.sin(half) * tangent),
                    carbon + 1.22 * (math.cos(half) * normal - math.sin(half) * tangent)]),
               [contact(0, support, dc)], normal, f"C_bent{co2_angle_deg:g}")
    elif mode == "O_bound":
        oxygen = position + do * normal
        radians = math.radians(o_approach_tilt_deg)
        axis = math.cos(radians) * normal + math.sin(radians) * tangent
        yield (Atoms("COO", positions=[oxygen + 1.18 * axis, oxygen, oxygen + 2.36 * axis]),
               [contact(1, support, do)], normal, f"O_linear_approach{o_approach_tilt_deg:g}")
    elif mode == "side_on_CO":
        # Prefer two real, approximately coplanar metal atoms. The C/O anchor
        # geometry is solved against both target distances, not dropped above
        # the midpoint at a universal height.
        eligible = _interface_metal_sites(parent.atoms, CaptureSettings()) if eligible_metals is None else eligible_metals
        neighbors = [i for i in eligible if i != support
                     and parent.origins[i] == "input_slab"]
        def neighbor_order(index):
            delta = displacement(parent.atoms, position, parent.atoms.positions[index])
            lateral = delta - np.dot(delta, normal) * normal
            length = float(np.linalg.norm(lateral))
            alignment = float(np.dot(lateral / length, tangent)) if length > 1e-8 else -1.
            return (round(float(np.linalg.norm(delta)), 8), -round(alignment, 8), index)
        neighbors.sort(key=neighbor_order)
        for neighbor in neighbors:
            delta = displacement(parent.atoms, position, parent.atoms.positions[neighbor])
            if abs(np.dot(delta, normal)) > .15:
                continue
            lateral = delta - np.dot(delta, normal) * normal
            length = float(np.linalg.norm(lateral))
            if not 1.8 < length < 4.0:
                continue
            direction = _unit(lateral)
            d_other = _metal_distance(parent.atoms, neighbor, "O", .15)
            gap = length - 1.22
            shift = (gap ** 2 + dc ** 2 - d_other ** 2) / (2 * gap)
            if dc ** 2 <= shift ** 2:
                continue
            carbon = position + shift * direction + math.sqrt(dc ** 2 - shift ** 2) * normal
            bend = math.radians(co2_angle_deg)
            fragment = Atoms("COO", positions=[carbon, carbon + 1.22 * direction,
                carbon + 1.22 * (math.cos(bend) * direction + math.sin(bend) * normal)])
            yield fragment, [contact(0, support, dc), contact(1, neighbor, d_other)], normal, f"CO_pair{neighbor}_bent{co2_angle_deg:g}"
        # An eta2 C/O pose on one open metal is also a distinct hypothesis.
        cosine = float(np.clip((do ** 2 - dc ** 2 - 1.22 ** 2) / (2 * dc * 1.22), -1., 1.))
        first = cosine * normal + math.sqrt(1 - cosine ** 2) * tangent
        second = math.sqrt(1 - cosine ** 2) * normal - cosine * tangent
        carbon = position + dc * normal
        bend = math.radians(co2_angle_deg)
        fragment = Atoms("COO", positions=[carbon, carbon + 1.22 * first,
                         carbon + 1.22 * (math.cos(bend) * first + math.sin(bend) * second)])
        yield fragment, [contact(0, support, dc), contact(1, support, do)], normal, f"CO_single_bent{co2_angle_deg:g}"


def _molecular_co2_states(parent, metals, settings, *, neighbor_context=None):
    states = []
    if not metals:
        return states
    eligible_metals = _interface_metal_sites(parent.atoms, settings)
    frames = {}
    def frame_for(support, angle):
        if support not in frames:
            frames[support] = _local_frame(parent, support)
        tangent, across, normal = frames[support]
        radians = math.radians(angle)
        return (math.cos(radians) * tangent + math.sin(radians) * across,
                -math.sin(radians) * tangent + math.cos(radians) * across, normal)
    for anchor in metals:
        nearby = [i for i in eligible_metals if i != anchor and parent.origins[i] == "input_slab"]
        nearby.sort(key=lambda i: (round(distance(parent.atoms, anchor, i), 8), i))
        for mode in settings.co2_binding_modes:
            if mode in {"C_bound", "side_on_CO"}:
                variants = [(bend, 0.0, f"bend{bend:g}") for bend in settings.co2_bend_angles_deg]
            elif mode == "O_bound":
                variants = [(180.0, tilt, f"approach{tilt:g}") for tilt in settings.co2_o_approach_tilts_deg]
            else:
                variants = [(180.0, 0.0, "flat")]
            angles = settings.azimuths
            for bend, approach_tilt, variant in variants:
                for orientation, angle in enumerate(angles):
                    supports = [anchor]
                    occupied = (neighbor_context is not None or parent.kind == "water_ads"
                                or parent.metadata.get("water_count", 0) or parent.metadata.get("surface_oh_indices"))
                    if occupied:
                        supports.extend(nearby)
                    chosen = None
                    for support in supports:
                        for fragment, contacts, normal, pose in _co2_pose_options(parent, support, mode, angle,
                                frame=frame_for(support, angle), eligible_metals=eligible_metals,
                                co2_angle_deg=bend, o_approach_tilt_deg=approach_tilt):
                            if _molecular_clearance(parent.atoms, fragment):
                                atoms, origins, ids = _append(parent, fragment, "feed_CO2")
                                if _safe_seed(atoms, len(parent.atoms)):
                                    chosen = support, atoms, origins, ids, contacts, normal, pose
                                    break
                        if chosen is not None:
                            break
                    if chosen is None:
                        continue
                    support, atoms, origins, ids, contacts, normal, pose = chosen
                    context = neighbor_context or ("OH" if parent.metadata.get("surface_oh_indices") else "water")
                    seed = (("molecular_flat" if mode == "flat_control" else f"molecular_{mode}")
                            if support == anchor and neighbor_context is None else f"molecular_neighboring_{context}")
                    code = f"co2_m{anchor}_a{orientation}" + ("" if mode == "flat_control" else f"_{mode}_{variant}")
                    if neighbor_context:
                        code = f"co2_oh_m{anchor}_a{orientation}_{mode}_{variant}"
                    metadata = _pose_metadata(mode, ids, contacts, normal, pose,
                        binding_seed=seed, azimuth_deg=angle, co2_support_anchor_index=support,
                        co2_angle_deg=float(bend), co2_angle_reference="O-C-O internal angle",
                        molecular_orientation_sampling="all requested azimuths and bends/approach tilts on each matched parent")
                    if mode == "O_bound":
                        metadata["co2_o_approach_tilt_deg"] = float(approach_tilt)
                        metadata["co2_metal_O_C_angle_deg"] = float(180.0 - approach_tilt)
                    if support != anchor or neighbor_context:
                        metadata["occupied_metal_index"] = anchor
                    if parent.kind == "oh_ads":
                        metadata.update(oh_o_index=parent.metadata["oh_o_index"], oh_h_index=parent.metadata["oh_h_index"])
                    states.append(_child(parent, atoms, origins, "co2_ads", code, {"CO2": 1.}, support, ids, **metadata))
    return states


def _oriented_water(position, normal, tangent, tilt=0.0):
    """Bisector-oriented water used only for the H-bond acceptor proposal."""
    angle, half = math.radians(tilt), math.radians(52.25)
    bisector = math.cos(angle) * normal + math.sin(angle) * tangent
    lateral = math.cos(angle) * tangent - math.sin(angle) * normal
    return Atoms("OHH", positions=[position,
        position + .958 * (math.cos(half) * bisector + math.sin(half) * lateral),
        position + .958 * (math.cos(half) * bisector - math.sin(half) * lateral)])


def _water_plane_oriented(position, normal, tangent, plane_tilt=0.0):
    """Rotate the added H-O-H plane from the local tangent plane about O.

    A zero tilt puts both O-H bonds in the tangent plane. Positive tilts turn
    the molecular bisector outward while preserving the 104.5 degree internal
    angle and both 0.958 A O-H distances. The support is never transformed.
    """
    angle, half = math.radians(plane_tilt), math.radians(52.25)
    bisector = math.cos(angle) * tangent + math.sin(angle) * normal
    lateral = _unit(np.cross(normal, tangent))
    return Atoms("OHH", positions=[position,
        position + .958 * (math.cos(half) * bisector + math.sin(half) * lateral),
        position + .958 * (math.cos(half) * bisector - math.sin(half) * lateral)])


def _water_adsorption_states(parent, oxygens, metals, settings, *, only_modes=None):
    modes = settings.water_binding_modes if only_modes is None else only_modes
    states = []
    def append(fragment, mode, anchor, contact, direction, code, **extra):
        if not _molecular_clearance(parent.atoms, fragment):
            return False
        atoms, origins, ids = _append(parent, fragment, "water_reservoir")
        if not _safe_seed(atoms, len(parent.atoms)):
            return False
        metadata = _pose_metadata(mode, ids, [contact], direction, code,
                                  water_indices=list(ids), **extra)
        if parent.kind == "oh_ads":
            metadata.update(oh_o_index=parent.metadata["oh_o_index"], oh_h_index=parent.metadata["oh_h_index"],
                            surface_oh_indices=[parent.metadata["oh_o_index"]], oh_support_metal_index=parent.anchor_index)
        states.append(_child(parent, atoms, origins, "water_ads", code, {"H2O": 1.}, anchor, **metadata))
        return True
    if "water_O_bound" in modes:
        for metal in metals:
            tangent, _, normal = _local_frame(parent, metal, settings.azimuths[0])
            target = _metal_distance(parent.atoms, metal, "O", .20, 2.25)
            position = parent.atoms.positions[metal] + target * normal
            for tilt in settings.water_plane_tilts_deg:
                append(_water_plane_oriented(position, normal, tangent, tilt), "water_O_bound", metal,
                       {"guest_local": 0, "host_atom": metal, "interaction_type": "coordination",
                        "target_distance_A": target}, normal, f"water_m{metal}_plane{tilt:g}",
                       water_plane_tilt_deg=float(tilt), water_plane_tilt_reference="local_tangent_plane",
                       water_internal_angle_deg=104.5, water_OH_distance_A=.958)
    selected_o = list(dict.fromkeys(oxygens))[:settings.max_sites]
    if "water_H_donor" in modes:
        for oxygen in selected_o:
            tangent, _, normal = _local_frame(parent, oxygen, settings.azimuths[0])
            has_h = bool(_attached_h(parent.atoms, oxygen))
            directions = [_unit(.65 * normal + sign * .76 * tangent) for sign in (1, -1)]
            if not has_h:
                directions.insert(0, normal)
            for variant, direction in enumerate(directions):
                first_h = parent.atoms.positions[oxygen] + 1.8 * direction
                position = first_h + .958 * direction
                lateral = _unit(tangent - np.dot(tangent, direction) * direction)
                bond = math.radians(104.5)
                fragment = Atoms("OHH", positions=[position, first_h,
                    position + .958 * (-math.cos(bond) * direction + math.sin(bond) * lateral)])
                if append(fragment, "water_H_donor", oxygen,
                          {"guest_local": 1, "host_atom": oxygen, "interaction_type": "hydrogen_bond",
                           "target_distance_A": 1.8, "donor_local": 0, "hydrogen_local": 1,
                           "acceptor_atom": oxygen}, direction, f"water_Hdonor_o{oxygen}_v{variant}"):
                    break
    if "water_H_acceptor" in modes:
        for oxygen in selected_o:
            hydrogens = _attached_h(parent.atoms, oxygen)
            if len(hydrogens) != 1:
                continue
            hydrogen = hydrogens[0]
            direction = _unit(displacement(parent.atoms, parent.atoms.positions[oxygen], parent.atoms.positions[hydrogen]))
            tangent, _, normal = _local_frame(parent, oxygen, settings.azimuths[0])
            if np.dot(direction, normal) <= .2:
                continue
            tangent = _unit(tangent - np.dot(tangent, direction) * direction)
            position = parent.atoms.positions[hydrogen] + 1.8 * direction
            append(_oriented_water(position, direction, tangent), "water_H_acceptor", oxygen,
                   {"guest_local": 0, "host_atom": hydrogen, "interaction_type": "hydrogen_bond",
                    "target_distance_A": 1.8, "donor_atom": oxygen, "hydrogen_atom": hydrogen,
                    "acceptor_local": 0}, direction, f"water_Hacceptor_o{oxygen}_h{hydrogen}",
                   hydrogen_bond_surface_oxygen=oxygen)
    return states


def _attached_h(atoms, oxygen_index, distances=None):
    return [i for i, a in enumerate(atoms) if a.symbol == "H"
            and (distances[oxygen_index, i] if distances is not None else distance(atoms, oxygen_index, i)) < 1.25]


def _distance_matrix(atoms):
    return get_distances(atoms.positions, cell=atoms.cell,
                         pbc=[bool(atoms.pbc[0]), bool(atoms.pbc[1]), False])[1]


def _safe_seed(atoms, original_n, distances=None):
    # Check added atoms against all previous atoms. Original slab contacts are
    # validated separately by SAGE; do not discard them based on this heuristic.
    distances = _distance_matrix(atoms) if distances is None else distances
    radii = covalent_radii[atoms.numbers]
    cutoffs = np.maximum(0.52, 0.48 * (radii[:, None] + radii[None, :]))
    mask = np.tril(np.ones((len(atoms), len(atoms)), dtype=bool), k=-1)
    mask[:original_n, :] = False
    return not bool(np.any(distances[mask] < cutoffs[mask]))


def _append(parent, fragment, origin):
    atoms = parent.atoms.copy()
    start = len(atoms)
    atoms += fragment
    return atoms, parent.origins + [origin] * len(fragment), tuple(range(start, len(atoms)))


def _water(position, azimuth=0.0):
    u, v = _axes(azimuth, 0.0)
    # H-O-H = 104.5 degrees; both H point into the vacuum hemisphere.
    half = math.radians(52.25)
    p = np.asarray(position)
    return Atoms("OHH", positions=[p, p + 0.958 * (math.cos(half) * u + math.sin(half) * v),
                                   p + 0.958 * (math.cos(half) * u - math.sin(half) * v)])


def _child(parent, atoms, origins, kind, code, additions, anchor=None, co2=(), **metadata):
    inherited = {key: parent.metadata[key] for key in INTERFACE_METADATA_KEYS if key in parent.metadata}
    inherited.update(metadata)
    return CaptureCandidate(
        f"{parent.candidate_id}.{code}", atoms, kind, parent.background_id,
        parent_id=parent.candidate_id, additions=dict(additions), anchor_index=anchor,
        co2_indices=co2, origins=origins, requested_coverage=parent.requested_coverage,
        actual_added_coverage=parent.actual_added_coverage, metadata=inherited,
    )


def _water_rotation(rng):
    """A seeded uniform molecular rotation, without a new scipy dependency."""
    w, x, y, z = (q := rng.normal(size=4)) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _water_clearance(atoms, fragment):
    """Reject contacts in the XY periodic cell, including skew-cell images."""
    distances = get_distances(fragment.positions, atoms.positions, cell=atoms.cell,
                             pbc=[bool(atoms.pbc[0]), bool(atoms.pbc[1]), False])[1]
    radii = covalent_radii[fragment.numbers, None] + covalent_radii[atoms.numbers][None, :]
    minimum = np.maximum(0.75, 0.70 * radii)
    for i, first in enumerate(fragment):
        for j, second in enumerate(atoms):
            if first.symbol == second.symbol == "O":
                minimum[i, j] = max(minimum[i, j], 2.15)
            elif {first.symbol, second.symbol} == {"O", "H"}:
                minimum[i, j] = max(minimum[i, j], 1.30)
            elif first.symbol == second.symbol == "H":
                minimum[i, j] = max(minimum[i, j], 0.80)
    return bool(np.all(distances >= minimum))


def build_interface_water_layer(parent, count, settings, variant=0):
    """Pack exactly ``count`` molecular waters into a bounded surface region.

    The count/depth define an explicit loading, not a KOH concentration or an
    equilibrated liquid. No atom is deleted and no OH/electrode charge assigned.
    """
    if type(count) is not int or not 1 <= count <= 128:
        raise ValueError("Explicit water count must be an integer between 1 and 128.")
    if type(variant) is not int or not 0 <= variant < settings.water_variants:
        raise ValueError("Water variant is outside the requested independent arrangements.")
    heavy = [i for i, origin in enumerate(parent.origins)
             if origin == "input_slab" and parent.atoms[i].symbol != "H"]
    top = max(float(parent.atoms.positions[i, 2]) for i in heavy)
    lower = top + settings.water_height_A
    upper = lower + settings.water_depth_A
    if upper + 1.0 >= float(parent.atoms.cell[2, 2]) - 1.0:
        raise ValueError("The explicit water region exceeds the available top vacuum. Increase Z vacuum or reduce layer height/depth.")
    # The same water seed is shared across dry/OH backgrounds. Rejection still
    # responds to each actual parent; OH is never placed through a water atom.
    seed = np.random.SeedSequence([settings.water_seed, count, variant])
    rng = np.random.default_rng(seed)
    atoms, origins = parent.atoms.copy(), list(parent.origins)
    molecule_indices = []
    for index in range(count):
        for attempt in range(400):
            fractional = rng.random(2)
            position = fractional[0] * atoms.cell[0] + fractional[1] * atoms.cell[1]
            position[2] = lower + rng.random() * settings.water_depth_A
            water = _water(position)
            basis = np.column_stack(_surface_basis(atoms))
            water.positions = (water.positions - position) @ _water_rotation(rng).T @ basis.T + position
            if not _water_clearance(atoms, water):
                continue
            start = len(atoms)
            atoms += water
            origins.extend([f"interface_water_{index}"] * 3)
            molecule_indices.append([start, start + 1, start + 2])
            break
        else:
            raise ValueError(f"Cannot pack {count} waters without short periodic contacts; placed {index}. Increase layer volume or reduce water count.")
    area = float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))
    metadata = {
        "environment_type": "wet", "dry_parent_id": parent.candidate_id,
        "water_count": count, "water_variant": variant, "water_seed": settings.water_seed,
        "water_height_A": settings.water_height_A, "water_depth_A": settings.water_depth_A,
        "water_molecule_indices": molecule_indices, "water_layer_z_bounds_A": [lower, upper],
        "surface_top_z_A": top,
        "water_loading_g_cm3": count * 18.01528 / (0.602214076 * area * settings.water_depth_A),
    }
    return atoms, origins, metadata


def _interface_metal_sites(atoms, settings):
    """Require room for an outward O probe, not just a depth-selected metal.

    A second-layer atom of a close-packed metal may pass the legacy projected
    exposure test, yet a +Z OH seed would sit inside the top metal layer.
    """
    sites = []
    minimum = 0.85 * (covalent_radii[8] + covalent_radii[atoms.numbers])
    for index in exposed_indices(atoms, depth=settings.surface_depth_A):
        # Keep the 2 Å probe when it clears its own site. Use the actual
        # O-bound CO2 seed distance when that probe is inside a larger ion.
        height = _metal_distance(atoms, index, "O", .15) if minimum[index] > 2.0 else 2.0
        probe = atoms.positions[index] + [0.0, 0.0, height]
        distances = get_distances(np.asarray([probe]), atoms.positions, cell=atoms.cell,
                                 pbc=[bool(atoms.pbc[0]), bool(atoms.pbc[1]), False])[1][0]
        if np.all(distances >= minimum):
            sites.append(index)
    return sites


def _interface_surface_backgrounds(base, oxide_backgrounds, oxygen_all, settings):
    """Keep oxide protonation and metal OH adsorption as distinct definitions."""
    backgrounds = list(oxide_backgrounds)
    if not oxygen_all and settings.include_adsorbed_oh:
        metals = _interface_metal_sites(base.atoms, settings)
        base.metadata["interface_OH_eligible_metal_indices"] = list(metals)
        base.metadata["interface_OH_site_definition"] = "exposed metal with outward O probe clearance >= 0.85 * covalent-radius sum"
        seen = set()
        for requested in sorted(set(settings.surface_oh_coverages)):
            if requested == 0 or not metals:
                continue
            count = min(len(metals), max(1, int(math.ceil(requested * len(metals)))))
            for variant in range(settings.max_backgrounds):
                if variant == 0:
                    sites = tuple(_select_sites(base.atoms, metals, count))
                else:
                    rng = np.random.default_rng(np.random.SeedSequence([settings.water_seed, count, variant, 17]))
                    sites = tuple(sorted(int(i) for i in rng.choice(metals, count, replace=False)))
                if sites in seen:
                    continue
                seen.add(sites)
                atoms, origins = base.atoms.copy(), list(base.origins)
                oh_indices = []
                for metal in sites:
                    p = atoms.positions[metal] + [0.0, 0.0, 2.0]
                    oh_indices.append(len(atoms))
                    atoms += Atoms("OH", positions=[p, p + [0.0, 0.0, 0.99]])
                    origins.extend(["water_derived_OH"] * 2)
                if not _safe_seed(atoms, len(base.atoms)):
                    continue
                oh = _child(base, atoms, origins, "interface_background", f"interface_oh{count}_v{variant}_" + hashlib.sha256(json.dumps(sites).encode()).hexdigest()[:8],
                            {"H2O": float(count), "H2": -0.5 * count},
                            surface_oh_indices=oh_indices, hydroxylation_mode="metal_OH_adsorption",
                            requested_surface_oh_coverage=requested,
                            actual_surface_oh_coverage=count / len(metals), metal_oh_anchor_indices=list(sites))
                oh.background_id = oh.candidate_id
                oh.requested_coverage = requested
                oh.actual_added_coverage = count / len(metals)
                backgrounds.append(oh)
    if not oxygen_all and settings.include_adsorbed_oxygen:
        metals = _interface_metal_sites(base.atoms, settings)
        seen = set()
        for requested in sorted(set(settings.surface_oh_coverages)):
            if requested == 0 or not metals:
                continue
            count = min(len(metals), max(1, int(math.ceil(requested * len(metals)))))
            for variant in range(settings.max_backgrounds):
                if variant == 0:
                    sites = tuple(_select_sites(base.atoms, metals, count))
                else:
                    rng = np.random.default_rng(np.random.SeedSequence([settings.water_seed, count, variant, 17]))
                    sites = tuple(sorted(int(i) for i in rng.choice(metals, count, replace=False)))
                if sites in seen:
                    continue
                seen.add(sites)
                atoms, origins = base.atoms.copy(), list(base.origins)
                oxygen_indices = []
                for metal in sites:
                    oxygen_indices.append(len(atoms))
                    atoms += Atoms("O", positions=[atoms.positions[metal] + [0.0, 0.0, 2.0]])
                    origins.append("water_derived_O")
                if not _safe_seed(atoms, len(base.atoms)):
                    continue
                oxygen = _child(base, atoms, origins, "interface_background",
                    f"interface_o{count}_v{variant}_" + hashlib.sha256(json.dumps(sites).encode()).hexdigest()[:8],
                    {"H2O": float(count), "H2": -float(count)},
                    surface_o_indices=oxygen_indices, oxidation_mode="metal_O_adsorption",
                    requested_surface_o_coverage=requested,
                    actual_surface_o_coverage=count / len(metals), metal_o_anchor_indices=list(sites))
                oxygen.background_id = oxygen.candidate_id
                oxygen.requested_coverage = requested
                oxygen.actual_added_coverage = count / len(metals)
                backgrounds.append(oxygen)
    for parent in backgrounds:
        native_oh = [o for o in oxygen_all if _attached_h(parent.atoms, o)]
        oh_indices = list(dict.fromkeys(native_oh + parent.metadata.get("surface_oh_indices", [])))
        parent.metadata.update(
            interface_comparison=True, environment_id=parent.candidate_id, environment_type="dry",
            water_count=0, water_variant=0, water_seed=settings.water_seed, water_molecule_indices=[],
            surface_oh_indices=oh_indices, surface_o_indices=parent.metadata.get("surface_o_indices", []),
            hydroxylation_mode=parent.metadata.get("hydroxylation_mode", "lattice_O_protonation" if parent.kind == "protonated_surface" else "input_surface"),
            requested_surface_oh_coverage=parent.metadata.get("requested_surface_oh_coverage", 0.0),
            actual_surface_oh_coverage=parent.metadata.get("actual_surface_oh_coverage", 0.0),
            interface_model_scope="local_surface_environment; no KOH concentration, pH or equilibrium coverage assigned",
        )
    return backgrounds


def _interface_hydrogen_states(parent, oxygens, metals, settings):
    states = []
    if not settings.include_hydrogen:
        return states
    for anchor in list(dict.fromkeys(oxygens + metals)):
        if parent.atoms[anchor].symbol == "O" and _attached_h(parent.atoms, anchor):
            continue
        is_oxygen = parent.atoms[anchor].symbol == "O"
        p = parent.atoms.positions[anchor] + [0, 0, 0.99 if is_oxygen else 1.6]
        atoms, origins, ids = _append(parent, Atoms("H", positions=[p]), "hydrogen_reservoir")
        if _safe_seed(atoms, len(parent.atoms)):
            states.append(_child(parent, atoms, origins, "surface_h", f"h_probe_{anchor}", {"H2": 0.5}, anchor,
                                 h_index=ids[0], hydrogen_seed="O-H" if is_oxygen else "metal-H",
                                 oxidation_state_assignment="not_assigned"))
    return states


def _interface_reactive_targets(parent, oxygens, settings):
    """Use reviewed O sites; retain explicitly added/protonated O before them.

    Native host OH remains in the atoms and provenance, but must not consume
    the whole site budget before the representative O sites are considered.
    """
    recorded = list(dict.fromkeys(parent.metadata.get("surface_oh_indices", [])
                                 + parent.metadata.get("surface_o_indices", [])))
    modified = list(parent.metadata.get("protonated_o_indices", []))
    for origin in parent.origins:
        if origin.startswith("surface_proton_O"):
            suffix = origin[len("surface_proton_O"):]
            if suffix.isdigit():
                modified.append(int(suffix))
    modified.extend(index for index in recorded
                    if parent.origins[index] != "input_slab")
    return list(dict.fromkeys(modified + list(oxygens) + recorded))[:settings.max_sites]


def _interface_candidates(base, backgrounds, oxygen_all, oxygens, metals, settings):
    if not oxygen_all:
        metals = _select_sites(base.atoms, _interface_metal_sites(base.atoms, settings), settings.max_sites)
    dry = _interface_surface_backgrounds(base, backgrounds, oxygen_all, settings)
    environments = list(dry)
    if settings.include_water:
        for parent in dry:
            for count in sorted(set(settings.water_counts)):
                for variant in range(settings.water_variants):
                    atoms, origins, metadata = build_interface_water_layer(parent, count, settings, variant)
                    wet = _child(parent, atoms, origins, "interface_background", f"water{count}_s{settings.water_seed}_v{variant}",
                                 {"H2O": float(count)}, **metadata)
                    wet.metadata["environment_id"] = wet.candidate_id
                    environments.append(wet)
    candidates = []
    for parent in environments:
        candidates.append(parent)
        targets = _interface_reactive_targets(parent, oxygens, settings)
        children = _co2_states(parent, targets, metals, settings)
        parent.metadata["initial_CO2_candidate_count"] = len(children)
        candidates.extend(children)
        candidates.extend(_interface_hydrogen_states(parent, targets, metals, settings))
    if settings.include_extended_intermediates and settings.include_water:
        # Append the existing single-water parents, rather than consuming an
        # arbitrary spectator molecule from a many-water background. Existing
        # dry/wet candidates, their order, and spectator-water gates stay intact.
        for parent in dry:
            targets = _interface_reactive_targets(parent, oxygens, settings)
            for water in _water_adsorption_states(parent, targets, metals, settings):
                water.metadata.update(reactive_single_water=True,
                                      reactive_water_indices=list(water.metadata["water_indices"]),
                                      reactive_water_count=1,
                                      environment_type="reactive_single_water",
                                      environment_id=water.candidate_id,
                                      dry_parent_id=parent.candidate_id)
                candidates.append(water)
                candidates.extend(_co2_states(water, targets, metals, settings))
    return _finalize_capture_candidates(candidates, base, settings)


def _molecular_clearance(parent_atoms, fragment):
    """Keep independent molecules separate; covalent reaction seeds use other gates.

    The generic short-contact check permits forming C-O bonds. That is useful
    for carbonate insertion, but cannot distinguish a molecular coadsorbate
    from one accidentally inserted into an existing OH or water molecule.
    """
    if not _water_clearance(parent_atoms, fragment):
        return False
    distances = get_distances(fragment.positions, parent_atoms.positions,
                             cell=parent_atoms.cell,
                             pbc=[bool(parent_atoms.pbc[0]), bool(parent_atoms.pbc[1]), False])[1]
    minimum = {frozenset(("C", "O")): 1.90,
               frozenset(("C", "H")): 1.50,
               frozenset(("C",)): 1.80}
    for i, first in enumerate(fragment):
        for j, second in enumerate(parent_atoms):
            if distances[i, j] < minimum.get(frozenset((first.symbol, second.symbol)), 0.0):
                return False
            if (first.symbol in {"C", "O"} and second.symbol not in NONMETALS
                    and distances[i, j] < .85 * (covalent_radii[first.number] + covalent_radii[second.number])):
                return False
    return True


def _co2_oh_coadsorption_states(parent, settings):
    """Intact OH coadsorption shares the same declared molecular pose registry."""
    return _molecular_co2_states(parent, [parent.anchor_index], settings, neighbor_context="OH")


def _carbonic_acid_states(parent, settings):
    """Tracked CO2 insertion into one intact molecular-water parent.

    Reuse the existing carbonate C-O geometry and move one of that water's
    SAME H atoms. This is a neutral H2CO3-like initial endpoint proposal, not a
    solvent proton-transfer path or a claim of stable carbonic acid capture.
    """
    if (not settings.include_extended_intermediates or not settings.include_water
            or parent.kind != "water_ads" or parent.metadata.get("water_count", 0)
            or parent.metadata.get("water_molecule_indices")):
        return []
    water = parent.metadata.get("water_indices", [])
    if (len(water) != 3 or len(set(water)) != 3
            or any(type(i) is not int or not 0 <= i < len(parent.atoms) for i in water)
            or [parent.atoms[i].symbol for i in water] != ["O", "H", "H"]):
        return []
    anchor, *hydrogens = water
    if set(_attached_h(parent.atoms, anchor)) != set(hydrogens):
        return []
    constrained = set()
    for constraint in parent.atoms.constraints:
        if not hasattr(constraint, "get_indices"):
            # Do not bypass an unrecognized user constraint to move a proton.
            return []
        constrained.update(int(i) for i in np.asarray(constraint.get_indices()).ravel())
    states = []
    for orientation, angle in enumerate(settings.azimuths):
        u, v = _surface_axes(parent.atoms, angle)
        c = parent.atoms.positions[anchor] + 1.44 * u
        fragment = Atoms("COO", positions=[c, c + 1.28 * (0.5 * u + math.sqrt(3) / 2 * v),
                                           c + 1.28 * (0.5 * u - math.sqrt(3) / 2 * v)])
        for donor in hydrogens:
            if donor in constrained:
                continue
            atoms, origins, ids = _append(parent, fragment, "feed_CO2")
            acceptor = ids[1]
            atoms.positions[donor] = atoms.positions[acceptor] + 0.99 * u
            if not _safe_seed(atoms, len(parent.atoms)):
                continue
            candidate = _child(parent, atoms, origins, "carbonic_acid_seed",
                f"carbonic_water_o{anchor}_h{donor}_a{orientation}", {"CO2": 1.0}, anchor, ids,
                incorporated_water_o=anchor, transferred_h_index=donor,
                proton_origin=origins[donor], proton_donor_o_index=anchor,
                proton_acceptor_o_index=acceptor, reactive_single_water=True,
                reactive_water_indices=list(water), reactive_water_count=1,
                preview_support_anchor_index=parent.metadata.get("oh_support_metal_index", parent.anchor_index),
                azimuth_deg=angle, intermediate_scope="neutral_single_water_insertion_endpoint; no proton-transfer path",
                oxidation_state_assignment="not_assigned")
            qa = classify_capture_geometry(candidate, atoms)
            # Do not turn a crowded insertion into an intentional C-H product
            # or incorporate an unrelated surface proton into this proposal.
            if (qa["geometry_valid"] and qa["classification"] == "carbonic_acid_like"
                    and set(qa["group_h_indices"]) == set(hydrogens)
                    and set(qa["carbon_o_indices"]) == {anchor, ids[1], ids[2]}):
                states.append(candidate)
    return states


def _co2_states(parent, oxygen_indices, metal_indices, settings):
    states = _molecular_co2_states(parent, metal_indices, settings)
    for anchor in oxygen_indices:
        bound_h = _attached_h(parent.atoms, anchor)
        # Two protons on the same O correspond to water, not a surface OH site.
        if len(bound_h) > 1:
            continue
        donors = bound_h[:1]
        if not donors and settings.include_proton_transfer:
            donors = [h for h, atom in enumerate(parent.atoms) if atom.symbol == "H"
                      and any(distance(parent.atoms, h, o) < 1.25 and distance(parent.atoms, anchor, o) < 4.0
                              for o in oxygen_indices if o != anchor)]
            donors = donors[:1]
        reactive_angles = settings.azimuths[:1] if parent.kind == "water_ads" else settings.azimuths
        for orientation, angle in enumerate(reactive_angles):
            u, v = _surface_axes(parent.atoms, angle)
            o = parent.atoms.positions[anchor]
            c = o + 1.44 * u
            fragment = Atoms("COO", positions=[c, c + 1.28 * (0.5 * u + math.sqrt(3) / 2 * v),
                                               c + 1.28 * (0.5 * u - math.sqrt(3) / 2 * v)])
            # A protonated reactive O gets an insertion seed with that SAME H
            # transferred to a feed-derived O. No new H or third O is added.
            if not bound_h:
                atoms, origins, ids = _append(parent, fragment, "feed_CO2")
                if _safe_seed(atoms, len(parent.atoms)):
                    states.append(_child(parent, atoms, origins, "carbonate_seed", f"carbonate_o{anchor}_a{orientation}",
                                         {"CO2": 1.0}, anchor, ids, incorporated_surface_o=anchor, azimuth_deg=angle))
            for donor in donors:
                atoms, origins, ids = _append(parent, fragment, "feed_CO2")
                acceptor = ids[1]
                atoms.positions[donor] = atoms.positions[acceptor] + 0.99 * u
                if _safe_seed(atoms, len(parent.atoms)):
                    states.append(_child(parent, atoms, origins, "bicarbonate_seed", f"bicarbonate_o{anchor}_h{donor}_a{orientation}",
                                         {"CO2": 1.0}, anchor, ids, incorporated_surface_o=anchor,
                                         transferred_h_index=donor, proton_origin=origins[donor], azimuth_deg=angle))
    states.extend(_carbonic_acid_states(parent, settings))
    return states


def generate_capture_candidates(slab: Atoms, settings: CaptureSettings | None = None):
    settings = settings or CaptureSettings()
    settings.validate()
    validate_slab(slab)
    base_atoms = slab.copy()
    # CIF symmetry/occupancy arrays cease to describe a structure after adding
    # H/CO2/H2O. Keep explicit atoms and the provenance map instead.
    base_atoms.info.pop("occupancy", None)
    base_atoms.info.pop("spacegroup", None)
    base_atoms.arrays.pop("spacegroup_kinds", None)
    base_atoms.set_pbc([True, True, True])
    prefix = structure_fingerprint(base_atoms)
    base = CaptureCandidate(f"{prefix}.base", base_atoms, "base", f"{prefix}.base",
                            origins=["input_slab"] * len(slab))
    oxygen_all, oxygens, metals = select_capture_sites(base_atoms, settings)
    eligible_oh = [o for o in oxygen_all if not _attached_h(base_atoms, o)]
    backgrounds = [base]
    seen_backgrounds = set()
    for requested in sorted(set(settings.coverages)):
        if requested == 0 or not eligible_oh:
            continue
        count = min(len(eligible_oh), max(1, int(math.ceil(requested * len(eligible_oh)))))
        for variant, sites in enumerate(islice(combinations(eligible_oh, count), settings.max_backgrounds)):
            if sites in seen_backgrounds:
                continue
            seen_backgrounds.add(sites)
            atoms = base.atoms.copy()
            origins = list(base.origins)
            for oxygen_index in sites:
                atoms += Atoms("H", positions=[atoms.positions[oxygen_index] + [0.0, 0.0, 0.99]])
                origins.append(f"surface_proton_O{oxygen_index}")
            if not _safe_seed(atoms, len(slab)):
                continue
            child = _child(base, atoms, origins, "protonated_surface", f"oh_{count}_v{variant}", {"H2": 0.5 * count},
                           protonated_o_indices=list(sites), oxidation_state_assignment="not_assigned")
            child.background_id = child.candidate_id
            child.requested_coverage = requested
            child.actual_added_coverage = count / len(eligible_oh)
            backgrounds.append(child)
    if settings.interface_comparison:
        return _interface_candidates(base, backgrounds, oxygen_all, oxygens, metals, settings)
    candidates = list(backgrounds)
    for bg in backgrounds:
        # The input slab remains a regeneration reference even if the user
        # requests only added-OH scenarios. Do not silently screen 0% too.
        if bg.kind == "base" and 0.0 not in settings.coverages:
            continue
        # Include each added OH O at least once, even when it is not among the
        # first top-layer O indices selected by the site budget.
        targets = list(dict.fromkeys(bg.metadata.get("protonated_o_indices", [])[:settings.max_sites] + oxygens))
        targets = targets[:settings.max_sites]
        candidates.extend(_co2_states(bg, targets, metals, settings))
        # H is a competing surface state and a possible precursor of capture.
        # Add one neutral H atom; its reservoir is a CHE proton/electron pair.
        # This construction does not assign Mn(III) or simulate electrode charge.
        for anchor in (targets + metals if settings.include_hydrogen else []):
            if anchor in targets and _attached_h(bg.atoms, anchor):
                continue
            is_oxygen = bg.atoms[anchor].symbol == "O"
            height = 0.99 if is_oxygen else 1.6
            atoms, origins, ids = _append(bg, Atoms("H", positions=[bg.atoms.positions[anchor] + [0, 0, height]]), "hydrogen_reservoir")
            if not _safe_seed(atoms, len(bg.atoms)):
                continue
            hydrogen = _child(bg, atoms, origins, "surface_h", f"h_{anchor}", {"H2": 0.5}, anchor,
                              h_index=ids[0], hydrogen_seed="O-H" if is_oxygen else "metal-H",
                              oxidation_state_assignment="not_assigned")
            candidates.append(hydrogen)
            if is_oxygen:
                candidates.extend(_co2_states(hydrogen, [anchor], [], settings))
        for metal in metals:
            if settings.include_adsorbed_oh:
                p = bg.atoms.positions[metal] + [0.0, 0.0, 2.0]
                oh_fragment = Atoms("OH", positions=[p, p + [0.0, 0.0, 0.99]])
                atoms, origins, ids = _append(bg, oh_fragment, "water_derived_OH")
                if _safe_seed(atoms, len(bg.atoms)) and _molecular_clearance(bg.atoms, oh_fragment):
                    oh = _child(bg, atoms, origins, "oh_ads", f"oh_m{metal}", {"H2O": 1.0, "H2": -0.5}, metal,
                                oh_o_index=ids[0], oh_h_index=ids[1], oh_support_metal_index=metal)
                    candidates.append(oh)
                    candidates.extend(_co2_oh_coadsorption_states(oh, settings))
                    candidates.extend(_co2_states(oh, [ids[0]], [], settings))
                    if settings.include_water and "water_H_acceptor" in settings.water_binding_modes:
                        for water in _water_adsorption_states(oh, [ids[0]], [], settings,
                                                              only_modes=("water_H_acceptor",)):
                            candidates.append(water)
                            candidates.extend(_co2_states(water, targets, metals, settings))
            if settings.include_water:
                # Water dissociation needs a local metal/O pair. Independently
                # budgeted representative O sites can lie far from this metal;
                # use the nearest exposed, unprotonated O for this paired state.
                near_o = [o for o in oxygen_all if not _attached_h(bg.atoms, o)
                          and distance(bg.atoms, metal, o) < 4.0]
                if near_o:
                    # CIF serialization can perturb symmetry-equivalent
                    # distances by ~1e-8 A. Resolve only sub-microangstrom
                    # ties by atom index rather than changing the paired site.
                    nearest = min(distance(bg.atoms, metal, o) for o in near_o)
                    oxygen = min(o for o in near_o if distance(bg.atoms, metal, o) <= nearest + 1e-6)
                    p = bg.atoms.positions[metal] + [0.0, 0.0, 2.0]
                    fragment = Atoms("OHH", positions=[p, p + [0.0, 0.0, 0.99], bg.atoms.positions[oxygen] + [0.0, 0.0, 0.99]])
                    atoms, origins, ids = _append(bg, fragment, "water_reservoir")
                    if _safe_seed(atoms, len(bg.atoms)):
                        split = _child(bg, atoms, origins, "water_dissociated", f"water_split_m{metal}_o{oxygen}",
                                       {"H2O": 1.0}, metal, water_indices=list(ids), protonated_o_indices=[oxygen],
                                       paired_oxygen_selection="nearest_unprotonated_surface_O",
                                       pair_distance_tie_tolerance_A=1e-6)
                        candidates.append(split)
                        candidates.extend(_co2_states(split, [oxygen, ids[0]], [], settings))
        if settings.include_water:
            for water in _water_adsorption_states(bg, targets, metals, settings):
                candidates.append(water)
                # Keep the exact water pose as the matched uptake reference.
                candidates.extend(_co2_states(water, targets, metals, settings))
    # H probes also use matched hydrated/OH parents. Probe free lattice O
    # anchors; an occupied metal/water bond is not seeded with a second H.
    # Existing capture placements and framework anchor set remain unchanged.
    for parent in (list(candidates) if settings.include_hydrogen else []):
        if parent.kind not in {"water_ads", "water_dissociated", "oh_ads"}:
            continue
        for anchor in oxygens:
            if _attached_h(parent.atoms, anchor):
                continue
            atoms, origins, ids = _append(parent, Atoms("H", positions=[parent.atoms.positions[anchor] + [0, 0, 0.99]]), "hydrogen_reservoir")
            if _safe_seed(atoms, len(parent.atoms)):
                candidates.append(_child(parent, atoms, origins, "surface_h", f"h_probe_o{anchor}", {"H2": 0.5}, anchor,
                                         h_index=ids[0], hydrogen_seed="O-H", hydrogen_context="hydrated_or_OH_parent",
                                         oxidation_state_assignment="not_assigned"))
    return _finalize_capture_candidates(candidates, base, settings)


def _finalize_capture_candidates(candidates, base, settings):
    """Apply the existing initial-geometry and parent-closure gates to both modes."""
    rejected = []
    accepted = []
    accepted_ids = set()
    for candidate in candidates:
        qa = classify_capture_geometry(candidate, candidate.atoms)
        declared_seed_valid = not candidate.metadata.get("intended_contacts") or qa.get("declared_contacts_retained", False)
        if not qa["geometry_valid"] or not declared_seed_valid or (candidate.parent_id and candidate.parent_id not in accepted_ids):
            rejected.append({"candidate_id": candidate.candidate_id, "kind": candidate.kind,
                             "classification": qa["classification"],
                             "reason": qa["reason"] or "Invalid initial geometry or parent."})
            continue
        accepted.append(candidate)
        accepted_ids.add(candidate.candidate_id)
    if not accepted or accepted[0].kind != "base":
        raise ValueError("The input slab has unphysical contacts. Prepare/relax the slab before generating capture states.")
    base.metadata["rejected_initial_seeds"] = rejected
    candidates = accepted
    if len(candidates) > settings.max_candidates:
        raise ValueError(f"{len(candidates)} candidates exceed the budget of {settings.max_candidates}. Reduce sites, OH backgrounds, or orientations.")
    ids = [c.candidate_id for c in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate capture candidate identifiers.")
    for candidate in candidates:
        candidate.atoms.set_array("capture_atom_id", np.arange(len(candidate.atoms), dtype=int))
    return candidates


def _interface_reacted_surface_species(candidate, atoms, distances, hydroxyls, oxygens):
    """Identify tracked surface atoms actually incorporated into the C group.

    A carbon-bearing candidate does not make every O/OH a reactant.  Preserve
    the spectator checks and exempt only an observed C-O incorporation or a
    tracked OH proton that has moved into the carbon group.  Initial OH/H
    provenance comes from the existing seed, not from a nearest-O reassignment
    in the relaxed structure.
    """
    if not candidate.co2_indices:
        return set(), set(), set()
    carbon, *feed_oxygen = candidate.co2_indices
    carbon_oxygen = {i for i, atom in enumerate(atoms)
                     if atom.symbol == "O" and distances[carbon, i] < 1.75}
    if not set(feed_oxygen).issubset(carbon_oxygen):
        return set(), set(), set()
    incorporated = carbon_oxygen.intersection(set(hydroxyls) | set(oxygens))
    group_h = {h for h, atom in enumerate(atoms) if atom.symbol == "H" and (
        distances[carbon, h] < 1.25
        or any(distances[o, h] < 1.25 for o in carbon_oxygen))}
    source_h = {o: set(_attached_h(candidate.atoms, o)) for o in hydroxyls}
    for o in hydroxyls:
        # Metal OH backgrounds are appended as tracked consecutive O,H pairs.
        h = o + 1
        if (h < len(candidate.atoms) and candidate.atoms[h].symbol == "H"
                and candidate.origins[o] == candidate.origins[h] == "water_derived_OH"):
            source_h[o].add(h)
        source_h[o].update(h for h, origin in enumerate(candidate.origins)
                           if origin == f"surface_proton_O{o}")
        if candidate.metadata.get("oh_o_index") == o:
            h = candidate.metadata.get("oh_h_index")
            if h is not None:
                source_h[o].add(h)
    transferred_from = {o for o, hydrogens in source_h.items()
                        if any(h in group_h and distances[o, h] >= 1.25 for h in hydrogens)}
    captured_h = {h for hydrogens in source_h.values() for h in hydrogens if h in group_h}
    return incorporated, transferred_from, captured_h


def _reactive_water_review(candidate, atoms, distances):
    """Observe the tracked single-water probe, allowing only measured reaction.

    Reactive water is deliberately separate from the spectator layer. Its empty
    ``water_molecule_indices`` must not make retention vacuously true. Reuse the
    existing molecular-water contact review; an insertion tag alone never
    exempts a missing or dissociated molecule from this check.
    """
    metadata = candidate.metadata
    if not metadata.get("reactive_single_water"):
        return {}
    water = metadata.get("reactive_water_indices", [])
    result = {"reactive_water_retained": False,
              "reactive_water_reaction_observed": False,
              "reactive_water_environment_accepted": False,
              "reactive_water_review_reason": "Tracked reactive water inventory is missing or changed."}
    if (metadata.get("reactive_water_count") != 1 or len(water) != 3 or len(set(water)) != 3
            or any(type(i) is not int or not 0 <= i < len(atoms) for i in water)
            or [atoms[i].symbol for i in water] != ["O", "H", "H"]):
        return result
    oxygen, *hydrogens = water
    attached = set(_attached_h(atoms, oxygen, distances))
    # The original H2O identity also excludes a shared/transferred proton or
    # a new C-O/C-H bond; two nearby H alone cannot waive an ambiguous adduct.
    unique_oh = all({i for i, atom in enumerate(atoms)
                     if atom.symbol == "O" and distances[h, i] < 1.25} == {oxygen}
                    for h in hydrogens)
    carbon_reaction = any(distances[oxygen, i] < 1.75
                          or any(distances[h, i] < 1.25 for h in hydrogens)
                          for i, atom in enumerate(atoms) if atom.symbol == "C")
    molecular = attached == set(hydrogens) and unique_oh and not carbon_reaction
    # A geometry-only view of the same molecule lets the existing water
    # classifier measure metal coordination and donor/acceptor H-bonds. It
    # does not add atoms, run a calculation, or alter the candidate metadata.
    water_probe = CaptureCandidate(candidate.candidate_id, candidate.atoms, "water_ads",
        candidate.background_id, anchor_index=candidate.anchor_index, origins=candidate.origins,
        metadata={"water_indices": list(water), "binding_mode": "water_O_bound",
                  "surface_oh_indices": metadata.get("surface_oh_indices", []),
                  "oh_o_index": metadata.get("oh_o_index")})
    attachment = _binding_mode_review(water_probe, atoms, distances)
    water_contact = attachment.get("final_binding_mode") in {
        "water_O_bound", "water_H_donor", "water_H_acceptor"}
    retained = bool(molecular and water_contact)
    reaction, reaction_contact = False, False
    if len(candidate.co2_indices) == 3:
        carbon, first, second = candidate.co2_indices
        feed = [carbon, first, second]
        feed_valid = (len(set(feed)) == 3 and not set(feed).intersection(water)
            and all(type(i) is int and 0 <= i < len(atoms) for i in feed)
            and [atoms[i].symbol for i in feed] == ["C", "O", "O"]
            and all(candidate.origins[i] == "feed_CO2" for i in feed))
        if feed_valid:
            group_o = {i for i, atom in enumerate(atoms)
                       if atom.symbol == "O" and distances[carbon, i] < 1.75}
            c_h = {i for i, atom in enumerate(atoms)
                   if atom.symbol == "H" and distances[carbon, i] < 1.25}
            h_by_o = {o: set(_attached_h(atoms, o, distances)) for o in group_o}
            group_h = set().union(*h_by_o.values()) if h_by_o else set()
            # Exactly the original O/H2 and feed C/O2 must form two O-H groups.
            # No swapped-in H, shared proton, extra O, or C-H product qualifies.
            reaction = bool(group_o == {oxygen, first, second} and not c_h
                and group_h == set(hydrogens) and len(h_by_o[oxygen]) == 1
                and sorted(len(h_by_o[o]) for o in (first, second)) == [0, 1]
                and all(sum(h in group for group in h_by_o.values()) == 1 for h in hydrogens))
            if reaction:
                metals = [i for i, atom in enumerate(atoms)
                          if candidate.origins[i] == "input_slab" and atom.symbol not in NONMETALS]
                surface_o = [i for i, atom in enumerate(atoms) if atom.symbol == "O" and i not in group_o
                             and (candidate.origins[i] == "input_slab"
                                  or i in metadata.get("surface_oh_indices", [])
                                  or i == metadata.get("oh_o_index"))]
                reaction_contact = any(distances[o, m] <= covalent_radii[8] + covalent_radii[atoms.numbers[m]] + .5
                                       for o in group_o for m in metals)
                reaction_contact = reaction_contact or any(
                    _hbond_geometry(atoms, donor, h, acceptor)[0]
                    for donor in group_o for h in h_by_o[donor] for acceptor in surface_o)
                reaction_contact = reaction_contact or any(
                    _hbond_geometry(atoms, donor, h, acceptor)[0]
                    for donor in surface_o for h in _attached_h(atoms, donor, distances) for acceptor in group_o)
    accepted = bool(retained or reaction and reaction_contact)
    return {"reactive_water_retained": retained,
            "reactive_water_molecular_identity_retained": bool(molecular),
            "reactive_water_surface_contact_retained": bool(water_contact),
            "reactive_water_reaction_observed": bool(reaction),
            "reactive_water_reaction_surface_contact_retained": bool(reaction_contact),
            "reactive_water_environment_accepted": accepted,
            "reactive_water_review_reason": ("" if accepted else
                "Tracked reactive water lost its original molecular identity or surface contact without a retained atom-matched carbonic-acid group.")}


def _interface_environment_review(candidate, atoms, distances):
    """Observe parent retention without mistaking CO2/OH reaction for failure."""
    metadata = candidate.metadata
    if not metadata.get("interface_comparison"):
        reactive = _reactive_water_review(candidate, atoms, distances)
        if reactive:
            accepted = reactive["reactive_water_environment_accepted"]
            return {**reactive, "environment_retained": accepted,
                    "spectator_water_retained": accepted,
                    "spectator_water_review_reason": reactive["reactive_water_review_reason"]}
        return {}
    waters = metadata.get("water_molecule_indices", [])
    oh = metadata.get("surface_oh_indices", [])
    oxygen = metadata.get("surface_o_indices", [])
    metals = [i for i, atom in enumerate(atoms)
              if candidate.origins[i] == "input_slab" and atom.symbol not in NONMETALS]
    def surface_bound(o):
        return any(distances[o, metal] <= covalent_radii[8] + covalent_radii[atoms.numbers[metal]] + .5
                   for metal in metals)
    bound_o = {o for o in set(oh) | set(oxygen) if surface_bound(o)}
    retained_o_ids = {o for o in oxygen if o in bound_o and not _attached_h(atoms, o, distances)}
    retained_oh_ids = {o for o in oh if o in bound_o and len(_attached_h(atoms, o, distances)) == 1}
    retained_o, retained_oh = len(retained_o_ids), len(retained_oh_ids)
    incorporated, transferred_from, captured_h = _interface_reacted_surface_species(
        candidate, atoms, distances, oh, oxygen)
    # A proton donor that is not itself in the carbon group must remain an
    # attached, deprotonated surface O.  Its detachment is not a proton-transfer
    # exemption.  Site migration while remaining attached is allowed.
    reacted_oh = set(oh).intersection(incorporated) | {
        o for o in transferred_from if o in bound_o and not _attached_h(atoms, o, distances)}
    hydrogenated_o = set()
    if candidate.kind == "surface_h" and candidate.anchor_index in oxygen:
        anchor, hydrogen = candidate.anchor_index, metadata.get("h_index")
        if (hydrogen is not None and 0 <= hydrogen < len(atoms) and atoms[hydrogen].symbol == "H"
                and anchor in bound_o and _attached_h(atoms, anchor, distances) == [hydrogen]):
            hydrogenated_o.add(anchor)
    reacted_o = set(oxygen).intersection(incorporated) | hydrogenated_o
    spectator_oh, spectator_o = set(oh) - reacted_oh, set(oxygen) - reacted_o
    lost_oh, lost_o = spectator_oh - retained_oh_ids, spectator_o - retained_o_ids
    spectator_surface_retained = not (lost_oh or lost_o)
    molecular = int(sum(len(_attached_h(atoms, ids[0], distances)) == 2 for ids in waters))
    top = metadata.get("surface_top_z_A", max(float(a.position[2]) for a in atoms if a.symbol != "H"))
    # A molecule can stay intact while escaping into the vacuum. Retain only
    # the declared initial water region plus a 2 A geometric review buffer;
    # this is not a physical binding-energy or direct-metal-coordination test.
    initial_upper = metadata.get("water_layer_z_bounds_A", [top, float(atoms.cell[2, 2]) - 3.0])[1]
    upper = min(float(initial_upper) + 2.0, float(atoms.cell[2, 2]) - 1.0)
    water_present = int(sum(top - 0.5 <= atoms.positions[ids[0], 2] <= upper for ids in waters))
    # Carbon-group chemistry exempts only its observed parent O/H reactants;
    # unrelated surface O/OH must retain identity and a surface contact.
    retained = water_present == len(waters) and spectator_surface_retained
    if not candidate.co2_indices:
        retained = retained and molecular == len(waters)
    reactive_water = _reactive_water_review(candidate, atoms, distances)
    reactive_retained = reactive_water.get("reactive_water_environment_accepted", True)
    retained = retained and reactive_retained
    spectator_water_retained = bool(water_present == len(waters) and molecular == len(waters)
                                    and reactive_retained)
    water_review_reason = ("" if water_present == len(waters) and molecular == len(waters)
                           else "Tracked water left the layer or changed molecular identity; use a separate balanced reaction comparison.")
    if not reactive_retained:
        water_review_reason = reactive_water["reactive_water_review_reason"]
    return {
        **reactive_water,
        "environment_id": metadata.get("environment_id"),
        "environment_type": metadata.get("environment_type"),
        "environment_retained": bool(retained),
        "environment_reference_parent": candidate.parent_id if candidate.co2_indices else None,
        "water_count": len(waters), "molecular_water_count": molecular,
        "water_layer_retained_count": water_present,
        "water_layer_review_bounds_A": [top - 0.5, upper],
        "spectator_water_retained": spectator_water_retained,
        "spectator_water_review_reason": water_review_reason,
        "water_dissociation_observed": molecular != len(waters),
        "surface_OH_requested_count": len(oh), "surface_OH_retained_count": retained_oh,
        "surface_OH_change_observed": retained_oh != len(oh),
        "surface_OH_reacted_indices": sorted(reacted_oh),
        "surface_OH_spectator_count": len(spectator_oh),
        "surface_OH_spectator_retained_count": len(spectator_oh & retained_oh_ids),
        "surface_OH_spectator_lost_indices": sorted(lost_oh),
        "surface_O_requested_count": len(oxygen), "surface_O_retained_count": retained_o,
        "surface_O_change_observed": retained_o != len(oxygen),
        "surface_O_reacted_indices": sorted(reacted_o),
        "surface_O_hydrogenated_indices": sorted(hydrogenated_o),
        "surface_O_spectator_count": len(spectator_o),
        "surface_O_spectator_retained_count": len(spectator_o & retained_o_ids),
        "surface_O_spectator_lost_indices": sorted(lost_o),
        "surface_oxygen_incorporated_in_carbon_indices": sorted(incorporated),
        "surface_OH_transferred_proton_donor_indices": sorted(transferred_from),
        "surface_OH_hydrogens_in_carbon_group_indices": sorted(captured_h),
        "spectator_surface_species_retained": spectator_surface_retained,
        "environment_review_scope": "local geometry; no pH, concentration, valence or solvent equilibrium assigned",
    }


def _carbonate_coordination_review(candidate, atoms, oxygen_indices, distances):
    """Describe observed O-metal contacts without changing capture eligibility."""
    metals = [i for i, atom in enumerate(atoms)
              if candidate.origins[i] == "input_slab" and atom.symbol not in NONMETALS]
    pairs = [[o, m] for o in oxygen_indices for m in metals
             if distances[o, m] <= covalent_radii[8] + covalent_radii[atoms.numbers[m]] + .5]
    bound_o = sorted({o for o, _ in pairs})
    bound_m = sorted({m for _, m in pairs})
    mode = ("unbound" if not bound_o else "bridging" if len(bound_m) > 1
            else "monodentate" if len(bound_o) == 1
            else "bidentate" if len(bound_o) == 2 else "multidentate")
    return {"carbonate_binding_mode": mode,
            "carbonate_denticity": len(bound_o),
            "carbonate_bound_oxygen_indices": bound_o,
            "carbonate_bound_metal_indices": bound_m,
            "carbonate_metal_contact_pairs": pairs,
            "carbonate_coordination_scope": "O-metal distance descriptor using existing radii+0.5A; no bond-order, charge or oxidation-state assignment"}


def classify_capture_geometry(candidate: CaptureCandidate, atoms: Atoms):
    valid = (len(atoms) == len(candidate.atoms)
             and atoms.get_chemical_symbols() == candidate.atoms.get_chemical_symbols()
             and np.isfinite(atoms.positions).all())
    result = {"geometry_valid": bool(valid), "classification": "reference_state", "stored_CO2": False,
              "proton_transfer": False, "reason": "", "carbon_o_indices": [], "carbon_h_indices": []}
    if not valid:
        return {**result, "classification": "invalid_structure", "reason": "Atom identity or coordinates changed invalidly."}
    # Relaxations that collapse atoms are excluded from ranking.
    distances = _distance_matrix(atoms)
    dist = lambda i, j: float(distances[i, j])
    if not _safe_seed(atoms, 0, distances):
        return {**result, "geometry_valid": False, "classification": "atom_collision", "reason": "Unphysical short contact."}
    result.update(_interface_environment_review(candidate, atoms, distances))
    result.update(_binding_mode_review(candidate, atoms, distances))
    if not candidate.co2_indices:
        if candidate.kind == "interface_background":
            result["classification"] = ("hydrated_interface" if candidate.metadata.get("water_count", 0)
                else "O_covered_interface" if candidate.metadata.get("surface_o_indices") else "OH_covered_interface")
            if not result.get("environment_retained", True):
                result["classification"] += "_reorganized"
        elif candidate.kind == "surface_h":
            h = candidate.metadata["h_index"]
            bound_o = [i for i, a in enumerate(atoms) if a.symbol == "O" and dist(h, i) < 1.25]
            bound_m = [i for i, a in enumerate(atoms) if a.symbol not in NONMETALS
                       and dist(h, i) < covalent_radii[1] + covalent_radii[a.number] + 0.25]
            paired_h = [i for i, a in enumerate(atoms) if i != h and a.symbol == "H" and dist(h, i) < 1.0]
            if paired_h:
                result["classification"] = "H2_formed"
            elif bound_o:
                result["classification"] = "surface_H_on_O"
            elif bound_m:
                result["classification"] = "surface_H_on_metal"
            else:
                result["classification"] = "hydrogen_detached"
            result["hydrogen_bound_to_indices"] = bound_o or bound_m
            result["hydrogen_site_changed"] = candidate.anchor_index not in (bound_o or bound_m)
            result["hydrogen_adsorbed"] = not paired_h and bool(bound_o or bound_m)
        elif candidate.kind == "protonated_surface":
            targets = candidate.metadata.get("protonated_o_indices", [])
            retained = sum(bool(_attached_h(atoms, o, distances)) for o in targets)
            result.update(classification="protonated_surface" if retained == len(targets) else "proton_relocated",
                          proton_transfer=retained != len(targets))
        elif candidate.kind in {"water_ads", "water_dissociated"}:
            water_ids = candidate.metadata.get("water_indices", [])
            water_o = water_ids[0]
            n_h = len(_attached_h(atoms, water_o, distances))
            solid_metals = [i for i, a in enumerate(atoms) if candidate.origins[i] == "input_slab" and a.symbol not in NONMETALS]
            coordinated = any(dist(water_o, i) <= covalent_radii[8] + covalent_radii[atoms.numbers[i]] + 0.5 for i in solid_metals)
            water_h = _attached_h(atoms, water_o, distances)
            hbonded = any(1.25 <= dist(h, i) <= 2.5 for h in water_h for i, a in enumerate(atoms)
                         if candidate.origins[i] == "input_slab" and a.symbol == "O")
            if candidate.metadata.get("binding_mode"):
                hbonded = bool(result.get("water_hbond_retained", False))
            if n_h >= 2:
                result["classification"] = "molecular_water" if coordinated or hbonded or result.get("water_hbond_retained", False) else "water_desorbed"
            else:
                result["classification"] = "dissociated_water" if coordinated else "water_fragments_relocated"
        elif candidate.kind == "oh_ads":
            oh_o = candidate.metadata["oh_o_index"]
            metals = [i for i, a in enumerate(atoms) if a.symbol not in NONMETALS]
            bound = any(dist(oh_o, m) <= covalent_radii[8] + covalent_radii[atoms.numbers[m]] + 0.5 for m in metals)
            result["classification"] = "surface_OH" if bound and _attached_h(atoms, oh_o, distances) else "OH_relocated_or_detached"
        return result
    carbon, feed_o1, feed_o2 = candidate.co2_indices
    oxygen_neighbors = [i for i, a in enumerate(atoms) if a.symbol == "O" and dist(carbon, i) < 1.75]
    hydrogen_neighbors = [i for i, a in enumerate(atoms) if a.symbol == "H" and dist(carbon, i) < 1.25]
    result.update(carbon_o_indices=oxygen_neighbors, carbon_h_indices=hydrogen_neighbors)
    if feed_o1 not in oxygen_neighbors or feed_o2 not in oxygen_neighbors:
        return {**result, "classification": "CO2_fragmented", "geometry_valid": False,
                "final_binding_mode": "CO2_fragmented", "adsorption_contact_retained": False,
                "reason": "A feed CO2 C-O bond is lost."}
    group_h = sorted({h for o in oxygen_neighbors for h in _attached_h(atoms, o, distances)})
    result["group_h_indices"] = group_h
    if hydrogen_neighbors:
        result["classification"] = "formate_like" if len(oxygen_neighbors) == 2 else "C_H_product_like"
    elif len(oxygen_neighbors) == 3:
        if len(group_h) <= 1:
            # A third O must belong to the parent, not an accidentally added
            # CO3 fragment. Verify connection to the original solid framework.
            incorporated = [o for o in oxygen_neighbors if o not in candidate.co2_indices]
            metals = [i for i, a in enumerate(atoms) if candidate.origins[i] == "input_slab" and a.symbol not in NONMETALS]
            framework_bound = any(dist(o, m) <= covalent_radii[8] + covalent_radii[atoms.numbers[m]] + 0.5
                                  for o in incorporated for m in metals)
            result.update(classification=("surface_bicarbonate" if group_h else "surface_carbonate") if framework_bound else "detached_carbonate_like",
                          stored_CO2=framework_bound)
        else:
            result["classification"] = "carbonic_acid_like"
    elif len(oxygen_neighbors) == 2:
        original = [i for i, origin in enumerate(candidate.origins) if origin == "input_slab" and atoms[i].symbol != "H"]
        bound = any(dist(a, b) <= covalent_radii[atoms.numbers[a]] + covalent_radii[atoms.numbers[b]] + 0.5
                    for a in candidate.co2_indices for b in original)
        vectors = [displacement(atoms, atoms.positions[carbon], atoms.positions[o]) for o in (feed_o1, feed_o2)]
        cosine = np.dot(*vectors) / (np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1]))
        angle = math.degrees(math.acos(float(np.clip(cosine, -1, 1))))
        result["O_C_O_angle_deg"] = angle
        result["classification"] = ("activated_CO2" if angle < 150 else "molecular_CO2_adsorbed") if bound else "CO2_desorbed"
    else:
        result["classification"] = "other_carbon_oxygen_structure"
        result["geometry_valid"] = False
    donor = candidate.metadata.get("transferred_h_index")
    result["proton_transfer"] = donor in group_h if donor is not None else bool(group_h)
    result["group_h_origins"] = [candidate.origins[h] for h in group_h]
    chemical_modes = {"surface_carbonate", "surface_bicarbonate", "detached_carbonate_like",
                      "carbonic_acid_like", "formate_like", "C_H_product_like"}
    if result["classification"] in chemical_modes:
        result["final_binding_mode"] = result["classification"]
        result["binding_mode_final"] = result["classification"]
        if result["classification"] in {"surface_carbonate", "surface_bicarbonate", "detached_carbonate_like"}:
            result.update(_carbonate_coordination_review(candidate, atoms, oxygen_neighbors, distances))
            result["adsorption_contact_retained"] = bool(result["stored_CO2"])
        result["binding_mode_changed"] = result["final_binding_mode"] != result.get("initial_binding_mode")
        if result.get("stored_CO2"):
            result["observed_molecular_anchor_indices"] = [carbon]
            result["observed_surface_support_indices"] = [o for o in oxygen_neighbors if o not in candidate.co2_indices]
            result["observed_contact_pairs"] = [[carbon, o] for o in result["observed_surface_support_indices"]]
    return result
