"""Geometry-only Acid/Neutral/Basic proposals for periodic MOF hosts.

These bounded edits are initial structures, not pH populations or equilibria.
Formal proton/hydroxide bookkeeping never assigns a calculator cell charge.
Only the unchanged neutral molecular branch has the existing ODAC method.

PBC contacts use ASE minimum-image distances and covalent-radius heuristics:
https://docs.ase-lib.org/ase/neighborlist.html
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import zipfile

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list

from .capture_geometry import NONMETALS
from .mof_geometry import MOF_POSE_METADATA_KEYS, framework_contact, guest_at, placement_gate, pore_candidates, validate_host
from .mof_preparation import preparation_fingerprint

PROPOSAL_KEY = "mof_environment_proposal"
SCHEMA = 4
ANCHOR_TRIAL_LIMIT = 32
REGIMES = ("acid", "neutral", "basic")
SCOPE = ("Unvalidated initial protonation/hydroxide/deprotonation geometry; "
         "no electrolyte concentration, pH, counterion, electron distribution or free energy assigned")


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported environment metadata: {type(value).__name__}")


def geometry_fingerprint(atoms):
    payload = {"numbers": atoms.numbers.tolist(), "positions": atoms.positions.tolist(),
               "cell": atoms.cell.tolist(), "pbc": atoms.pbc.tolist(),
               "constraints": [constraint.todict() for constraint in atoms.constraints]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False, default=_json_value).encode()).hexdigest()


def _vectors(atoms, anchor):
    return find_mic(atoms.positions - atoms.positions[anchor], atoms.cell, atoms.pbc)[0]


def _neighbors(atoms, anchor):
    vectors = _vectors(atoms, anchor)
    distances = np.linalg.norm(vectors, axis=1)
    threshold = 1.2 * (covalent_radii[atoms.numbers] + covalent_radii[atoms.numbers[anchor]])
    threshold = np.where(atoms.numbers == 1, 1.25, threshold)
    if atoms[anchor].symbol == "H":
        threshold[:] = 1.25
    return [index for index in range(len(atoms)) if index != anchor and distances[index] < threshold[index]]


def _directions(atoms, anchor):
    """Open-side seed first, followed by a deterministic bounded sphere."""
    vectors = _vectors(atoms, anchor)
    neighbors = _neighbors(atoms, anchor)
    proposed = []
    if neighbors:
        normalized = [vectors[index] / np.linalg.norm(vectors[index]) for index in neighbors
                      if np.linalg.norm(vectors[index]) > 1e-8]
        open_side = -np.sum(normalized, axis=0)
        if np.linalg.norm(open_side) > 1e-8:
            proposed.append(open_side / np.linalg.norm(open_side))
    for axis in np.eye(3):
        proposed.extend([axis, -axis])
    golden = np.pi * (3. - np.sqrt(5.))
    for index in range(32):
        z = 1. - 2. * (index + .5) / 32.
        radius = np.sqrt(1. - z*z)
        proposed.append(np.array([radius*np.cos(index*golden), radius*np.sin(index*golden), z]))
    return proposed


def _clear_fragment(atoms, fragment, anchor):
    """Avoid covalent overlaps and ambiguous new H parents under full PBC."""
    periodic_fragment = fragment.copy()
    periodic_fragment.set_cell(atoms.cell)
    periodic_fragment.set_pbc(atoms.pbc)
    ii, jj, shifts, dd = neighbor_list("ijSd", periodic_fragment, 1.5)
    for first, second, shift, separation in zip(ii, jj, shifts, dd):
        if np.any(shift) and separation < max(.72, .78*(covalent_radii[fragment.numbers[first]] + covalent_radii[fragment.numbers[second]])):
            return False
    vectors = fragment.positions[:, None, :] - atoms.positions[None, :, :]
    distances = find_mic(vectors.reshape(-1, 3), atoms.cell, atoms.pbc)[1].reshape(len(fragment), len(atoms))
    radii = covalent_radii[fragment.numbers, None] + covalent_radii[atoms.numbers][None, :]
    cutoffs = np.maximum(.72, .78*radii)
    for added, symbol in enumerate(fragment.get_chemical_symbols()):
        if symbol == "H":
            cutoffs[added, atoms.numbers == 1] = .80
            heteroatoms = np.isin(atoms.numbers, [7, 8])
            cutoffs[added, heteroatoms] = np.maximum(cutoffs[added, heteroatoms], 1.25)
        cutoffs[added, anchor] = 0.  # the deliberately constructed anchor bond
    return bool(np.all(distances > cutoffs))


def _proton_fragment(atoms, anchor):
    distance = .98 if atoms[anchor].symbol == "O" else 1.02
    for direction in _directions(atoms, anchor):
        fragment = Atoms("H", positions=[atoms.positions[anchor] + distance*direction])
        if _clear_fragment(atoms, fragment, anchor):
            return fragment
    return None


def _hydroxide_fragment(atoms, anchor):
    distance = float(np.clip(covalent_radii[atoms.numbers[anchor]] + covalent_radii[8] + .1, 1.8, 2.4))
    for direction in _directions(atoms, anchor):
        perpendicular = np.cross(direction, [0., 0., 1.])
        if np.linalg.norm(perpendicular) < 1e-8:
            perpendicular = np.cross(direction, [0., 1., 0.])
        perpendicular /= np.linalg.norm(perpendicular)
        second = np.cross(direction, perpendicular)
        oxygen = atoms.positions[anchor] + distance*direction
        for side in [perpendicular, -perpendicular, second, -second]:
            hydrogen_direction = .5*direction + np.sqrt(.75)*side
            fragment = Atoms("OH", positions=[oxygen, oxygen+.98*hydrogen_direction])
            if _clear_fragment(atoms, fragment, anchor):
                return fragment
    return None


def _electronic_metadata(atoms):
    result = {key: copy.deepcopy(atoms.info[key]) for key in (
        "charge", "spin", "total_charge", "net_charge", "multiplicity", "spin_multiplicity")
              if key in atoms.info}
    for key in ("initial_charges", "initial_magmoms"):
        if key in atoms.arrays:
            result[key] = atoms.arrays[key].tolist()
    return result


def _conditional_copy(source, modified):
    """Keep source electronic claims in provenance, never assign them to the edit."""
    original_electronic = _electronic_metadata(source)
    original_preparation = copy.deepcopy(source.info.get("mof_preparation"))
    for key in ("charge", "spin", "total_charge", "net_charge", "multiplicity", "spin_multiplicity",
                "mof_preparation"):
        modified.info.pop(key, None)
    for key in ("initial_charges", "initial_magmoms"):
        modified.arrays.pop(key, None)
    return original_electronic, original_preparation


def _co2_complex(source, modified, poses):
    # The original validated cell supplies the existing molecular grid/rotation.
    # Re-test each pose against the modified host; never sanitize an edited
    # charge-unknown host into the neutral ODAC validator.
    for pose in poses:
        guest = guest_at(source, "CO2", pose["fractional_center"], pose["rotation_deg"])
        contact = framework_contact(modified, guest)
        if placement_gate(modified, guest)["passed"] and contact["contact_valid"]:
            complex_atoms = modified.copy()
            complex_atoms.extend(guest)
            selected = copy.deepcopy(pose)
            # Proton removal remaps indices and may remove the original donor.
            # Report the surviving contact against the actual edited host.
            selected.update({key:contact[key] for key in MOF_POSE_METADATA_KEYS if key in contact})
            selected.update(framework_contact=contact, host_anchor_index=contact["host_atom"],
                            guest_contact_index=contact["guest_atom"])
            return complex_atoms, selected
    return None, None


def _proposal(source, regime, operation, anchor, *, fragment=None, removed=None, poses=()):
    modified = source.copy()
    old_count = len(source)
    if removed is not None:
        del modified[removed]  # ASE remaps FixAtoms without relaxing native atoms.
    if fragment is not None:
        modified.extend(fragment)
    electronic, preparation = _conditional_copy(source, modified)
    mapping = [None if index == removed else index - int(removed is not None and index > removed)
               for index in range(old_count)]
    additions = list(range(len(modified)-len(fragment), len(modified))) if fragment is not None else []
    charge_delta = 1 if operation == "protonation" else -1
    record = {
        "schema": SCHEMA, "environment_regime": regime, "operation": operation,
        "source_fingerprint": preparation_fingerprint(source),
        "modified_host_fingerprint": geometry_fingerprint(modified),
        "anchor_source_index": anchor, "anchor_candidate_index": mapping[anchor],
        "added_atom_indices": additions, "removed_source_indices": [] if removed is None else [removed],
        "source_to_candidate_indices": mapping,
        "added_atoms": [{"candidate_index": index, "symbol": modified[index].symbol,
                         "position_A": modified.positions[index].tolist()} for index in additions],
        "removed_atoms": [] if removed is None else [{"source_index": removed, "symbol": source[removed].symbol,
                                                       "position_A": source.positions[removed].tolist()}],
        "formal_charge_delta": charge_delta, "electronic_charge": None, "electronic_spin": None,
        "charge_compensation_required": True, "quantitative_calculation_allowed": False,
        "method_status": "unvalidated_initial_geometry", "scope": SCOPE,
        "formal_charge_convention": "H+ addition/removal or OH- addition only; no cell charge/electron assignment",
        "source_electronic_metadata": electronic, "source_preparation": preparation,
        "geometry_criterion": "ASE PBC minimum image; 1.2 covalent-radius neighbor shell; bounded nonoverlap seeds",
        "anchor_trial_limit_per_kind": ANCHOR_TRIAL_LIMIT,
        "co2_grid": "existing original-host poses rechecked for modified-host clearance and framework contact",
    }
    modified.info[PROPOSAL_KEY] = copy.deepcopy(record)
    complex_atoms, pose = _co2_complex(source, modified, poses)
    record.update(co2_placement=pose,
                  co2_placement_available=complex_atoms is not None,
                  complex_fingerprint=geometry_fingerprint(complex_atoms) if complex_atoms is not None else None)
    modified.info[PROPOSAL_KEY] = copy.deepcopy(record)
    if complex_atoms is not None:
        complex_atoms.info[PROPOSAL_KEY] = copy.deepcopy(record)
    code = hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False, default=_json_value).encode()).hexdigest()[:20]
    return {"candidate_id": f"{regime}.{operation}.{code}", "recipe": operation,
            "host": modified, "complex": complex_atoms, "metadata": record}


def generate_mof_environment_candidates(host, regime, *, max_per_kind=2):
    """Return bounded, non-mutating actual-atom environment proposals.

    Acid: O/N protonation. Basic: node OH addition or O-H/N-H proton removal.
    These labels select construction recipes, not imposed pH or populations.
    """
    if regime not in REGIMES:
        raise ValueError("Choose acid, neutral or basic.")
    if type(max_per_kind) is not int or not 1 <= max_per_kind <= 4:
        raise ValueError("MOF environment candidate budget must be 1..4 per kind.")
    validate_host(host)
    poses = pore_candidates(host, "CO2", grid=3, maximum=81)
    pending, candidates = [], []
    if regime == "neutral":
        unchanged = host.copy()
        complex_atoms, pose = _co2_complex(host, unchanged, poses)
        candidates = [{"candidate_id": "neutral."+geometry_fingerprint(host)[:20],
            "recipe": "unchanged_neutral", "host": unchanged, "complex": complex_atoms,
            "metadata": {"environment_regime": regime, "source_fingerprint": preparation_fingerprint(host),
                         "modified_host_fingerprint": geometry_fingerprint(host), "formal_charge_delta": 0,
                         "quantitative_calculation_allowed": True, "charge_compensation_required": False,
                         "co2_placement": pose, "scope": "unchanged existing neutral molecular workflow"}}]
    elif regime == "acid":
        for symbol in ("O", "N"):
            found = 0
            anchors = [index for index, atom in enumerate(host) if atom.symbol == symbol][:ANCHOR_TRIAL_LIMIT]
            for anchor in anchors:
                neighbors = _neighbors(host, anchor)
                hydrogens = sum(host[index].symbol == "H" for index in neighbors)
                heavy = len(neighbors)-hydrogens
                # Conservative initial-template ceilings, not pH-dependent valence predictions.
                if (symbol == "O" and (hydrogens >= 1 or heavy > 3)) or (
                        symbol == "N" and (hydrogens >= 3 or heavy+hydrogens >= 4)):
                    continue
                fragment = _proton_fragment(host, anchor)
                if fragment is not None:
                    candidates.append(_proposal(host, regime, "protonation", anchor, fragment=fragment, poses=poses))
                    found += 1
                if found >= max_per_kind:
                    break
            if not found:
                pending.append({"operation": "protonation", "anchor_element": symbol,
                                "reason": "No eligible unsaturated, nonoverlapping O/N protonation seed."})
    else:
        found = 0
        metal_anchors = [index for index, atom in enumerate(host) if atom.symbol not in NONMETALS][:ANCHOR_TRIAL_LIMIT]
        for anchor in metal_anchors:
            neighbors = _neighbors(host, anchor)
            heavy = [index for index in neighbors if host[index].symbol != "H"]
            if not heavy or len(heavy) >= 8:
                continue
            fragment = _hydroxide_fragment(host, anchor)
            if fragment is not None:
                candidates.append(_proposal(host, regime, "hydroxide_addition", anchor, fragment=fragment, poses=poses))
                found += 1
            if found >= max_per_kind:
                break
        if not found:
            pending.append({"operation": "hydroxide_addition",
                            "reason": "No eligible open metal-node OH seed without overlap."})
        removed_count = 0
        hydrogen_anchors = [index for index, atom in enumerate(host) if atom.symbol == "H"][:ANCHOR_TRIAL_LIMIT]
        for hydrogen in hydrogen_anchors:
            parents = [index for index in _neighbors(host, hydrogen) if host[index].symbol in {"O", "N"}
                       and host.get_distance(hydrogen, index, mic=True) < 1.25]
            if len(parents) != 1:
                continue
            candidates.append(_proposal(host, regime, "deprotonation", parents[0], removed=hydrogen, poses=poses))
            removed_count += 1
            if removed_count >= max_per_kind:
                break
        if not removed_count:
            pending.append({"operation": "deprotonation",
                            "reason": "No unambiguous existing O-H/N-H proton available for removal."})
    if not candidates:
        pending.append({"operation": "environment_preparation",
                        "reason": "No compatible chemical anchor found; no generic pore fragment was inserted."})
    for candidate in candidates:
        if candidate["complex"] is None:
            pending.append({"candidate_id": candidate["candidate_id"], "operation": "CO2_placement",
                            "reason": "No nonoverlapping CO2 framework-contact pose in the bounded original-host list fits the modified host."})
    payload = {"environment_regime": regime, "source_fingerprint": preparation_fingerprint(host),
               "candidates": [{"id": candidate["candidate_id"],
                               "host": geometry_fingerprint(candidate["host"]),
                               "complex": geometry_fingerprint(candidate["complex"]) if candidate["complex"] is not None else None}
                              for candidate in candidates], "pending": pending}
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False, default=_json_value).encode()).hexdigest()
    return {"environment_regime": regime, "candidates": candidates, "pending": pending,
            "signature": signature, "source_fingerprint": preparation_fingerprint(host),
            "quantitative_calculation_allowed": regime == "neutral",
            "anchor_trial_limit_per_kind": ANCHOR_TRIAL_LIMIT}


def environment_archive(bundle):
    """Export real proposal geometry plus unresolved chemistry/electronic scope."""
    from ase.io import write
    from .structure_ops import atoms_to_cif_bytes
    stream = io.BytesIO()
    manifest = {key: value for key, value in bundle.items() if key != "candidates"}
    manifest["candidates"] = []
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for candidate in bundle["candidates"]:
            files = {}
            for role in ("host", "complex"):
                atoms = candidate[role]
                if atoms is None:
                    continue
                stem = f"{candidate['candidate_id']}_{role}"
                archive.writestr(stem+".cif", atoms_to_cif_bytes(atoms, symprec=None))
                portable = Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
                portable.set_constraint(copy.deepcopy(atoms.constraints))
                if PROPOSAL_KEY in atoms.info:
                    portable.info[PROPOSAL_KEY] = json.loads(json.dumps(atoms.info[PROPOSAL_KEY], default=_json_value))
                text = io.StringIO()
                write(text, portable, format="extxyz")
                archive.writestr(stem+".extxyz", text.getvalue())
                files[role] = {"cif": stem+".cif", "extxyz": stem+".extxyz",
                    "numbers": atoms.numbers.tolist(), "positions_A": atoms.positions.tolist(),
                    "cell_A": atoms.cell.tolist(), "PBC": atoms.pbc.tolist(),
                    "constraints": [constraint.todict() for constraint in atoms.constraints]}
            manifest["candidates"].append({"candidate_id": candidate["candidate_id"],
                                           "recipe": candidate["recipe"], "metadata": candidate["metadata"],
                                           "geometry": files})
        archive.writestr("mof_environment_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False, default=_json_value))
        archive.writestr("README.txt", "Acid/basic files are geometry-only proposals with unresolved charge compensation and no validated quantitative method. Preserve the manifest and extxyz metadata. CIF files contain coordinates, not an electronic-state or ODAC authorization. Neutral files retain the existing neutral molecular scope.")
    return stream.getvalue()
