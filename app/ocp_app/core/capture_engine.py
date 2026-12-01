"""Capture execution, audited energy import, and reproducible exports.

UMA is imported only when an actual model calculation is requested. Planning
and externally evaluated DFT structures can be handled without torch/fairchem.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
from ase.build import molecule
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.io import write
from ase.optimize import BFGS

from .capture_geometry import (capture_site_review, classify_capture_geometry, distance,
    generate_capture_candidates, structure_fingerprint, _co2_states, build_interface_water_layer)
from .capture_regeneration import generate_regeneration_endpoints, build_regeneration_endpoint_reactions, build_regeneration_summary
from .capture_registry import SCHEMA_VERSION, CaptureSettings
from .capture_thermo import build_capture_reactions, build_capture_summary, build_hydrogen_summary, build_interface_comparison, capture_representatives, evaluate_reactions
from .uma_runtime import DEFAULT_MODEL_NAME, DEFAULT_TASK_NAME, get_uma_calculator, serialized_calculation

# A local review flag, NOT a literature-derived stability cutoff. Carbonate
# formation can legitimately move lattice oxygen; this never excludes a state.
FRAMEWORK_REVIEW_DISPLACEMENT_A = 1.0


def write_capture_extxyz(path, atoms):
    """Keep empty slab metadata from corrupting whitespace-delimited XYZ.

    ASE pads string arrays (for example pymatgen bulk_wyckoff) with empty
    strings when adsorbates are appended. Its XYZ writer emits those as an
    empty field, shifting atom IDs and forces on subsequent reads. Replace
    only empty export labels on a copy; inference atoms remain unchanged.
    """
    exported = atoms.copy()
    exported.calc = atoms.calc
    for name, values in list(exported.arrays.items()):
        if values.dtype.kind in {"U", "S"}:
            labels = values.astype(str)
            empty = np.char.strip(labels) == ""
            if np.any(empty):
                labels[empty] = "?"
                exported.set_array(name, labels)
    write(path, exported, format="extxyz")


def annotate_parent_structure_changes(candidates, records):
    """Compare atom-tracked input framework with the relaxed matched parent."""
    lookup = {candidate.candidate_id: candidate for candidate in candidates}
    for candidate in candidates:
        if not candidate.co2_indices or candidate.candidate_id not in records:
            continue
        record = records[candidate.candidate_id]
        parent = lookup.get(candidate.parent_id)
        parent_record = records.get(candidate.parent_id, {})
        if parent is None or record.get("positions_A") is None or parent_record.get("positions_A") is None:
            continue
        parent_ids = parent.as_dict()["atom_ids"]
        parent_map = {atom_id: i for i, atom_id in enumerate(parent_ids)}
        child_ids = candidate.as_dict()["atom_ids"]
        framework = [i for i, origin in enumerate(candidate.origins)
                     if origin == "input_slab" and candidate.atoms[i].symbol != "H" and child_ids[i] in parent_map]
        if not framework:
            continue
        child_xyz = np.asarray(record["positions_A"])
        parent_xyz = np.asarray(parent_record["positions_A"])
        # XY images are equivalent; do not wrap a displacement across vacuum.
        matched = [parent_map[child_ids[i]] for i in framework]
        _, lengths = find_mic(child_xyz[framework] - parent_xyz[matched], candidate.atoms.cell,
                              pbc=(bool(candidate.atoms.pbc[0]), bool(candidate.atoms.pbc[1]), False))
        maximum = float(lengths.max())
        record.update(max_framework_movement_vs_parent_A=maximum,
                      rms_framework_movement_vs_parent_A=float(np.sqrt(np.mean(lengths ** 2))),
                      surface_review_required=maximum > FRAMEWORK_REVIEW_DISPLACEMENT_A)


def create_capture_calculator(model_name=DEFAULT_MODEL_NAME, task=DEFAULT_TASK_NAME, device="auto"):
    if model_name != "uma-s-1p1" and task == "oc25":
        return get_uma_calculator(model_name, task, device, inference_settings="batch")
    return get_uma_calculator(model_name, task, device)


def _identity(calc):
    identity = getattr(calc, "sage_cache_identity", None)
    if not isinstance(identity, dict) or not identity:
        raise ValueError("The calculator needs an explicit sage_cache_identity for traceable energies.")
    return dict(identity)


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def prepare_candidate_from_relaxed_parent(candidate, parent, parent_record, settings):
    """Start uptake from its relaxed parent, preserving tracked reactive atoms."""
    if (not parent_record.get("converged") or not parent_record.get("geometry_valid")
            or parent_record.get("environment_retained") is False
            or parent_record.get("positions_A") is None):
        raise ValueError("The matched parent has no converged, retained relaxed geometry.")
    relaxed = deepcopy(parent)
    parent_positions = np.asarray(parent_record["positions_A"], dtype=float)
    if parent_positions.shape != parent.atoms.positions.shape or not np.isfinite(parent_positions).all():
        raise ValueError("Relaxed parent coordinates must preserve the finite atom inventory.")
    relaxed.atoms.positions = parent_positions
    old_ids = candidate.as_dict()["atom_ids"]
    provenance = {"parent_id": parent.candidate_id, "parent_energy_eV": parent_record.get("energy_eV"),
                  "scope": "initial pose regenerated on the relaxed matched parent; no bond constraint"}
    fixed = candidate.metadata.get("fixed_framework_indices")
    if candidate.co2_indices:
        if candidate.kind == "co2_ads":
            anchor = candidate.metadata.get("occupied_metal_index", candidate.anchor_index)
            poses = _co2_states(relaxed, [], [anchor], settings)
        elif candidate.kind == "carbonic_acid_seed":
            from .capture_geometry import _carbonic_acid_states
            poses = _carbonic_acid_states(relaxed, settings)
        else:
            anchor = candidate.metadata.get("incorporated_surface_o", candidate.anchor_index)
            poses = _co2_states(relaxed, [anchor], [], settings)
        replacement = next((p for p in poses if p.candidate_id == candidate.candidate_id), None)
        if replacement is None:
            raise ValueError("Requested pose has no collision-free seed on the relaxed parent.")
        if replacement.atoms.get_chemical_symbols() != candidate.atoms.get_chemical_symbols():
            raise ValueError("Reseeding changed the planned atom inventory.")
        candidate.atoms, candidate.origins = replacement.atoms, replacement.origins
        candidate.anchor_index, candidate.co2_indices = replacement.anchor_index, replacement.co2_indices
        candidate.metadata = replacement.metadata
    elif candidate.kind == "water_ads" and candidate.metadata.get("reactive_single_water"):
        from .capture_geometry import _water_adsorption_states, NONMETALS
        environment = {key: candidate.metadata[key] for key in
            ('environment_id', 'environment_type', 'dry_parent_id', 'reactive_single_water',
             'reactive_water_count') if key in candidate.metadata}
        anchor = candidate.anchor_index
        oxygen_sites = [anchor] if relaxed.atoms[anchor].symbol == 'O' else []
        metal_sites = [anchor] if relaxed.atoms[anchor].symbol not in NONMETALS else []
        poses = _water_adsorption_states(relaxed, oxygen_sites, metal_sites, settings)
        replacement = next((p for p in poses if p.candidate_id == candidate.candidate_id), None)
        if replacement is None:
            raise ValueError('Reactive water has no collision-free seed on the relaxed parent.')
        if replacement.atoms.get_chemical_symbols() != candidate.atoms.get_chemical_symbols():
            raise ValueError('Reactive-water reseeding changed the planned atom inventory.')
        candidate.atoms, candidate.origins = replacement.atoms, replacement.origins
        candidate.metadata.update(replacement.metadata)
        candidate.metadata.update(environment)
    elif candidate.kind == "interface_background" and candidate.metadata.get("water_count", 0):
        atoms, origins, metadata = build_interface_water_layer(
            relaxed, int(candidate.metadata["water_count"]), settings,
            int(candidate.metadata.get("water_variant", 0)))
        candidate.atoms, candidate.origins = atoms, origins
        candidate.metadata.update(metadata)
        candidate.metadata["environment_id"] = candidate.candidate_id
    else:
        parent_ids = parent.as_dict()["atom_ids"]
        old_map = {atom_id: i for i, atom_id in enumerate(old_ids)}
        parent_map = {atom_id: i for i, atom_id in enumerate(parent_ids)}
        before = candidate.atoms.positions.copy()
        for atom_id, i in old_map.items():
            if atom_id in parent_map:
                candidate.atoms.positions[i] = relaxed.atoms.positions[parent_map[atom_id]]
        # Keep added O/OH attached to their requested host during preparation.
        groups = [("surface_oh_indices", "metal_oh_anchor_indices"),
                  ("surface_o_indices", "metal_o_anchor_indices")]
        for oxygen_key, anchor_key in groups:
            for oxygen, anchor in zip(candidate.metadata.get(oxygen_key, []),
                                      candidate.metadata.get(anchor_key, [])):
                shift = candidate.atoms.positions[anchor] - before[anchor]
                attached = [i for i, a in enumerate(candidate.atoms)
                            if a.symbol == "H" and np.linalg.norm(before[i] - before[oxygen]) < 1.25]
                for i in [oxygen] + attached:
                    candidate.atoms.positions[i] = before[i] + shift
        for i, origin in enumerate(candidate.origins):
            if origin.startswith("surface_proton_O"):
                anchor = int(origin.removeprefix("surface_proton_O"))
                candidate.atoms.positions[i] = before[i] + candidate.atoms.positions[anchor] - before[anchor]
        if candidate.kind == "surface_h" and candidate.anchor_index is not None:
            hydrogen = candidate.metadata["h_index"]
            anchor = candidate.anchor_index
            candidate.atoms.positions[hydrogen] = before[hydrogen] + candidate.atoms.positions[anchor] - before[anchor]
    candidate.atoms.set_array("capture_atom_id", np.asarray(old_ids, dtype=int))
    if fixed is not None:
        candidate.metadata["fixed_framework_indices"] = fixed
    candidate.metadata["relaxed_parent_preparation"] = provenance


def break_interface_parent_symmetry(candidate, settings):
    """A small, reproducible initial perturbation releases exact atop symmetry.

    Only dry, deliberately added metal O/OH parents are perturbed. Original
    slab atoms and user-fixed atoms never move; OH lengths stay unchanged.
    The optimizer subsequently applies the unchanged model forces freely.
    """
    if (candidate.kind != "interface_background" or candidate.co2_indices
            or candidate.metadata.get("water_count", 0)):
        return {"applied": False}
    key = ("surface_oh_indices" if candidate.metadata.get("hydroxylation_mode") == "metal_OH_adsorption"
           else "surface_o_indices" if candidate.metadata.get("oxidation_mode") == "metal_O_adsorption" else None)
    if key is None:
        return {"applied": False}
    atoms = candidate.atoms
    fixed = set(candidate.metadata.get("fixed_framework_indices", []))
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            fixed.update(int(i) for i in constraint.get_indices())
    normal = np.cross(atoms.cell[0], atoms.cell[1]); normal /= np.linalg.norm(normal)
    tangent = np.asarray(atoms.cell[0]); tangent = tangent / np.linalg.norm(tangent)
    across = np.cross(normal, tangent)
    rng = np.random.default_rng(settings.water_seed)
    modified = []
    for oxygen in candidate.metadata.get(key, []):
        hydrogens = [i for i, atom in enumerate(atoms) if atom.symbol == "H" and distance(atoms, oxygen, i) < 1.25]
        if (candidate.origins[oxygen] == "input_slab" or oxygen in fixed
                or any(i in fixed for i in hydrogens)):
            continue
        angle = rng.uniform(0., 2 * np.pi)
        lateral = np.cos(angle) * tangent + np.sin(angle) * across
        axis = np.cross(lateral, normal)
        origin = atoms.positions[oxygen].copy()
        vectors = [atoms.positions[h] - origin for h in hydrogens]
        atoms.positions[oxygen] += .03 * lateral
        theta = np.deg2rad(8.)
        for h, vector in zip(hydrogens, vectors):
            rotated = (vector * np.cos(theta) + np.cross(axis, vector) * np.sin(theta)
                       + axis * np.dot(axis, vector) * (1 - np.cos(theta)))
            atoms.positions[h] = atoms.positions[oxygen] + rotated
        modified.append(int(oxygen))
    preparation = {"applied": bool(modified), "oxygen_indices": modified,
                   "lateral_shift_A": .03, "OH_rotation_deg": 8., "seed": settings.water_seed,
                   "scope": "initial symmetry breaking only; no added force or restraint"}
    candidate.metadata["parent_symmetry_break"] = preparation
    return preparation


def analyze_molecular_uptake_background(candidate, relaxed_atoms, record, parent_record, references, calc, directory):
    """Separate gas-referenced CO2 uptake from matched-background relaxation.

    The CO2 term includes deformation relative to the relaxed gas reference;
    it is not the interaction energy between two frozen isolated fragments.
    """
    if candidate.kind != "co2_ads" or not candidate.co2_indices:
        return {}
    if record.get("classification") not in (None, "CO2_desorbed", "molecular_CO2_adsorbed", "activated_CO2"):
        return {}  # Do not interpret cutting a chemical reaction product as molecular interaction.
    keep = [i for i in range(len(relaxed_atoms)) if i not in candidate.co2_indices]
    background = relaxed_atoms[keep]
    background.calc = calc
    energy = float(background.get_potential_energy())
    if not math.isfinite(energy):
        raise ValueError("Frozen background returned a nonfinite energy.")
    path = Path(directory) / f"{candidate.candidate_id}_CO2_removed_frozen.cif"
    write(path, background)
    return {"frozen_background_energy_eV": energy,
            "CO2_frozen_interaction_delta_E_eV": float(record["energy_eV"] - energy - references["CO2"]),
            "background_reorganization_delta_E_eV": float(energy - parent_record["energy_eV"]),
            "frozen_background_structure": path.name,
            "energy_decomposition_scope": "same calculator; frozen CO2-removed child background; CO2 term includes molecular deformation relative to relaxed gas; no additional relaxation"}


def _json_dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _write_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8-sig")
        return
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def energy_import_template(candidates):
    return {
        "schema_version": SCHEMA_VERSION,
        "plan_signature": plan_signature(candidates),
        "calculation_identity": {"method": "REPLACE_WITH_DFT_METHOD", "energy_kind": "electronic"},
        "references": {"CO2": None, "H2O": None, "H2": None},
        "states": {c.candidate_id: {"energy_eV": None, "converged": False,
                    "symbols": c.atoms.get_chemical_symbols(), "atom_ids": c.as_dict()["atom_ids"], "positions_A": None,
                    "cell_A": c.atoms.cell.array.tolist()} for c in candidates},
        "instructions": "All states and reservoir references must use the same calculation method. Keep atom_ids attached to atoms when reordering; extxyz exports carry capture_atom_id. Supply relaxed positions and symbols in the corresponding order. For CHE free energies use energy_kind=gibbs_che_u0, temperature_K, and potential_reference=RHE. Missing results stay unevaluated.",
    }


def plan_signature(candidates):
    payload = [c.as_dict() for c in candidates]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def import_capture_energies(candidates, payload):
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported energy-import schema.")
    if payload.get("plan_signature") != plan_signature(candidates):
        raise ValueError("Energy file belongs to a different candidate plan. Regenerate the template with these exact surface/settings.")
    identity = payload.get("calculation_identity", {})
    if not isinstance(identity, dict) or not identity.get("method") or "REPLACE" in str(identity.get("method")):
        raise ValueError("Name the external calculation method before importing energies.")
    energy_kind = identity.get("energy_kind")
    if energy_kind not in {"electronic", "gibbs_che_u0"}:
        raise ValueError("Choose electronic or gibbs_che_u0 energies. Grand-canonical energies cannot be corrected again with CHE.")
    if energy_kind == "gibbs_che_u0":
        if identity.get("potential_reference") != "RHE" or not _finite(identity.get("temperature_K")) or identity["temperature_K"] <= 0:
            raise ValueError("CHE Gibbs import requires temperature_K and potential_reference=RHE (energies at U=0).")
    references = dict(payload.get("references", {}))
    for name, value in references.items():
        if name not in {"H2", "H2O", "CO2"} or (value is not None and not _finite(value)):
            raise ValueError(f"Invalid reservoir reference: {name}.")
    supplied = payload.get("states", {})
    if not isinstance(supplied, dict):
        raise ValueError("Imported states must be a mapping of candidate IDs to results.")
    valid_ids = {c.candidate_id for c in candidates}
    if set(supplied) - valid_ids:
        raise ValueError("Energy file contains candidate IDs from a different surface/plan.")
    records = {}
    for candidate in candidates:
        entry = supplied.get(candidate.candidate_id)
        if entry is not None and not isinstance(entry, dict):
            raise ValueError(f"Invalid result record for {candidate.candidate_id}.")
        if entry is None or entry.get("energy_eV") is None:
            continue
        if not _finite(entry.get("energy_eV")):
            raise ValueError(f"Nonfinite energy for {candidate.candidate_id}.")
        atom_ids = entry.get("atom_ids")
        expected_atom_ids = candidate.as_dict()["atom_ids"]
        if (not isinstance(atom_ids, list) or len(atom_ids) != len(candidate.atoms)
                or not all(type(i) is int for i in atom_ids) or set(atom_ids) != set(expected_atom_ids)):
            raise ValueError(f"Missing or invalid atom_ids for {candidate.candidate_id}. Preserve atom identity through DFT reordering.")
        order = np.asarray([atom_ids.index(atom_id) for atom_id in expected_atom_ids], dtype=int)
        symbols = entry.get("symbols", [])
        if len(symbols) != len(atom_ids) or [symbols[i] for i in order] != candidate.atoms.get_chemical_symbols():
            raise ValueError(f"Atom identity/order mismatch for {candidate.candidate_id}.")
        positions = entry.get("positions_A")
        if positions is None:
            records[candidate.candidate_id] = {"energy_eV": entry["energy_eV"], "converged": entry.get("converged") is True,
                "geometry_valid": False, "stored_CO2": False, "classification": "relaxed_structure_missing",
                "reason": "A relaxed structure is required for capture classification."}
            continue
        positions = np.asarray(positions, dtype=float)
        if positions.shape != candidate.atoms.positions.shape or not np.isfinite(positions).all():
            raise ValueError(f"Invalid relaxed positions for {candidate.candidate_id}.")
        positions = positions[order]
        cell = np.asarray(entry.get("cell_A", candidate.atoms.cell.array), dtype=float)
        if cell.shape != (3, 3) or not np.allclose(cell, candidate.atoms.cell.array, atol=1e-5):
            raise ValueError("External relaxation must preserve the planned slab cell for matched comparisons.")
        atoms = candidate.atoms.copy()
        atoms.positions = positions
        qa = classify_capture_geometry(candidate, atoms)
        records[candidate.candidate_id] = {"energy_eV": float(entry["energy_eV"]), "converged": entry.get("converged") is True,
                                         **qa, "positions_A": atoms.positions.tolist()}
    return records, references, identity


def shared_fixed_framework_indices(candidates, settings):
    base = next(c for c in candidates if c.kind == "base")
    atoms = base.atoms
    framework = [i for i, a in enumerate(atoms) if a.symbol != "H"]
    zmax = max(float(atoms.positions[i, 2]) for i in framework)
    anchors = {c.anchor_index for c in candidates if c.anchor_index is not None and c.anchor_index < len(atoms)}
    for candidate in candidates:
        anchors.update(candidate.metadata.get("protonated_o_indices", []))
    anchors = {i for i in anchors if i < len(atoms)}
    free = {i for i in framework if atoms.positions[i, 2] >= zmax - settings.free_depth_A}
    free.update(i for i in framework if any(distance(atoms, i, anchor) <= settings.free_depth_A for anchor in anchors))
    fixed = set(framework) - free
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            fixed.update(int(i) for i in constraint.get_indices())
    return sorted(fixed)


def _relax(candidate, calc, settings, directory, shared_fixed):
    atoms = candidate.atoms.copy()
    original_fixed = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            original_fixed.update(int(i) for i in constraint.get_indices())
    framework = [i for i, origin in enumerate(candidate.origins) if origin == "input_slab" and atoms[i].symbol != "H"]
    original_fixed.update(shared_fixed)
    # Reuse atom placement, not OH Hookean/anchor locks. Reactive O and H must
    # be free to form carbonate or transfer a proton. User FixAtoms survive.
    atoms.set_constraint(FixAtoms(indices=sorted(original_fixed)))
    atoms.calc = calc
    optimizer = BFGS(atoms, logfile=str(directory / f"{candidate.candidate_id}.log"), maxstep=0.10)
    converged = bool(optimizer.run(fmax=settings.fmax, steps=settings.steps))
    energy = float(atoms.get_potential_energy())
    mobile_forces = atoms.get_forces()
    raw_forces = atoms.get_forces(apply_constraint=False)
    if not math.isfinite(energy) or not np.isfinite(mobile_forces).all() or not np.isfinite(raw_forces).all():
        raise ValueError("The calculator returned nonfinite energy or forces.")
    qa = classify_capture_geometry(candidate, atoms)
    initial = candidate.atoms.copy()
    shifts = atoms.positions[:len(initial)] - initial.positions
    _, lengths = find_mic(shifts[framework], atoms.cell, pbc=(bool(atoms.pbc[0]), bool(atoms.pbc[1]), False)) if framework else (None, [])
    max_displacement = float(np.max(lengths)) if framework else 0.0
    force_path = directory / f"{candidate.candidate_id}.forces_eV_A.npy"
    np.save(force_path, raw_forces)
    record = {"energy_eV": energy, "converged": converged, **qa,
                   "max_framework_displacement_A": max_displacement, "relaxation_steps": optimizer.nsteps,
                   "positions_A": atoms.positions.tolist(), "fixed_atom_indices": sorted(original_fixed),
                   "atom_ids": candidate.as_dict()["atom_ids"],
                   "fmax_mobile_eV_A": float(np.linalg.norm(mobile_forces, axis=1).max()),
                   "fmax_raw_eV_A": float(np.linalg.norm(raw_forces, axis=1).max()),
                   "cell_A": atoms.cell.tolist(), "PBC": atoms.pbc.tolist(),
                   "calculation_identity": _identity(calc), "raw_forces_file": force_path.name}
    _json_dump(directory / f"{candidate.candidate_id}.result.json", record)
    return atoms, record


def _compute_references(calc, settings, directory):
    references = {}
    directory.mkdir(parents=True, exist_ok=True)
    for species in ("CO2", "H2O", "H2"):
        atoms = molecule(species)
        atoms.center(vacuum=10.0)
        atoms.set_pbc(True)
        atoms.calc = calc
        optimizer = BFGS(atoms, logfile=str(directory / f"{species}.log"), maxstep=0.08)
        converged = bool(optimizer.run(fmax=min(settings.fmax, 0.03), steps=settings.steps))
        value = float(atoms.get_potential_energy())
        forces = atoms.get_forces(apply_constraint=False)
        if not converged or not math.isfinite(value) or not np.isfinite(forces).all():
            raise ValueError(f"Reservoir reference {species} did not converge. No capture ranking was calculated.")
        references[species] = value
        write(directory / f"{species}.extxyz", atoms)
        np.save(directory / f"{species}.forces_eV_A.npy", forces)
        _json_dump(directory / f"{species}.result.json", {
            "species": species, "energy_eV": value, "converged": converged,
            "steps": optimizer.nsteps, "fmax_eV_A": float(np.linalg.norm(forces, axis=1).max()),
            "threshold_fmax_eV_A": min(settings.fmax, 0.03),
            "cell_A": atoms.cell.tolist(), "PBC": atoms.pbc.tolist(),
            "positions_A": atoms.positions.tolist(), "symbols": atoms.get_chemical_symbols(),
            "calculation_identity": _identity(calc), "reference_convention": "existing SAGE isolated molecule, vacuum=10 A"})
    return references


@serialized_calculation
def run_capture_screening(slab, settings=None, *, output_dir, calculator=None,
                          imported_energies=None, generate_only=False, material_label="",
                          potential_V_RHE=0.0, progress=None):
    settings = settings or CaptureSettings()
    if (settings.interface_comparison and calculator is None and imported_energies is None
            and not generate_only and settings.task != 'oc25'):
        raise ValueError('Explicit water-layer UMA comparison requires the OC25 task; select it explicitly.')
    candidates = generate_capture_candidates(slab, settings)
    shared_fixed = shared_fixed_framework_indices(candidates, settings)
    for candidate in candidates:
        candidate.metadata["fixed_framework_indices"] = shared_fixed
    reactions = build_capture_reactions(candidates)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    structures = output_dir / "structures"
    structures.mkdir(exist_ok=True)
    plan = {"schema_version": SCHEMA_VERSION, "surface_fingerprint": structure_fingerprint(slab),
            "plan_signature": plan_signature(candidates),
            "material": material_label, "settings": asdict(settings),
            "candidates": [c.as_dict() for c in candidates], "reactions": [r.as_dict() for r in reactions]}
    _json_dump(output_dir / "capture_plan.json", plan)
    _json_dump(output_dir / "capture_planned_inputs.json", plan)
    _json_dump(output_dir / "capture_energy_import_template.json", energy_import_template(candidates))
    for c in candidates:
        write(structures / f"{c.candidate_id}_initial.cif", c.atoms)
        write_capture_extxyz(structures / f"{c.candidate_id}_initial.extxyz", c.atoms)
    records, references, identity = {}, {}, {"energy_kind": "electronic", "method": "not_calculated"}
    if imported_energies is not None and calculator is not None:
        raise ValueError("Import and UMA calculation cannot be combined into one energy table.")
    if imported_energies is not None and generate_only:
        raise ValueError("Choose generation-only or external energy evaluation.")
    if imported_energies is not None:
        records, references, identity = import_capture_energies(candidates, imported_energies)
        for c in candidates:
            record = records.get(c.candidate_id, {})
            if record.get("positions_A") is not None:
                atoms = c.atoms.copy()
                atoms.positions = record["positions_A"]
                write(structures / f"{c.candidate_id}_relaxed.cif", atoms)
    elif not generate_only:
        calculator = calculator or create_capture_calculator(settings.model_name, settings.task)
        identity = _identity(calculator)
        actual_task = identity.get('task', identity.get('task_name'))
        actual_model = str(identity.get('model', identity.get('model_name', ''))).lower()
        if (settings.interface_comparison and actual_task != 'oc25'
                and (actual_task in {'oc20', 'oc22', 'odac'} or actual_model.startswith('uma'))):
            raise ValueError('The actual injected UMA calculator must use OC25 for explicit-water comparison.')
        if identity.get("energy_kind", "electronic") != "electronic":
            raise ValueError("The geometry optimizer must return electronic energies, not Gibbs energies.")
        identity["energy_kind"] = "electronic"
        references = _compute_references(calculator, settings, output_dir / "reservoir_references")
        lookup = {c.candidate_id: c for c in candidates}
        for index, candidate in enumerate(candidates):
            try:
                if settings.interface_comparison and candidate.parent_id:
                    write(structures / f"{candidate.candidate_id}_planned.cif", candidate.atoms)
                    prepare_candidate_from_relaxed_parent(candidate, lookup[candidate.parent_id],
                        records.get(candidate.parent_id, {}), settings)
                if settings.interface_comparison:
                    break_interface_parent_symmetry(candidate, settings)
                write(structures / f"{candidate.candidate_id}_initial.cif", candidate.atoms)
                write_capture_extxyz(structures / f"{candidate.candidate_id}_initial.extxyz", candidate.atoms)
                atoms, record = _relax(candidate, calculator, settings, output_dir, shared_fixed)
                records[candidate.candidate_id] = record
                write(structures / f"{candidate.candidate_id}_relaxed.cif", atoms)
                write_capture_extxyz(structures / f"{candidate.candidate_id}_relaxed.extxyz", atoms)
                if settings.interface_comparison and candidate.kind == "co2_ads":
                    try:
                        record.update(analyze_molecular_uptake_background(candidate, atoms, record,
                            records[candidate.parent_id], references, calculator, structures))
                    except Exception as error:
                        record["energy_decomposition_error"] = f"{type(error).__name__}: {error}"
                record["initial_preparation"] = {
                    "relaxed_parent": candidate.metadata.get("relaxed_parent_preparation"),
                    "parent_symmetry_break": candidate.metadata.get("parent_symmetry_break")}
                _json_dump(output_dir / f"{candidate.candidate_id}.result.json", record)
            except Exception as error:
                records[candidate.candidate_id] = {"energy_eV": None, "converged": False, "geometry_valid": False,
                    "stored_CO2": False, "classification": "calculation_failed", "reason": f"{type(error).__name__}: {error}"}
            if progress is not None:
                progress(index + 1, len(candidates), candidate.candidate_id)
    screening_candidates = list(candidates)
    endpoints, regeneration_skipped = [], []
    if not generate_only and imported_energies is None:
        initial_rows = evaluate_reactions(reactions, records, references)
        initial_summary = build_capture_summary(screening_candidates, records, initial_rows, material_label)
        endpoints, regeneration_skipped = generate_regeneration_endpoints(
            screening_candidates, records, capture_representatives(initial_summary), settings.max_regeneration_candidates,
            include_surface_restoration=settings.include_extended_intermediates)
        for index, endpoint in enumerate(endpoints):
            try:
                write(structures / f"{endpoint.candidate_id}_initial.cif", endpoint.atoms)
                write_capture_extxyz(structures / f"{endpoint.candidate_id}_initial.extxyz", endpoint.atoms)
                atoms, record = _relax(endpoint, calculator, settings, output_dir, endpoint.metadata["fixed_framework_indices"])
                records[endpoint.candidate_id] = record
                write(structures / f"{endpoint.candidate_id}_relaxed.cif", atoms)
                write_capture_extxyz(structures / f"{endpoint.candidate_id}_relaxed.extxyz", atoms)
            except Exception as error:
                records[endpoint.candidate_id] = {"energy_eV": None, "converged": False, "geometry_valid": False,
                    "stored_CO2": False, "classification": "calculation_failed", "reason": f"{type(error).__name__}: {error}"}
            if progress is not None:
                progress(len(screening_candidates) + index + 1, len(screening_candidates) + len(endpoints), endpoint.candidate_id)
        reactions.extend(build_regeneration_endpoint_reactions(screening_candidates, endpoints))
        candidates.extend(endpoints)
        plan.update(candidates=[c.as_dict() for c in candidates], reactions=[r.as_dict() for r in reactions],
                    plan_signature=plan_signature(candidates),
                    phases={"screening_states": len(screening_candidates),
                            "H_removal_endpoints": sum(e.kind == 'dehydrogenated_capture' for e in endpoints),
                            "surface_restoration_endpoints": sum(e.kind == 'regenerated_surface' for e in endpoints)})
        _json_dump(output_dir / "capture_plan.json", plan)
    # Warm-starting changes the actual input coordinates; export one matching
    # signature for those inputs and their external-energy handoff template.
    plan.update(candidates=[c.as_dict() for c in candidates], reactions=[r.as_dict() for r in reactions],
                plan_signature=plan_signature(candidates))
    _json_dump(output_dir / "capture_plan.json", plan)
    _json_dump(output_dir / "capture_energy_import_template.json", energy_import_template(candidates))
    annotate_parent_structure_changes(candidates, records)
    reaction_rows = evaluate_reactions(reactions, records, references,
                                      energy_kind=identity["energy_kind"], potential_V_RHE=potential_V_RHE)
    summary = build_capture_summary(screening_candidates, records, reaction_rows, material_label)
    representatives = capture_representatives(summary)
    state_rows = []
    for c in candidates:
        record = records.get(c.candidate_id, {})
        seed_qa = classify_capture_geometry(c, c.atoms)
        state_rows.append({"candidate_id": c.candidate_id, "kind": c.kind, "parent_id": c.parent_id,
                           "anchor_index": c.anchor_index, "actual_added_coverage": c.actual_added_coverage,
                           "initial_classification": seed_qa["classification"], "initial_geometry_valid": seed_qa["geometry_valid"],
                           "initial_binding_mode": c.metadata.get("binding_mode"),
                           "final_binding_mode": record.get("final_binding_mode"),
                           "initial_carbonate_binding_mode": seed_qa.get('carbonate_binding_mode'),
                           "carbonate_binding_mode": record.get('carbonate_binding_mode'),
                           "endpoint_type": c.metadata.get('endpoint_type'),
                           "reactive_water_indices": c.metadata.get('reactive_water_indices', []),
                           "reactive_water_count": c.metadata.get('reactive_water_count', 0),
                           "reactive_water_retained": record.get('reactive_water_retained'),
                           "reactive_water_environment_accepted": record.get('reactive_water_environment_accepted'),
                           "reactive_water_reaction_observed": record.get('reactive_water_reaction_observed'),
                           "reactive_water_review_reason": record.get('reactive_water_review_reason'),
                           "transferred_h_atom_id": (c.as_dict()['atom_ids'][c.metadata['transferred_h_index']]
                               if c.metadata.get('transferred_h_index') is not None else None),
                           "transferred_h_origin": c.metadata.get('proton_origin'),
                           "carbonate_denticity": record.get('carbonate_denticity'),
                           "carbonate_bound_oxygen_indices": record.get('carbonate_bound_oxygen_indices', []),
                           "carbonate_bound_metal_indices": record.get('carbonate_bound_metal_indices', []),
                           "molecular_anchor_indices": c.metadata.get("molecular_anchor_indices", []),
                           "surface_support_indices": c.metadata.get("surface_support_indices", []),
                           "adsorption_contact_retained": record.get("adsorption_contact_retained"),
                           "declared_contacts_retained": record.get("declared_contacts_retained"),
                           "attachment_site_changed": record.get("attachment_site_changed"),
                           "classification": record.get("classification", "unevaluated"),
                           "energy_eV": record.get("energy_eV"), "converged": record.get("converged", False),
                           "geometry_valid": record.get("geometry_valid", False), "stored_CO2": record.get("stored_CO2", False),
                           "max_framework_movement_vs_parent_A": record.get("max_framework_movement_vs_parent_A"),
                           "surface_review_required": record.get("surface_review_required"),
                           "reason": record.get("reason", "Energy calculation not performed."),
                           "environment_id": c.metadata.get("environment_id"),
                           "environment_type": c.metadata.get("environment_type"),
                           "water_count": c.metadata.get("water_count"),
                           "water_variant": c.metadata.get("water_variant"),
                           "actual_surface_oh_coverage": c.metadata.get("actual_surface_oh_coverage"),
                           "surface_oh_count": len(c.metadata.get("surface_oh_indices", [])),
                           "hydroxylation_mode": c.metadata.get("hydroxylation_mode"),
                           "environment_retained": record.get("environment_retained"),
                           "spectator_water_retained": record.get("spectator_water_retained")})
        for key in ("spectator_surface_species_retained", "frozen_background_energy_eV",
                    "CO2_frozen_interaction_delta_E_eV", "background_reorganization_delta_E_eV",
                    "energy_decomposition_error"):
            state_rows[-1][key] = record.get(key)
    successful_energy_count = sum(_finite(r.get("energy_eV")) for r in records.values())
    result = {"schema_version": SCHEMA_VERSION, "material": material_label, "calculation_identity": identity,
              "candidate_count": len(candidates), "evaluated_state_count": len(records),
              "successful_energy_count": successful_energy_count,
              "converged_state_count": sum(r.get("converged") is True for r in records.values()),
              "rankable_capture_count": sum(row["rankable"] for row in summary),
              "status": ("energy_evaluated" if successful_energy_count else "calculation_failed" if records else "structures_generated_only"),
              "references": references, "states": records, "state_rows": state_rows,
              "reactions": reaction_rows, "capture_summary": summary,
              "interface_comparison": build_interface_comparison(screening_candidates, records, reaction_rows),
              "hydrogen_summary": build_hydrogen_summary(candidates, records, reaction_rows),
              "capture_representatives": representatives,
              "regeneration_summary": build_regeneration_summary(endpoints, records, reaction_rows),
              "regeneration_skipped": regeneration_skipped,
              "screening_state_count": len(screening_candidates),
              "H_removal_endpoint_count": sum(e.kind == 'dehydrogenated_capture' for e in endpoints),
              "surface_restoration_endpoint_count": sum(e.kind == 'regenerated_surface' for e in endpoints),
              "regeneration_endpoint_count": len(endpoints),
              "extended_intermediates_enabled": settings.include_extended_intermediates,
              "site_review": capture_site_review(slab, settings),
              "hydrogen_evaluation_required": settings.include_hydrogen,
              "structural_review": {"reference": "relaxed matched parent", "periodic_axes": "XY only",
                                    "review_displacement_A": FRAMEWORK_REVIEW_DISPLACEMENT_A,
                                    "excludes_candidates": False},
              "initialization": {"parent_first": bool(settings.interface_comparison),
                  "dry_metal_background_symmetry_break": "0.03 A lateral O/OH shift and 8 degree OH tilt; no added force",
                  "molecular_energy_decomposition": "CO2 frozen interaction plus background reorganization"},
              "limitations": ["Electronic energies are screening proxies, not CO2 capacity or capture rates.",
                              "Added O-H coverage is a structural scenario, not a pH-predicted equilibrium or an assigned metal valence.",
                              "KOH/GPE activities, electrode charge, capacitance, and polymer transport are not calculated.",
                              "Net regeneration uses CHE only for imported gibbs_che_u0 energies; barriers and full constant-potential effects are unevaluated.",
                              "H adsorption and H-coupled uptake are endpoint descriptors, not HER rates or measured capture selectivity.",
                              "Oxide/carbonate model accuracy requires representative DFT validation."]}
    _json_dump(output_dir / "capture_results.json", result)
    _write_csv(output_dir / "capture_states.csv", state_rows)
    _write_csv(output_dir / "capture_reactions.csv", reaction_rows)
    _write_csv(output_dir / "capture_summary.csv", summary)
    _write_csv(output_dir / "capture_representatives.csv", representatives)
    _write_csv(output_dir / "capture_regeneration.csv", result["regeneration_summary"])
    _write_csv(output_dir / "capture_interface_comparison.csv", result["interface_comparison"])
    return result
