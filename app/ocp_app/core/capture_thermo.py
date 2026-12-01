"""Balanced surface-capture reactions and optional CHE thermodynamics.

Electronic energies remain delta_E proxies. Potential corrections require
Gibbs energies explicitly referenced to U=0 V vs RHE (gibbs_che_u0).
"""
from __future__ import annotations

import math
from collections import Counter

from .capture_registry import CaptureReaction

RESERVOIR_COMPOSITION = {"CO2": {"C": 1, "O": 2}, "H2O": {"H": 2, "O": 1},
                         "H2": {"H": 2}, "H+": {"H": 1}, "e-": {}}


def validate_reaction(reaction, candidates):
    lookup = {c.candidate_id: c for c in candidates}
    residual = Counter()
    charge = 0.0
    for name, coefficient in reaction.stoichiometry.items():
        if not math.isfinite(coefficient):
            raise ValueError(f"Nonfinite coefficient in {reaction.reaction_id}.")
        if name in RESERVOIR_COMPOSITION:
            composition = RESERVOIR_COMPOSITION[name]
        elif name in lookup:
            composition = Counter(lookup[name].atoms.get_chemical_symbols())
        else:
            raise ValueError(f"Unknown state {name} in {reaction.reaction_id}.")
        for element, n in composition.items():
            residual[element] += coefficient * n
        charge += coefficient * (1 if name == "H+" else -1 if name == "e-" else 0)
    errors = {k: v for k, v in residual.items() if abs(v) > 1e-8}
    if errors or abs(charge) > 1e-8:
        raise ValueError(f"Unbalanced reaction {reaction.reaction_id}: atoms={errors}, charge={charge}.")
    if abs(reaction.stoichiometry.get("H+", 0) - reaction.stoichiometry.get("e-", 0)) > 1e-8:
        raise ValueError("Only balanced proton-electron pairs are supported by the CHE evaluator.")
    return True


def _compact(stoichiometry):
    return {k: float(v) for k, v in stoichiometry.items() if abs(v) > 1e-12}


def build_capture_reactions(candidates):
    base = next(c for c in candidates if c.kind == "base")
    lookup = {c.candidate_id: c for c in candidates}
    reactions = []
    formations = {}
    for c in candidates:
        if not c.parent_id:
            continue
        stoich = {c.candidate_id: 1.0, c.parent_id: -1.0}
        for species, n in c.additions.items():
            if species == "H2":
                stoich["H+"] = stoich.get("H+", 0.0) - 2 * n
                stoich["e-"] = stoich.get("e-", 0.0) - 2 * n
            else:
                stoich[species] = stoich.get(species, 0.0) - n
        role = "capture" if c.co2_indices else "hydrogen_adsorption" if c.kind == "surface_h" else "surface_state_formation"
        reaction = CaptureReaction(f"formation:{c.candidate_id}", _compact(stoich), role, c.candidate_id, c.kind)
        validate_reaction(reaction, candidates)
        formations[c.candidate_id] = reaction
        reactions.append(reaction)
        if c.co2_indices:
            # Reversing uptake restores the exact OH/water parent. This is a
            # paired reaction energy, not an independently computed barrier.
            parent_release = CaptureReaction(
                f"release_to_parent:{c.candidate_id}",
                {name: -n for name, n in reaction.stoichiometry.items()},
                "parent_preserving_release", c.candidate_id,
                "CO2 release to the same OH/water parent; reverse of capture",
            )
            validate_reaction(parent_release, candidates)
            reactions.append(parent_release)
            delta = Counter(c.atoms.get_chemical_symbols())
            for element, n in Counter(base.atoms.get_chemical_symbols()).items():
                delta[element] -= n
            if delta.get("C", 0) != 1:
                continue
            water = delta.get("O", 0) - 2
            protons = delta.get("H", 0) - 2 * water
            # Net restoration to the input solid. This is a stoichiometric
            # thermodynamic comparison, not an asserted elementary pathway.
            release = _compact({c.candidate_id: -1.0, base.candidate_id: 1.0,
                                "CO2": 1.0, "H2O": float(water),
                                "H+": float(protons), "e-": float(protons)})
            role = "oxidative_regeneration" if protons > 0 else "reductive_regeneration" if protons < 0 else "chemical_release"
            reaction = CaptureReaction(f"regeneration:{c.candidate_id}", release, role, c.candidate_id,
                                       "Net restoration to the input surface; kinetics unevaluated")
            validate_reaction(reaction, candidates)
            reactions.append(reaction)
            if protons > 0:
                coupled = CaptureReaction(f"coupled_capture:{c.candidate_id}",
                    {name: -n for name, n in release.items()}, "hydrogen_coupled_capture", c.candidate_id,
                    "Net H+/electron-coupled CO2 uptake from the input surface; no elementary pathway assigned")
                validate_reaction(coupled, candidates)
                reactions.append(coupled)
    # Compare competing states only on the SAME parent and matching local site.
    for capture in candidates:
        if not capture.co2_indices:
            continue
        for competitor in candidates:
            if competitor.parent_id != capture.parent_id or competitor.kind not in {"water_ads", "water_dissociated", "oh_ads", "surface_h"}:
                continue
            matching = capture.anchor_index == competitor.anchor_index
            if competitor.kind == "water_dissociated":
                matching |= capture.anchor_index in competitor.metadata.get("protonated_o_indices", [])
            if not matching:
                continue
            stoich = dict(formations[capture.candidate_id].stoichiometry)
            for name, n in formations[competitor.candidate_id].stoichiometry.items():
                stoich[name] = stoich.get(name, 0.0) - n
            role = "CO2_vs_H" if competitor.kind == "surface_h" else "CO2_vs_OH" if competitor.kind == "oh_ads" else "CO2_vs_water"
            reaction = CaptureReaction(f"competition:{capture.candidate_id}:{competitor.candidate_id}", _compact(stoich), role,
                                       capture.candidate_id, f"Matched-parent exchange with {competitor.kind}")
            validate_reaction(reaction, candidates)
            reactions.append(reaction)
        # A CO2-bearing child of the one-H state compares directly with H-only
        # occupation at identical H content: H_surface + CO2 -> H_CO2_surface.
        parent = lookup.get(capture.parent_id)
        if parent and parent.kind == "surface_h":
            reaction = CaptureReaction(f"competition_H_parent:{capture.candidate_id}",
                formations[capture.candidate_id].stoichiometry, "CO2_vs_H", capture.candidate_id,
                "CO2 uptake from the same one-H parent; identical hydrogen inventory")
            validate_reaction(reaction, candidates)
            reactions.append(reaction)
    return reactions


def _usable(record):
    return (record is not None and record.get("converged") is True and record.get("geometry_valid") is True
            and record.get('reactive_water_environment_accepted') is not False
            and isinstance(record.get("energy_eV"), (int, float)) and math.isfinite(record["energy_eV"]))


def evaluate_reactions(reactions, records, references, *, energy_kind="electronic", potential_V_RHE=0.0):
    if energy_kind not in {"electronic", "gibbs_che_u0"}:
        raise ValueError("Energy kind must be electronic or gibbs_che_u0.")
    if not math.isfinite(potential_V_RHE):
        raise ValueError("Potential must be finite.")
    rows = []
    for reaction in reactions:
        missing = []
        energy = 0.0
        for name, coefficient in reaction.stoichiometry.items():
            if name == "e-":
                continue
            if name == "H+":
                value = references.get("H2")
                value = 0.5 * value if isinstance(value, (int, float)) and math.isfinite(value) else None
            elif name in RESERVOIR_COMPOSITION:
                value = references.get(name)
            else:
                record = records.get(name)
                value = record.get("energy_eV") if _usable(record) else None
            if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
                missing.append(name)
            else:
                energy += coefficient * value
        candidate = records.get(reaction.candidate_id, {})
        # A detached/reconstructed competitor is not the advertised adsorbed
        # OH/water reference, even if its optimizer converged.
        if reaction.role in {"CO2_vs_OH", "CO2_vs_water", "CO2_vs_H"}:
            expected = {"surface_H_on_O", "surface_H_on_metal"} if reaction.role == "CO2_vs_H" else {"surface_OH"} if reaction.role == "CO2_vs_OH" else {"molecular_water", "dissociated_water"}
            for name, coefficient in reaction.stoichiometry.items():
                if coefficient < 0 and name in records and records[name].get("classification") not in expected:
                    if name not in missing:
                        missing.append(name)
        n_pairs = reaction.stoichiometry.get("H+", 0.0)
        available = not missing
        # mu(H+)+mu(e-) = 1/2 G(H2) - U_RHE in eV.
        at_u = energy - n_pairs * potential_V_RHE if available and energy_kind == "gibbs_che_u0" else None
        regeneration = reaction.role in {"parent_preserving_release", "oxidative_regeneration", "reductive_regeneration", "chemical_release"}
        rows.append({
            **reaction.as_dict(), "energy_kind": energy_kind,
            "delta_E_proxy_eV": energy if available and energy_kind == "electronic" else None,
            "delta_G_U0_eV": energy if available and energy_kind == "gibbs_che_u0" else None,
            "delta_G_at_U_eV": at_u, "potential_V_RHE": potential_V_RHE if at_u is not None else None,
            "electron_pairs_released": n_pairs,
            "available": available, "missing_states": missing,
            "stored_CO2": bool(candidate.get("stored_CO2", False)),
            "candidate_classification": candidate.get("classification", "unevaluated"),
            "regeneration_thermodynamics_evaluated": bool(regeneration and at_u is not None and candidate.get("stored_CO2")),
            "kinetics_evaluated": False,
        })
    return rows


def build_capture_summary(candidates, records, reaction_rows, material_label=""):
    lookup = {c.candidate_id: c for c in candidates}
    formation = {r["candidate_id"]: r for r in reaction_rows if r["role"] == "capture"}
    release = {r["candidate_id"]: r for r in reaction_rows if r["role"] in {"oxidative_regeneration", "reductive_regeneration", "chemical_release"}}
    parent_release = {r["candidate_id"]: r for r in reaction_rows if r["role"] == "parent_preserving_release"}
    rows = []
    for c in candidates:
        if not c.co2_indices:
            continue
        record = records.get(c.candidate_id, {})
        form, regen = formation.get(c.candidate_id, {}), release.get(c.candidate_id, {})
        same_parent = parent_release.get(c.candidate_id, {})
        parent = lookup.get(c.parent_id)
        rankable = bool(form.get("available") and record.get("stored_CO2") and _usable(record))
        parent_record = records.get(c.parent_id, {})
        parent_classification = parent_record.get("classification", "unevaluated")
        expected_parent = {"water_ads": "molecular_water", "water_dissociated": "dissociated_water",
                           "oh_ads": "surface_OH", "protonated_surface": "protonated_surface"}
        if parent and parent.kind in expected_parent and parent_classification != expected_parent[parent.kind]:
            rankable = False
        if parent and parent.kind == "surface_h" and not parent_record.get("hydrogen_adsorbed"):
            rankable = False
        if parent and parent.metadata.get("environment_id") and parent_record.get("environment_retained") is not True:
            rankable = False
        if c.metadata.get("environment_id") and record.get("spectator_water_retained") is not True:
            rankable = False
        # Missing fields retain the external/legacy energy-import contract;
        # an explicitly observed spectator loss must not become a capture rank.
        spectator_surface_retained = record.get("spectator_surface_species_retained") is not False
        if not spectator_surface_retained:
            rankable = False
        rows.append({
            "material": material_label, "candidate_id": c.candidate_id,
            "parent_id": c.parent_id, "background_id": c.background_id,
            "requested_coverage": c.requested_coverage, "actual_added_coverage": c.actual_added_coverage,
            "parent_kind": parent.kind if parent else "", "seed_kind": c.kind,
            "parent_classification": parent_classification,
            "initial_binding_mode": c.metadata.get("binding_mode"),
            "final_binding_mode": record.get("final_binding_mode"),
            "carbonate_binding_mode": record.get('carbonate_binding_mode'),
            "adsorption_contact_retained": record.get("adsorption_contact_retained"),
            "attachment_site_changed": record.get("attachment_site_changed"),
            "classification": record.get("classification", "unevaluated"),
            "max_framework_movement_vs_parent_A": record.get("max_framework_movement_vs_parent_A"),
            "rms_framework_movement_vs_parent_A": record.get("rms_framework_movement_vs_parent_A"),
            "surface_review_required": record.get("surface_review_required"),
            "capture_delta_E_eV": form.get("delta_E_proxy_eV"),
            "parent_formation_delta_E_eV": next((r.get("delta_E_proxy_eV") for r in reaction_rows
                                                 if r["reaction_id"] == f"formation:{c.parent_id}" and r["available"]),
                                                0.0 if parent and parent.kind == "base" and _usable(parent_record) else None),
            "capture_delta_G_U0_eV": form.get("delta_G_U0_eV"),
            "parent_release_delta_E_eV": same_parent.get("delta_E_proxy_eV"),
            "parent_release_delta_G_at_U_eV": same_parent.get("delta_G_at_U_eV"),
            "parent_release_available": bool(same_parent.get("available") and rankable),
            "regeneration_delta_E_eV": regen.get("delta_E_proxy_eV"),
            "regeneration_role": regen.get("role"), "regeneration_delta_G_at_U_eV": regen.get("delta_G_at_U_eV"),
            "regeneration_available": bool(regen.get("available") and rankable),
            "regeneration_electron_pairs": regen.get("electron_pairs_released"),
            "regeneration_same_as_parent_release": c.parent_id == candidates[0].candidate_id,
            "regeneration_evaluated": regen.get("regeneration_thermodynamics_evaluated", False),
            "rankable": rankable, "converged": record.get("converged", False),
            "geometry_valid": record.get("geometry_valid", False),
            "spectator_surface_species_retained": record.get("spectator_surface_species_retained"),
            "reason": record.get("reason", "") or ("" if spectator_surface_retained else
                       "Surface O/OH spectators changed identity or left the surface."),
        })
    # No fabricated aggregate score: order within parent/state groups only.
    return sorted(rows, key=lambda row: (row["parent_id"], not row["rankable"],
                                        row["capture_delta_E_eV"] if row["capture_delta_E_eV"] is not None else
                                        row["capture_delta_G_U0_eV"] if row["capture_delta_G_U0_eV"] is not None else math.inf))


def capture_representatives(summary):
    """A minimum per matched parent and actual storage species, not a capacity."""
    best = {}
    for row in summary:
        if not row["rankable"]:
            continue
        key = (row["material"], row["parent_id"], row["classification"])
        energy = row["capture_delta_E_eV"] if row["capture_delta_E_eV"] is not None else row["capture_delta_G_U0_eV"]
        previous = best.get(key)
        if previous is None or energy < previous[0]:
            best[key] = (energy, row)
    return [pair[1] for _, pair in sorted(best.items())]


def build_hydrogen_summary(candidates, records, reaction_rows):
    """One-H endpoint descriptors, without converting them into HER rates."""
    formation = {r["candidate_id"]: r for r in reaction_rows if r["role"] == "hydrogen_adsorption"}
    rows = []
    lookup = {c.candidate_id: c for c in candidates}
    for c in candidates:
        if c.kind != "surface_h":
            continue
        record, reaction = records.get(c.candidate_id, {}), formation.get(c.candidate_id, {})
        adsorbed = bool(record.get("hydrogen_adsorbed"))
        available = bool(reaction.get("available") and adsorbed)
        parent = lookup[c.parent_id]
        expected = {"water_ads": "molecular_water", "water_dissociated": "dissociated_water",
                    "oh_ads": "surface_OH", "protonated_surface": "protonated_surface"}.get(parent.kind)
        parent_valid = expected is None or records.get(c.parent_id, {}).get("classification") == expected
        if parent.metadata.get('environment_id'):
            parent_valid = bool(parent_valid and records.get(c.parent_id, {}).get('environment_retained') is True
                                and record.get('spectator_water_retained') is True)
        spectator_surface_retained = record.get('spectator_surface_species_retained') is not False
        available = available and parent_valid and spectator_surface_retained
        status = ("unconverged" if not record.get("converged") else "parent_changed" if not parent_valid
                  else "spectator_environment_changed" if not spectator_surface_retained
                  else "unbound_or_H2" if not adsorbed else "site_migrated" if record.get("hydrogen_site_changed")
                  else "bound_at_seed_site")
        rows.append({"candidate_id": c.candidate_id, "parent_id": c.parent_id,
                     "anchor_index": c.anchor_index, "seed": c.metadata["hydrogen_seed"],
                     "classification": record.get("classification", "unevaluated"),
                     "hydrogen_site_changed": record.get("hydrogen_site_changed"),
                     "hydrogen_bound_to_indices": record.get("hydrogen_bound_to_indices", []),
                     "evaluation_status": status,
                     "delta_E_H_eV": reaction.get("delta_E_proxy_eV") if available else None,
                     "delta_G_H_at_U_eV": reaction.get("delta_G_at_U_eV") if available else None,
                     "converged": record.get("converged", False), "adsorbed": adsorbed,
            "spectator_surface_species_retained": record.get('spectator_surface_species_retained'),
                     "available": available, "HER_kinetics_evaluated": False})
    return rows


def build_interface_comparison(candidates, records, reaction_rows):
    """Matched-parent CO2 uptake, including molecular binding; never a capacity score."""
    lookup = {c.candidate_id: c for c in candidates}
    formation = {r['candidate_id']: r for r in reaction_rows if r['role'] == 'capture'}
    bound = {'molecular_CO2_adsorbed', 'activated_CO2', 'surface_carbonate', 'surface_bicarbonate'}
    rows = []
    for candidate in candidates:
        if not candidate.co2_indices or candidate.parent_id not in lookup:
            continue
        parent = lookup[candidate.parent_id]
        environment = parent.metadata
        if not environment.get('environment_id'):
            continue
        record = records.get(candidate.candidate_id, {})
        parent_record = records.get(parent.candidate_id, {})
        reaction = formation.get(candidate.candidate_id, {})
        retained = parent_record.get('environment_retained') is True
        spectator_surface_retained = record.get('spectator_surface_species_retained') is not False
        available = bool(reaction.get('available') and _usable(record) and _usable(parent_record)
                         and retained and record.get('spectator_water_retained') is True
                         and spectator_surface_retained
                         and record.get('classification') in bound)
        rows.append({
            'candidate_id': candidate.candidate_id, 'parent_id': parent.candidate_id,
            'environment_id': environment['environment_id'],
            'environment_type': environment.get('environment_type'),
            'water_count': environment.get('water_count', 0),
            'reactive_water_count': environment.get('reactive_water_count', 0),
            'reactive_water_indices': environment.get('reactive_water_indices', []),
            'reactive_water_retained': record.get('reactive_water_retained'),
            'reactive_water_environment_accepted': record.get('reactive_water_environment_accepted'),
            'reactive_water_reaction_observed': record.get('reactive_water_reaction_observed'),
            'reactive_water_review_reason': record.get('reactive_water_review_reason'),
            'water_variant': environment.get('water_variant', 0),
            'water_seed': environment.get('water_seed'),
            'water_loading_g_cm3': environment.get('water_loading_g_cm3'),
            'hydroxylation_mode': environment.get('hydroxylation_mode'),
            'requested_surface_oh_coverage': environment.get('requested_surface_oh_coverage', 0.0),
            'actual_surface_oh_coverage': environment.get('actual_surface_oh_coverage', 0.0),
            'lattice_oh_coverage': parent.actual_added_coverage if environment.get('hydroxylation_mode') == 'lattice_O_protonation' else 0.0,
            'anchor_index': candidate.anchor_index,
            'classification': record.get('classification', 'unevaluated'),
            'environment_retained': retained, 'spectator_water_retained': record.get('spectator_water_retained') is True,
            'spectator_surface_species_retained': record.get('spectator_surface_species_retained'),
            'available': available,
            'energy_kind': reaction.get('energy_kind', 'electronic'),
            'delta_E_eV': reaction.get('delta_E_proxy_eV') if available else None,
            'delta_G_U0_eV': reaction.get('delta_G_U0_eV') if available else None,
            'reaction_id': reaction.get('reaction_id'),
            'reason': ('Matched parent, water inventory and CO2 reference.' if available else
                       'Surface O/OH spectators changed identity or left the surface.' if not spectator_surface_retained else
                       'Parent environment changed or parent/CO2 state is unbound, unevaluated or unconverged.'),
            'capacity_evaluated': False, 'equilibrium_OH_coverage_evaluated': False,
        })
    return rows
