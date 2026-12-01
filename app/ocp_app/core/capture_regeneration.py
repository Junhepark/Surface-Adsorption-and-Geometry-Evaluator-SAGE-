"""Relaxed capture endpoints and matched CO2-retention/release balances.

This is an endpoint screen, not a constant-potential trajectory or a barrier.
Only a single H actually bound to a stored bicarbonate group is removed.
Optional surface restoration removes only the tracked feed CO2 atoms and
returns a displaced H to its original, atom-identified parent binding site.
"""
from __future__ import annotations

from collections import Counter
import numpy as np
from ase.constraints import FixAtoms
from ase.data import covalent_radii

from .capture_registry import CaptureCandidate, CaptureReaction
from .capture_geometry import NONMETALS, distance, displacement, _attached_h, _safe_seed
from .capture_thermo import validate_reaction


def generate_regeneration_endpoints(candidates, records, representatives, limit, *,
                                    include_surface_restoration=False):
    if type(include_surface_restoration) is not bool:
        raise ValueError("Surface restoration must be a boolean.")
    lookup = {c.candidate_id: c for c in candidates}
    endpoints, skipped = [], []
    for row in representatives:
        candidate = lookup[row["candidate_id"]]
        record = records[candidate.candidate_id]
        hydrogens = record.get("group_h_indices", [])
        if record.get("classification") != "surface_bicarbonate" or len(hydrogens) != 1:
            skipped.append({"candidate_id": candidate.candidate_id, "reason": "No unique bicarbonate-group H; H-removal endpoint not assigned."})
            continue
        if len(endpoints) >= limit:
            skipped.append({"candidate_id": candidate.candidate_id, "reason": "Representative endpoint budget reached."})
            continue
        h = hydrogens[0]
        if candidate.atoms[h].symbol != "H" or not record.get("converged") or not record.get("geometry_valid"):
            continue
        if record.get('reactive_water_environment_accepted') is False:
            skipped.append({'candidate_id': candidate.candidate_id,
                            'reason': 'Tracked reactive water retention failed; no H-removal endpoint was assigned.'})
            continue
        reactive_water = None
        if candidate.metadata.get('reactive_single_water'):
            try:
                reactive_water = _reactive_water_inventory(candidate)
                if record.get('reactive_water_environment_accepted') is not True:
                    raise ValueError('Tracked reactive water retention is unverified.')
                if h in reactive_water:
                    raise ValueError('The selected H belongs to the tracked reactive water; no water atom was removed.')
            except ValueError as error:
                skipped.append({'candidate_id': candidate.candidate_id, 'reason': str(error)})
                continue
        fixed_h = set(candidate.metadata.get('fixed_framework_indices', []))
        for constraint in candidate.atoms.constraints:
            if isinstance(constraint, FixAtoms):
                fixed_h.update(int(i) for i in constraint.get_indices())
        if h in fixed_h:
            skipped.append({'candidate_id': candidate.candidate_id,
                            'reason': 'The bicarbonate H is fixed by an explicit constraint; no H was removed.'})
            continue
        atoms = candidate.atoms.copy()
        atoms.positions = np.asarray(record["positions_A"])
        stable_ids = np.asarray(atoms.arrays.get("capture_atom_id", np.arange(len(atoms))), dtype=int)
        removed_id = int(stable_ids[h])
        keep = [i for i in range(len(atoms)) if i != h]
        remap = {old: new for new, old in enumerate(keep)}
        del atoms[h]
        atoms.set_array("capture_atom_id", stable_ids[keep])
        origins = [candidate.origins[i] for i in keep]
        co2 = tuple(remap[i] for i in candidate.co2_indices)
        endpoint = CaptureCandidate(
            candidate.candidate_id + f".remove_H{removed_id}", atoms, "dehydrogenated_capture", candidate.background_id,
            parent_id=candidate.candidate_id, additions={"H2": -0.5},
            anchor_index=remap.get(candidate.anchor_index), co2_indices=co2, origins=origins,
            requested_coverage=candidate.requested_coverage, actual_added_coverage=candidate.actual_added_coverage,
            metadata={"source_capture_id": candidate.candidate_id, "removed_h_atom_id": removed_id,
                      "removed_h_origin": candidate.origins[h], "source_parent_id": candidate.parent_id,
                      "initial_positions_source": "converged_capture", "oxidation_state_assignment": "not_assigned",
                      "fixed_framework_indices": [remap[i] for i in candidate.metadata.get("fixed_framework_indices", []) if i in remap]},
        )
        if candidate.metadata.get('interface_comparison'):
            keys = ('interface_comparison', 'environment_id', 'environment_type', 'dry_parent_id',
                    'water_count', 'water_variant', 'water_seed', 'water_height_A', 'water_depth_A',
                    'water_layer_z_bounds_A', 'surface_top_z_A', 'water_loading_g_cm3',
                    'hydroxylation_mode', 'requested_surface_oh_coverage', 'actual_surface_oh_coverage')
            endpoint.metadata.update({key: candidate.metadata[key] for key in keys if key in candidate.metadata})
            endpoint.metadata['surface_oh_indices'] = [remap[i] for i in candidate.metadata.get('surface_oh_indices', []) if i in remap]
            endpoint.metadata['water_molecule_indices'] = [[remap[i] for i in group if i in remap]
                for group in candidate.metadata.get('water_molecule_indices', [])]
        if reactive_water is not None:
            endpoint.metadata.update(reactive_single_water=True, reactive_water_count=1,
                reactive_water_indices=[remap[i] for i in reactive_water])
        endpoints.append(endpoint)
    if include_surface_restoration:
        for endpoint in endpoints:
            endpoint.metadata['endpoint_type'] = 'H_removal'
        restored, restoration_skipped = _surface_restoration_endpoints(
            lookup, records, representatives, limit)
        endpoints.extend(restored)
        skipped.extend(restoration_skipped)
    return endpoints, skipped


def _reactive_water_inventory(candidate):
    water = candidate.metadata.get('reactive_water_indices', [])
    if (type(candidate.metadata.get('reactive_water_count')) is not int
            or candidate.metadata['reactive_water_count'] != 1
            or not isinstance(water, (list, tuple)) or len(water) != 3
            or any(type(i) is not int or i < 0 or i >= len(candidate.atoms) for i in water)
            or len(set(water)) != 3
            or [candidate.atoms[i].symbol for i in water] != ['O', 'H', 'H']
            or len(candidate.origins) != len(candidate.atoms)
            or any(candidate.origins[i] != 'water_reservoir' for i in water)):
        raise ValueError('Tracked reactive water atom identity or origin is missing or changed.')
    atom_ids = candidate.as_dict()['atom_ids']
    if len(atom_ids) != len(candidate.atoms) or len(set(atom_ids)) != len(atom_ids):
        raise ValueError('Tracked reactive water stable atom IDs are invalid.')
    return list(water)


def _identified_atoms(candidate, record):
    """Read the existing record order; never guess an atom reorder or identity."""
    ids = candidate.as_dict()['atom_ids']
    if len(ids) != len(candidate.atoms) or len(set(ids)) != len(ids):
        raise ValueError('Missing or duplicate stable atom IDs.')
    if len(candidate.origins) != len(candidate.atoms):
        raise ValueError('Missing atom origins.')
    if record.get('atom_ids') is not None and record['atom_ids'] != ids:
        raise ValueError('Record atom IDs do not match the candidate order.')
    positions = np.asarray(record.get('positions_A'), dtype=float)
    if positions.shape != candidate.atoms.positions.shape or not np.isfinite(positions).all():
        raise ValueError('Missing or invalid converged coordinates.')
    if not record.get('converged') or not record.get('geometry_valid'):
        raise ValueError('A converged, valid source and parent are required.')
    if record.get('spectator_surface_species_retained') is False:
        raise ValueError('Spectator surface species were lost.')
    if record.get('reactive_water_environment_accepted') is False:
        raise ValueError('Tracked reactive water retention failed.')
    if candidate.metadata.get('reactive_single_water'):
        _reactive_water_inventory(candidate)
        if record.get('reactive_water_environment_accepted') is not True:
            raise ValueError('Tracked reactive water retention is unverified.')
    if record.get('cell_A') is not None and not np.allclose(
            np.asarray(record['cell_A']), candidate.atoms.cell.array, atol=1e-5):
        raise ValueError('The converged record changed the planned cell.')
    if record.get('PBC') is not None and not np.array_equal(record['PBC'], candidate.atoms.pbc):
        raise ValueError('The converged record changed the planned periodicity.')
    if candidate.metadata.get('environment_id'):
        if record.get('spectator_water_retained') is not True:
            raise ValueError('Spectator water retention is unverified or failed.')
    atoms = candidate.atoms.copy()
    atoms.positions = positions
    return atoms, ids


def _constraint_indices(atoms):
    fixed = set()
    for constraint in atoms.constraints:
        # The existing capture optimizer deliberately retains FixAtoms only;
        # do not claim another user constraint survives this endpoint path.
        if not isinstance(constraint, FixAtoms):
            raise ValueError('Only the existing optimizer-preserved FixAtoms constraint is supported for restoration.')
        indices = constraint.get_indices()
        fixed.update(int(i) for i in np.asarray(indices).ravel())
    return fixed


def _original_h_site(parent, atoms, hydrogen):
    oxygens = [i for i, atom in enumerate(atoms)
               if atom.symbol == 'O' and distance(atoms, hydrogen, i) < 1.25]
    if len(oxygens) == 1:
        return oxygens[0]
    if oxygens:
        raise ValueError('The original H has an ambiguous O donor.')
    metals = [i for i, atom in enumerate(atoms)
              if atom.symbol not in NONMETALS and
              distance(atoms, hydrogen, i) < covalent_radii[1] + covalent_radii[atom.number] + .25]
    if (parent.kind == 'surface_h' and parent.metadata.get('h_index') == hydrogen
            and parent.anchor_index in metals):
        return parent.anchor_index
    if len(metals) == 1:
        return metals[0]
    raise ValueError('The original H binding site is missing or ambiguous.')


def _remapped_parent_environment(parent, parent_to_new):
    # Reuse the same OH/water background after restoring its atoms. Source
    # capture metadata can contain a transferred-proton exception, so the
    # original parent is the authoritative environment for this endpoint.
    keys = ('interface_comparison', 'environment_id', 'environment_type', 'dry_parent_id',
            'water_count', 'water_variant', 'water_seed', 'water_height_A', 'water_depth_A',
            'water_layer_z_bounds_A', 'surface_top_z_A', 'water_loading_g_cm3',
            'hydroxylation_mode', 'requested_surface_oh_coverage', 'actual_surface_oh_coverage',
            'oxidation_mode', 'requested_surface_o_coverage', 'actual_surface_o_coverage',
            'interface_model_scope', 'reactive_single_water', 'reactive_water_count')
    metadata = {key: parent.metadata[key] for key in keys if key in parent.metadata}
    for key in ('surface_oh_indices', 'surface_o_indices', 'protonated_o_indices', 'water_indices',
                'reactive_water_indices'):
        if key in parent.metadata:
            metadata[key] = [parent_to_new[i] for i in parent.metadata[key]]
    for key in ('oh_o_index', 'oh_h_index', 'oh_support_metal_index'):
        if key in parent.metadata:
            metadata[key] = parent_to_new[parent.metadata[key]]
    if 'water_molecule_indices' in parent.metadata:
        metadata['water_molecule_indices'] = [
            [parent_to_new[i] for i in group] for group in parent.metadata['water_molecule_indices']]
    return metadata


def _surface_restoration_endpoints(lookup, records, representatives, limit):
    endpoints, skipped, seen = [], [], set()
    for row in representatives:
        source_id = row['candidate_id']
        if source_id in seen:
            continue
        seen.add(source_id)
        try:
            source = lookup[source_id]
            record = records.get(source_id, {})
            if (record.get('classification') not in {'surface_carbonate', 'surface_bicarbonate'}
                    or record.get('stored_CO2') is not True):
                raise ValueError('No verified surface carbonate/bicarbonate source.')
            if len(endpoints) >= limit:
                raise ValueError('Surface-restoration endpoint budget reached.')
            parent = lookup.get(source.parent_id)
            if parent is None:
                raise ValueError('The exact capture parent is missing.')
            atoms, ids = _identified_atoms(source, record)
            parent_atoms, parent_ids = _identified_atoms(parent, records.get(parent.candidate_id, {}))
            if (not np.allclose(atoms.cell.array, parent_atoms.cell.array, atol=1e-5)
                    or not np.array_equal(atoms.pbc, parent_atoms.pbc)):
                raise ValueError('The source and original parent cell/periodicity differ.')
            source_identity = record.get('calculation_identity')
            parent_identity = records[parent.candidate_id].get('calculation_identity')
            if source_identity is not None and parent_identity is not None and source_identity != parent_identity:
                raise ValueError('The source and original parent calculation identities differ.')
            if parent.metadata.get('environment_id') and records[parent.candidate_id].get('environment_retained') is not True:
                raise ValueError('The original OH/water parent has changed.')
            feed = tuple(source.co2_indices)
            if (len(feed) != 3 or len(set(feed)) != 3 or
                    any(type(i) not in (int, np.int64, np.int32) or i < 0 or i >= len(atoms) for i in feed) or
                    [atoms[i].symbol for i in feed] != ['C', 'O', 'O'] or
                    any(source.origins[i] != 'feed_CO2' for i in feed)):
                raise ValueError('A unique, origin-tracked feed CO2 is required.')
            keep = [i for i in range(len(atoms)) if i not in feed]
            remaining_ids = [ids[i] for i in keep]
            if set(remaining_ids) != set(parent_ids) or len(remaining_ids) != len(parent_ids):
                raise ValueError('Removing CO2 does not recover the exact parent atom inventory.')
            parent_by_id = {atom_id: i for i, atom_id in enumerate(parent_ids)}
            source_by_id = {atom_id: i for i, atom_id in enumerate(ids)}
            if any(atoms[i].symbol != parent_atoms[parent_by_id[ids[i]]].symbol or
                   source.origins[i] != parent.origins[parent_by_id[ids[i]]] for i in keep):
                raise ValueError('Parent element/origin identity differs.')
            constrained = _constraint_indices(atoms)
            if constrained.intersection(feed):
                raise ValueError('A constrained feed atom cannot be removed.')
            constrained.update(source.metadata.get('fixed_framework_indices', []))
            group_h = record.get('group_h_indices', [])
            if (not isinstance(group_h, (list, tuple)) or len(set(group_h)) != len(group_h) or
                    any(not isinstance(h, (int, np.integer)) or h < 0 or h >= len(atoms) or
                        atoms[h].symbol != 'H' for h in group_h)):
                raise ValueError('Capture-group H identity is invalid.')
            expected_h_count = 1 if record['classification'] == 'surface_bicarbonate' else 0
            if len(group_h) != expected_h_count:
                raise ValueError('Capture-group H count is ambiguous.')
            feed_h = sorted({h for oxygen in feed[1:] for h in _attached_h(atoms, oxygen)})
            if not set(feed_h).issubset(group_h):
                raise ValueError('A feed O has an untracked H.')
            returned = []
            for h in feed_h:
                if h in constrained:
                    raise ValueError('A fixed H cannot be returned to its original site.')
                original_h = parent_by_id.get(ids[h])
                if original_h is None:
                    raise ValueError('The same H is absent from the original parent.')
                original_site = _original_h_site(parent, parent_atoms, original_h)
                site_id = parent_ids[original_site]
                site = source_by_id[site_id]
                vector = displacement(parent_atoms, parent_atoms.positions[original_site], parent_atoms.positions[original_h])
                atoms.positions[h] = atoms.positions[site] + vector
                returned.append({'h_atom_id': int(ids[h]), 'original_binding_atom_id': int(site_id),
                                 'h_origin': source.origins[h]})
            restored = atoms[keep]
            if len(restored.constraints) != len(atoms.constraints):
                raise ValueError('A constraint could not be preserved during CO2 removal.')
            restored.set_array('capture_atom_id', np.asarray(remaining_ids, dtype=int))
            if not _safe_seed(restored, 0):
                raise ValueError('Returning the original H causes an invalid short contact.')
            remap = {old: new for new, old in enumerate(keep)}
            parent_to_new = {i: remap[source_by_id[atom_id]] for i, atom_id in enumerate(parent_ids)}
            metadata = _remapped_parent_environment(parent, parent_to_new)
            metadata.update(endpoint_type='surface_restoration', source_capture_id=source_id,
                source_parent_id=source.parent_id, initial_positions_source='converged_capture',
                oxidation_state_assignment='not_assigned', released_co2_atom_ids=[int(ids[i]) for i in feed],
                released_co2_origins=[source.origins[i] for i in feed], returned_h_atoms=returned,
                fixed_framework_indices=[remap[i] for i in source.metadata.get('fixed_framework_indices', [])],
                actual_CO2_release_verified=False, kinetics_evaluated=False,
                restoration_scope='Independent host endpoint after tracked CO2 separation and same-H return; no desorption trajectory or barrier.')
            endpoints.append(CaptureCandidate(source_id + '.restore_surface', restored, 'regenerated_surface',
                source.background_id, parent_id=source_id, additions={'CO2': -1.0},
                anchor_index=remap.get(source.anchor_index), co2_indices=(),
                origins=[source.origins[i] for i in keep], requested_coverage=source.requested_coverage,
                actual_added_coverage=source.actual_added_coverage, metadata=metadata))
        except (ValueError, KeyError, IndexError, TypeError) as error:
            skipped.append({'candidate_id': source_id, 'endpoint_type': 'surface_restoration',
                            'reason': str(error)})
    return endpoints, skipped


def _restoration(endpoint, reference, role, code):
    delta = Counter(endpoint.atoms.get_chemical_symbols())
    delta.subtract(Counter(reference.atoms.get_chemical_symbols()))
    nonreservoir = {k: v for k, v in delta.items() if k not in {"H", "O", "C"} and v}
    if nonreservoir or delta.get("C", 0) != 1:
        return None
    water = delta.get("O", 0) - 2
    protons = delta.get("H", 0) - 2 * water
    stoich = {endpoint.candidate_id: -1.0, reference.candidate_id: 1.0, "CO2": 1.0,
              "H2O": float(water), "H+": float(protons), "e-": float(protons)}
    return CaptureReaction(code + ":" + endpoint.candidate_id,
                           {k: v for k, v in stoich.items() if v}, role,
                           endpoint.metadata["source_capture_id"], "CO2 release endpoint balance; no path or barrier")


def build_regeneration_endpoint_reactions(candidates, endpoints):
    lookup = {c.candidate_id: c for c in candidates}
    base = next(c for c in candidates if c.kind == "base")
    reactions = []
    for endpoint in endpoints:
        source = lookup[endpoint.parent_id]
        if endpoint.kind == 'regenerated_surface':
            reactions.append(CaptureReaction('surface_restoration:' + endpoint.candidate_id,
                {source.candidate_id: -1.0, endpoint.candidate_id: 1.0, 'CO2': 1.0},
                'capture_surface_restoration', source.candidate_id,
                'Relaxed restored surface + CO2 reference; endpoint balance, no path or barrier'))
            continue
        removal = CaptureReaction("remove_H:" + endpoint.candidate_id,
            {source.candidate_id: -1.0, endpoint.candidate_id: 1.0, "H+": 1.0, "e-": 1.0},
            "capture_H_removal", source.candidate_id, "H removal with CO2 present; endpoint optimization")
        reactions.append(removal)
        # A surface_H parent must lose that same added H to close a one-H
        # activation cycle. OH/water parents are restored with explicit water
        # and proton/electron reservoirs instead of silently deleting oxygen.
        parent = lookup[source.parent_id]
        reference = lookup[parent.parent_id] if parent.kind == "surface_h" else parent
        for target, role, code in ((reference, "post_H_release_to_parent", "post_H_parent"),
                                   (base, "post_H_release_to_input", "post_H_input")):
            reaction = _restoration(endpoint, target, role, code)
            if reaction is not None:
                reactions.append(reaction)
    for reaction in reactions:
        validate_reaction(reaction, candidates + endpoints)
    return reactions


def build_regeneration_summary(endpoints, records, reaction_rows):
    rows = []
    for endpoint in endpoints:
        state = records.get(endpoint.candidate_id, {})
        matching = [r for r in reaction_rows if r["candidate_id"] == endpoint.parent_id
                    and endpoint.candidate_id in r["stoichiometry"]]
        by_role = {r["role"]: r for r in matching}
        if endpoint.kind == 'regenerated_surface':
            rows.append(_surface_restoration_summary(endpoint, state, by_role))
            continue
        usable = state.get("converged") is True and state.get("geometry_valid") is True
        usable = usable and state.get('reactive_water_environment_accepted') is not False
        if endpoint.metadata.get('reactive_single_water'):
            usable = usable and state.get('reactive_water_environment_accepted') is True
        if endpoint.metadata.get('environment_id'):
            usable = usable and state.get('spectator_water_retained') is True
        retained = bool(usable and state.get("stored_CO2"))
        # A different surface H can reprotonate the carbon group after the
        # selected H is removed. Report its final species, not the seed target.
        retained_outcome = ("bicarbonate_retained" if state.get("classification") == "surface_bicarbonate"
                            else "carbonate_retained")
        outcome = ("unconverged_or_invalid" if not usable else retained_outcome if retained
                   else "molecular_CO2_endpoint" if state.get("classification") in {"activated_CO2", "molecular_CO2_adsorbed", "CO2_desorbed"}
                   else "other_carbon_state")
        row = {"candidate_id": endpoint.parent_id, "endpoint_id": endpoint.candidate_id,
               "removed_h_atom_id": endpoint.metadata["removed_h_atom_id"],
               "removed_h_origin": endpoint.metadata["removed_h_origin"],
               "classification": state.get("classification", "unevaluated"), "outcome": outcome,
               "converged": state.get("converged", False), "geometry_valid": state.get("geometry_valid", False),
               "kinetics_evaluated": False, "max_framework_movement_vs_capture_A": state.get("max_framework_movement_vs_parent_A")}
        if endpoint.metadata.get('reactive_single_water'):
            row.update(_reactive_water_summary(endpoint, state))
        for label, role in (("H_removal", "capture_H_removal"), ("parent_release", "post_H_release_to_parent"),
                            ("input_release", "post_H_release_to_input")):
            reaction = by_role.get(role, {})
            row[label + "_available"] = bool(usable and reaction.get("available"))
            row[label + "_delta_E_eV"] = reaction.get("delta_E_proxy_eV") if row[label + "_available"] else None
            row[label + "_delta_G_at_U_eV"] = reaction.get("delta_G_at_U_eV") if row[label + "_available"] else None
            row[label + "_electron_pairs"] = reaction.get("electron_pairs_released")
        # Include the explicitly balanced water/H reservoirs in endpoint
        # comparisons. Equal CHE voltage slopes only hold when release after
        # H removal needs zero additional proton/electron pairs.
        for label in ("parent", "input"):
            for kind, source_key in (("E", label + "_release_delta_E_eV"), ("G", label + "_release_delta_G_at_U_eV")):
                value = row[source_key]
                row[f"retention_minus_{label}_release_delta_{kind}_eV"] = -value if retained and value is not None else None
            row[label + "_comparison_same_electron_balance"] = row[label + "_release_electron_pairs"] == 0 if row[label + "_release_available"] else None
        rows.append(row)
    return rows


def _surface_restoration_summary(endpoint, state, by_role):
    usable = state.get('converged') is True and state.get('geometry_valid') is True
    usable = usable and state.get('spectator_surface_species_retained') is not False
    usable = usable and state.get('reactive_water_environment_accepted') is not False
    if endpoint.metadata.get('reactive_single_water'):
        usable = usable and state.get('reactive_water_environment_accepted') is True
    if endpoint.metadata.get('environment_id'):
        usable = (usable and state.get('spectator_water_retained') is True
                  and state.get('spectator_surface_species_retained') is True
                  and state.get('environment_retained') is True)
    reaction = by_role.get('capture_surface_restoration', {})
    available = bool(usable and reaction.get('available'))
    row = {'candidate_id': endpoint.parent_id, 'endpoint_id': endpoint.candidate_id,
           'endpoint_type': 'surface_restoration', 'removed_h_atom_id': None, 'removed_h_origin': None,
           'classification': state.get('classification', 'unevaluated'),
           'outcome': 'surface_restoration_endpoint' if usable else 'unconverged_or_invalid',
           'converged': state.get('converged', False), 'geometry_valid': state.get('geometry_valid', False),
           'kinetics_evaluated': False, 'actual_CO2_release_verified': False,
           'released_co2_atom_ids': endpoint.metadata['released_co2_atom_ids'],
           'returned_h_atoms': endpoint.metadata['returned_h_atoms'],
           'max_framework_movement_vs_capture_A': state.get('max_framework_movement_vs_parent_A'),
           'surface_restoration_available': available,
           'surface_restoration_delta_E_eV': reaction.get('delta_E_proxy_eV') if available else None,
           'surface_restoration_delta_G_at_U_eV': reaction.get('delta_G_at_U_eV') if available else None,
           'surface_restoration_electron_pairs': reaction.get('electron_pairs_released')}
    if endpoint.metadata.get('reactive_single_water'):
        row.update(_reactive_water_summary(endpoint, state))
    # Keep the existing CSV shape usable for readers of H-removal fields, but
    # never present a different endpoint's energy as H removal or its inverse.
    for label in ('H_removal', 'parent_release', 'input_release'):
        row.update({label + '_available': False, label + '_delta_E_eV': None,
                    label + '_delta_G_at_U_eV': None, label + '_electron_pairs': None})
    for label in ('parent', 'input'):
        row['retention_minus_' + label + '_release_delta_E_eV'] = None
        row['retention_minus_' + label + '_release_delta_G_eV'] = None
        row[label + '_comparison_same_electron_balance'] = None
    return row


def _reactive_water_summary(endpoint, state):
    return {'reactive_water_count': endpoint.metadata['reactive_water_count'],
            'reactive_water_indices': endpoint.metadata['reactive_water_indices'],
            'reactive_water_retained': state.get('reactive_water_retained'),
            'reactive_water_reaction_observed': state.get('reactive_water_reaction_observed'),
            'reactive_water_environment_accepted': state.get('reactive_water_environment_accepted'),
            'reactive_water_review_reason': state.get('reactive_water_review_reason')}
