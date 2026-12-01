"""Capture follows the prepared-slab -> sites -> calculation -> results flow."""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import uuid
import zipfile
from dataclasses import asdict
from pathlib import Path

from ase.io import read
from ocp_app.core.capture_engine import FRAMEWORK_REVIEW_DISPLACEMENT_A, run_capture_screening
from ocp_app.core.capture_geometry import (capture_site_review, select_capture_sites, structure_fingerprint,
                                         generate_capture_candidates, capture_attachment_review)
from ocp_app.core.capture_registry import SCHEMA_VERSION, CaptureSettings, CAPTURE_BINDING_MODES
from ocp_app.core.uma_runtime import resolve_model_profile

REGENERATION_LABELS = {"oxidative_regeneration": "Oxidative regeneration balance", "reductive_regeneration": "Reductive regeneration balance",
                       "chemical_release": "Chemical regeneration balance"}
PARENT_LABELS = {"base": "Input surface", "protonated_surface": "Surface with added OH",
                 "water_ads": "Water-adsorbed surface", "water_dissociated": "Water-dissociated surface", "oh_ads": "Metal–OH surface", "surface_h": "Surface with one H", "interface_background": "Interfaces under different hydration/OH conditions"}
SPECIES_LABELS = {"surface_carbonate": "Carbonate", "surface_bicarbonate": "Bicarbonate",
                  "activated_CO2": "Activated CO₂", "molecular_CO2_adsorbed": "Molecular CO₂",
                  "CO2_desorbed": "CO₂ without confirmed surface binding", "dehydrogenated_capture": "H-removal endpoint",
                  "carbonic_acid_like": "Carbonic-acid-like state", "regenerated_surface": "Surface-restoration endpoint"}


def verification_structure_archive(directory, result, candidate_id):
    """Export ML-selected structures and their matched states for later DFT."""
    directory = Path(directory).resolve()
    if result["status"] != "energy_evaluated":
        raise ValueError("Complete the ML calculation before exporting validation structures.")
    summary = {row["candidate_id"]: row for row in result["capture_summary"]}
    if candidate_id not in summary or not summary[candidate_id]["rankable"]:
        raise ValueError("Select a comparable capture candidate.")
    plan = json.loads((directory / "capture_plan.json").read_text(encoding="utf-8"))
    lookup = {row["candidate_id"]: row for row in plan["candidates"]}
    reactions = [row for row in result["reactions"] if row["candidate_id"] == candidate_id and row["available"]]
    states = {candidate_id}
    for reaction in reactions:
        states.update(name for name in reaction["stoichiometry"] if name in lookup)
    pending = list(states)
    while pending:
        parent = lookup[pending.pop()]["parent_id"]
        if parent and parent not in states:
            states.add(parent)
            pending.append(parent)
    files = []
    for state in sorted(states):
        for extension in ("cif", "extxyz"):
            path = (directory / "structures" / f"{state}_relaxed.{extension}").resolve()
            if not path.is_relative_to(directory) or not path.is_file():
                raise ValueError(f"A relaxed structure required for validation is missing: {state}")
            files.append(path)
    for species in ("CO2", "H2O", "H2"):
        path = directory / "reservoir_references" / f"{species}.extxyz"
        if not path.is_file():
            raise ValueError(f"The ML reference molecular structure is missing: {species}")
        files.append(path)
    manifest = {"selected_candidate": candidate_id, "ML_identity": result["calculation_identity"],
                "plan_signature": plan["plan_signature"], "DFT_calculation_performed": False,
                "states": {name: {key: lookup[name][key] for key in
                                   ("kind", "parent_id", "symbols", "atom_ids", "cell_A", "pbc", "metadata")}
                           for name in sorted(states)},
                "reactions": [{key: row[key] for key in ("reaction_id", "role", "stoichiometry")} for row in reactions],
                "instructions": "ML-selected starting structures only. Reoptimize the selected state, matched parent, input surface, competitors and gas references consistently with your chosen DFT method. Preserve atom identity and matched cell/constraints. Do not combine ML energies with DFT energies. No DFT input, redox potential or activation barrier is supplied."}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(directory).as_posix())
        archive.writestr("verification_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return buffer.getvalue()


def competition_frame(result):
    """Retain valid molecular CO2 controls even when they are not storage species."""
    import pandas as pd
    states = {row["candidate_id"]: row for row in result["state_rows"]}
    summaries = {row["candidate_id"]: row for row in result["capture_summary"]}
    labels = {row["candidate_id"]: f"C{i:02d}" for i, row in enumerate(result.get("capture_representatives", []), 1)}
    controls = [row for row in result["capture_summary"] if row["candidate_id"] not in labels]
    labels.update({row["candidate_id"]: f"R{i:02d}" for i, row in enumerate(controls, 1)})
    energy_key = "delta_E_proxy_eV" if result["calculation_identity"]["energy_kind"] == "electronic" else "delta_G_at_U_eV"
    competitors = {"oh_ads": "Metal–OH", "water_ads": "Molecular water", "water_dissociated": "Dissociated water", "surface_h": "H adsorption"}
    rows = []
    for reaction in result["reactions"]:
        if reaction["role"] not in {"CO2_vs_water", "CO2_vs_OH", "CO2_vs_H"}:
            continue
        candidate = summaries[reaction["candidate_id"]]
        kinds = [states[name]["kind"] for name, n in reaction["stoichiometry"].items()
                 if n < 0 and name in states]
        competitor = next((competitors[kind] for kind in kinds if kind in competitors), "Water/OH")
        rows.append({"Candidate": labels[reaction["candidate_id"]],
                     "Reference surface": PARENT_LABELS.get(candidate["parent_kind"], candidate["parent_kind"]),
                     "Added OH (%)": 100 * candidate.get("actual_added_coverage", 0.0),
                     "CO₂ state": SPECIES_LABELS.get(candidate["classification"], candidate["classification"]),
                     "Competing state": competitor,
                     "Released H⁺/e⁻ pairs": reaction.get("electron_pairs_released", 0.0),
                     "Exchange energy (eV)": reaction.get(energy_key) if reaction["available"] else None,
                     "Available for assessment": reaction["available"]})
    return pd.DataFrame(rows).round(3)


def hydrogen_frame(result):
    import pandas as pd
    electronic = result["calculation_identity"]["energy_kind"] == "electronic"
    states = {r["candidate_id"]: r for r in result.get("state_rows", [])}
    labels = {"surface_H_on_O": "O–H", "surface_H_on_metal": "Metal–H",
              "H2_formed": "H₂ formed", "hydrogen_detached": "H detached"}
    return pd.DataFrame([{"Hydrogen state": f"H{i:02d}",
                          "Reference surface": PARENT_LABELS.get(states.get(r["parent_id"], {}).get("kind"), "Not evaluated"),
                          "Background OH (%)": 100 * states.get(r["candidate_id"], {}).get("actual_added_coverage", 0),
                          "Initial site": r["seed"],
                          "Site index": r.get("anchor_index"),
                          "After relaxation": labels.get(r["classification"], r["classification"]),
                          "Adsorption ΔE_H (eV)" if electronic else "Adsorption ΔG_H(U) (eV)": r.get("delta_E_H_eV" if electronic else "delta_G_H_at_U_eV"),
                          "Site migration": r.get("hydrogen_site_changed"), "Available for assessment": r["available"]}
                         for i, r in enumerate(result.get("hydrogen_summary", []), 1)]).round(3)


def coupled_capture_frame(result):
    import pandas as pd
    electronic = result["calculation_identity"]["energy_kind"] == "electronic"
    reactions = {r["candidate_id"]: r for r in result["reactions"] if r["role"] == "hydrogen_coupled_capture"}
    rows = []
    for i, c in enumerate(result["capture_representatives"], 1):
        r = reactions.get(c["candidate_id"])
        if not r:
            continue
        rows.append({"Candidate": f"C{i:02d}", "Captured species": SPECIES_LABELS.get(c["classification"], c["classification"]),
                     "Net consumed H⁺/e⁻ pairs": -r["electron_pairs_released"],
                     "Overall capture ΔE (eV)" if electronic else "Overall capture ΔG(U) (eV)": r.get("delta_E_proxy_eV" if electronic else "delta_G_at_U_eV") if r["available"] else None})
    return pd.DataFrame(rows).round(3)


def _archive(directory):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(Path(directory).rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory).as_posix())
    return buffer.getvalue()


def capture_relaxation_steps(relax_mode):
    """Match the existing SAGE sidebar relaxation presets."""
    return {"Fast": 300, "Normal": 600, "Tight": 900}[relax_mode]


def comparison_frame(rows, energy_kind):
    """Pair uptake with both release routes, without mixing E and G."""
    import pandas as pd
    electronic = energy_kind == "electronic"
    capture = "capture_delta_E_eV" if electronic else "capture_delta_G_U0_eV"
    parent = "parent_release_delta_E_eV" if electronic else "parent_release_delta_G_at_U_eV"
    original = "regeneration_delta_E_eV" if electronic else "regeneration_delta_G_at_U_eV"
    symbol = "ΔE" if electronic else "ΔG"
    return pd.DataFrame([{
        "Candidate": f"C{i:02d}", "Reference surface": PARENT_LABELS.get(r["parent_kind"], r["parent_kind"]),
        "Added OH (%)": 100 * r["actual_added_coverage"], "Captured species": SPECIES_LABELS.get(r["classification"], r["classification"]),
        f"Capture {symbol} (eV)": r.get(capture),
        f"Reverse reaction ① same surface {symbol} (eV)": r.get(parent) if r.get("parent_release_available") else None,
        f"Overall regeneration ② input surface {symbol} (eV)": r.get(original) if r.get("regeneration_available") else None,
        "Input surface regeneration": REGENERATION_LABELS.get(r.get("regeneration_role"), "Not evaluated"),
        "Maximum surface displacement (Å)": r.get("max_framework_movement_vs_parent_A"),
        "Structural review": "Large displacement" if r.get("surface_review_required") else "—" if r.get("surface_review_required") is False else "Not evaluated",
    } for i, r in enumerate(rows, 1)]).round(3)


def capture_decision_frame(result):
    import pandas as pd
    electronic = result["calculation_identity"]["energy_kind"] == "electronic"
    rows = []
    for i, row in enumerate(result["capture_representatives"], 1):
        rows.append({"Candidate": f"C{i:02d}", "Reference surface": PARENT_LABELS.get(row["parent_kind"], row["parent_kind"]),
                     "Captured species": SPECIES_LABELS.get(row["classification"], row["classification"]),
                     "Initial binding mode": row.get("initial_binding_mode"),
                     "Final binding mode": row.get("final_binding_mode"),
                     "Carbonate species coordination": {'monodentate':'Monodentate', 'bidentate':'Bidentate', 'bridging':'Bridging',
                         'multidentate':'Multidentate', 'unbound':'Metal contact unconfirmed'}.get(
                             row.get('carbonate_binding_mode'), row.get('carbonate_binding_mode')),
                     "Contact retained": row.get("adsorption_contact_retained"),
                     "Requested OH (%)": 100 * row["requested_coverage"], "Actual OH (%)": 100 * row["actual_added_coverage"],
                     "Reference surface formation ΔE (eV)": row.get("parent_formation_delta_E_eV") if electronic else None,
                     "CO₂ addition ΔE (eV)" if electronic else "CO₂ addition ΔG (eV)": row.get("capture_delta_E_eV" if electronic else "capture_delta_G_U0_eV"),
                     "Structural review": "Large displacement" if row.get("surface_review_required") else "—"})
    if not electronic:
        for row in rows:
            row.pop("Reference surface formation ΔE (eV)")
    return pd.DataFrame(rows).round(3)


def regeneration_frame(result):
    import pandas as pd
    labels = {r["candidate_id"]: f"C{i:02d}" for i, r in enumerate(result["capture_representatives"], 1)}
    electronic = result["calculation_identity"]["energy_kind"] == "electronic"
    suffix = "delta_E_eV" if electronic else "delta_G_at_U_eV"
    outcomes = {"carbonate_retained": "Captured CO₂ species retained", "bicarbonate_retained": "Bicarbonate species retained",
                "molecular_CO2_endpoint": "Molecular CO₂ state · Release unconfirmed",
                "surface_restoration_endpoint": "Surface-restoration endpoint after CO₂ removal · Release pathway unconfirmed",
                "unconverged_or_invalid": "Not converged / invalid structure", "other_carbon_state": "Other carbon state"}
    return pd.DataFrame([{"Candidate": labels.get(r["candidate_id"], r["candidate_id"]),
                          "Endpoint type": "Surface restoration" if r.get('endpoint_type') == 'surface_restoration' else "H removal",
                          "Endpoint classification": outcomes.get(r["outcome"], r["outcome"]),
                          "Endpoint state": ("Surface after CO₂ removal" if r.get('endpoint_type') == 'surface_restoration' else
                              SPECIES_LABELS.get(r.get("classification"), r.get("classification"))),
                          "H-removal ΔE (eV)" if electronic else "H-removal ΔG(U) (eV)": r.get("H_removal_" + suffix),
                          "Surface restoration + CO₂ ΔE (eV)" if electronic else "Surface restoration + CO₂ ΔG(U) (eV)":
                              r.get('surface_restoration_' + suffix),
                          "Retained − released, same interface ΔE (eV)" if electronic else "Retained − released, same interface ΔG(U) (eV)":
                              r.get("retention_minus_parent_release_delta_E_eV" if electronic else "retention_minus_parent_release_delta_G_eV"),
                          "Retained − released, input surface ΔE (eV)" if electronic else "Retained − released, input surface ΔG(U) (eV)":
                              r.get("retention_minus_input_release_delta_E_eV" if electronic else "retention_minus_input_release_delta_G_eV"),
                          "Additional H⁺/e⁻ pairs, same interface": r.get("parent_release_electron_pairs"),
                          "Additional H⁺/e⁻ pairs, input surface": r.get("input_release_electron_pairs")}
                         for r in result.get("regeneration_summary", [])]).round(3)


def interface_comparison_frame(result):
    import pandas as pd
    rows = result.get('interface_comparison', [])
    return pd.DataFrame([{
        'Structure': r['candidate_id'], 'Interface': r['environment_type'],
        'Water molecule count': r['water_count'] + r.get('reactive_water_count', 0), 'Water configuration': r['water_variant'],
        'Added metal–OH coverage': r['actual_surface_oh_coverage'],
        'Added lattice O–H coverage': r['lattice_oh_coverage'],
        'Carbon binding state': SPECIES_LABELS.get(r['classification'], r['classification']),
        'CO₂ addition ΔE (eV)': r['delta_E_eV'], 'CO₂ addition ΔG(U=0) (eV)': r['delta_G_U0_eV'],
        'Comparable': r['available'],
    } for r in rows])


def capture_result_frame(result):
    """Show a representative of each verified environment and carbon state."""
    import pandas as pd
    electronic = result["calculation_identity"]["energy_kind"] == "electronic"
    energy = "delta_E_eV" if electronic else "delta_G_U0_eV"
    chosen = {}
    for row in result.get("interface_comparison", []):
        if not row.get("available") or row.get(energy) is None:
            continue
        key = (row["environment_id"], row["classification"])
        if key not in chosen or row[energy] < chosen[key][energy]:
            chosen[key] = row
    if chosen:
        return pd.DataFrame([{
            "Interface": ("Reactive-water surface" if row.get('reactive_water_count') else
                       "Hydrated surface" if row["water_count"] else "Dry surface"),
            "Water molecule count": row["water_count"] + row.get('reactive_water_count', 0), "Water configuration": row["water_variant"],
            "Added OH (%)": 100 * (row.get("actual_surface_oh_coverage", 0.)
                                      + row.get("lattice_oh_coverage", 0.)),
            "CO₂ state": SPECIES_LABELS.get(row["classification"], row["classification"]),
            "CO₂ addition ΔE (eV)" if electronic else "CO₂ addition ΔG(U=0) (eV)": row[energy],
        } for row in chosen.values()]).round(3)
    frame = capture_decision_frame(result)
    return frame.drop(columns=["Requested OH (%)", "Reference surface formation ΔE (eV)"], errors="ignore")


def _capture_preview_anchor(candidate):
    if candidate.metadata.get("preview_support_anchor_index") is not None:
        return int(candidate.metadata["preview_support_anchor_index"])
    if candidate.anchor_index is not None:
        return int(candidate.anchor_index)
    for key in ('protonated_o_indices', 'metal_oh_anchor_indices', 'surface_oh_indices'):
        if candidate.metadata.get(key):
            return int(candidate.metadata[key][0])
    waters = candidate.metadata.get('water_molecule_indices', [])
    if waters:
        return int(waters[0][0])
    return None


def _capture_pose_label(candidate):
    metadata = candidate.metadata
    parts = []
    if 'co2_angle_deg' in metadata:
        parts.append(f"O–C–O {metadata['co2_angle_deg']:g}°")
    water = metadata.get('water_indices')
    if water and len(water) == 3:
        internal_angle = candidate.atoms.get_angle(water[1], water[0], water[2], mic=True)
        parts.append(f'H–O–H {internal_angle:g}°')
    if 'water_plane_tilt_deg' in metadata:
        parts.append(f"Water plane tilt {metadata['water_plane_tilt_deg']:g}°")
    if 'co2_o_approach_tilt_deg' in metadata:
        parts.append(f"O-approach tilt {metadata['co2_o_approach_tilt_deg']:g}°")
    return ' · '.join(parts) or metadata.get('pose_id', 'Initial pose')


def capture_preview_archive(candidates, adsorbate):
    """Write the actual sampled coordinates, one uniquely named CIF per pose."""
    from ocp_app.core.structure_ops import atoms_to_cif_bytes
    buffer = io.BytesIO()
    records = []
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for candidate in candidates:
            name = (f"site_{_capture_preview_anchor(candidate)}_{adsorbate.replace('*', '')}_"
                    f"{candidate.metadata.get('binding_mode', 'seed')}_"
                    f"{candidate.metadata.get('pose_id', candidate.candidate_id)}.cif")
            archive.writestr(name, atoms_to_cif_bytes(candidate.atoms, symprec=None))
            records.append({'file': name, **candidate.as_dict()})
        archive.writestr('preview_manifest.json', json.dumps({
            'schema': 1, 'geometry_status': 'unrelaxed_initial_candidates',
            'atom_index_reference': 'Original ASE order; CIF order may differ. Match symbols and coordinates with periodic images.',
            'structures': records}, ensure_ascii=False, indent=2,
            default=lambda value: value.tolist() if hasattr(value, 'tolist') else str(value)))
    return buffer.getvalue()


def _surface_result_contacts(geometry, record, candidate):
    """Describe observed endpoint contacts using complete saved guest fragments."""
    from ase.geometry import find_mic
    from ocp_app.core.capture_geometry import NONMETALS
    mode = record.get('final_binding_mode')
    co2 = list(candidate.get('co2_indices', []))
    metadata = candidate.get('metadata', {})
    waters = list(metadata.get('water_molecule_indices', []))
    if metadata.get('water_indices'):
        waters.append(metadata['water_indices'])
    pbc = [bool(geometry.pbc[0]), bool(geometry.pbc[1]), False]
    contacts = []
    for guest, host in record.get('observed_contact_pairs', []):
        if not (0 <= guest < len(geometry) and 0 <= host < len(geometry)) or guest == host:
            continue
        water = next((list(group) for group in waters if guest in group), None)
        fragment = co2 if guest in co2 else water or [guest]
        host_element, guest_element = geometry[host].symbol, geometry[guest].symbol
        if water and {host_element, guest_element} == {'O', 'H'}:
            interaction = 'hydrogen_bond'
        elif (mode in {'C_bound', 'O_bound', 'side_on_CO', 'water_O_bound'}
              and host_element not in NONMETALS and guest_element in {'C', 'O'}):
            interaction = 'coordination'
        else:
            interaction = 'proximity_control'
        _, distance = find_mic(geometry.positions[guest] - geometry.positions[host], geometry.cell, pbc=pbc)
        contact = {'guest_atom': guest, 'host_atom': host, 'guest_indices': fragment,
            'label': 'CO₂' if guest in co2 else 'H₂O' if water else 'H₂O/OH',
            'interaction_type': interaction, 'contact_valid': True, 'pbc': pbc,
            'distance_A': float(distance), 'host_element': host_element,
            'guest_element': guest_element}
        if interaction == 'hydrogen_bond':
            contact['contact_limit_A'] = 2.5
        contacts.append(contact)
    return contacts


def capture_site_preview_candidates(slab, max_sites, *, environment_regime=None, include_extended_intermediates=False):
    """Single-site initial probes; coverage backgrounds belong to calculation."""
    if environment_regime not in (None, "acid", "neutral", "basic"):
        raise ValueError("Choose acid, neutral or basic.")
    # Reuse the original per-anchor seeds. A representative-site limit is not
    # a background coverage, and viewing one site must not add OH across a slab.
    settings = CaptureSettings(
        coverages=(0.0,), max_sites=int(max_sites), azimuths=(0.0,),
        include_hydrogen=environment_regime in (None, "acid"),
        include_water=True,
        include_adsorbed_oh=environment_regime in (None, "basic"),
        include_proton_transfer=environment_regime != "neutral",
        interface_comparison=False, environment_regime=environment_regime,
        include_extended_intermediates=include_extended_intermediates,
    )
    candidates = generate_capture_candidates(slab, settings)
    lookup = {candidate.candidate_id: candidate for candidate in candidates}
    for candidate in candidates:
        if candidate.kind == 'carbonic_acid_seed':
            candidate.metadata['preview_support_anchor_index'] = lookup[candidate.parent_id].anchor_index
    base = next(candidate.candidate_id for candidate in candidates if candidate.kind == "base")
    oh_parents = {c.candidate_id: c for c in candidates if c.kind == "oh_ads" and c.parent_id == base}
    for parent in oh_parents.values():
        parent.metadata["surface_oh_indices"] = [parent.metadata["oh_o_index"]]
        parent.metadata["preview_added_OH_count"] = 1
    co2_oh = []
    for candidate in candidates:
        if (candidate.co2_indices and candidate.parent_id in oh_parents
                and candidate.metadata.get("binding_seed") == "molecular_neighboring_OH"):
            parent = oh_parents[candidate.parent_id]
            candidate.metadata["preview_support_anchor_index"] = parent.anchor_index
            candidate.metadata["preview_added_OH_count"] = 1
            co2_oh.append(candidate)
    water_probes = [c for c in candidates if c.kind == "water_ads" and c.parent_id == base]
    for candidate in candidates:
        if (candidate.kind == "water_ads" and candidate.parent_id in oh_parents
                and candidate.metadata.get("binding_mode") == "water_H_acceptor"):
            candidate.metadata["preview_support_anchor_index"] = oh_parents[candidate.parent_id].anchor_index
            candidate.metadata["preview_added_OH_count"] = 1
            water_probes.append(candidate)
    groups = {
        "CO₂": [c for c in candidates if c.kind == "co2_ads" and c.parent_id == base],
        "OH*": list(oh_parents.values()),
        "CO₂ + OH": co2_oh,
        "H₂O": water_probes,
        "H*": [c for c in candidates if c.kind == "surface_h" and c.parent_id == base],
        "Carbonate (CO₃*)": [c for c in candidates if c.kind == 'carbonate_seed'],
        "Bicarbonate (HCO₃*)": [c for c in candidates if c.kind == 'bicarbonate_seed'],
        "H₂CO₃ candidates": [c for c in candidates if c.kind == 'carbonic_acid_seed'],
    }
    order = {
        None: ["CO₂", "OH*", "H₂O", "H*"],
        "acid": ["H*", "CO₂", "H₂O"],
        "neutral": ["CO₂", "H₂O"],
        "basic": ["OH*", "CO₂ + OH", "CO₂", "H₂O"],
    }[environment_regime]
    order += ['Carbonate (CO₃*)', 'Bicarbonate (HCO₃*)', 'H₂CO₃ candidates']
    previews = {}
    for label in order:
        anchors = {}
        for candidate in groups[label]:
            anchor = _capture_preview_anchor(candidate)
            if anchor is not None:
                anchors.setdefault((anchor, candidate.metadata.get("binding_mode", "default"),
                                    candidate.metadata.get('pose_id', candidate.candidate_id)), candidate)
        if anchors:
            previews[label] = list(anchors.values())
    return previews


def _render_capture_site_preview(slab, sites, *, environment_regime=None):
    import streamlit as st
    from .viewers import show_atoms_3d, adsorption_contact_caption, CONTACT_DISPLAY_LEGEND
    extended = bool(st.session_state.get('capture_extended_intermediates', False))
    cache_key = (7, structure_fingerprint(slab), int(sites), environment_regime, extended, "en")
    cached = st.session_state.get("capture_site_preview_bundle")
    if not cached or cached["key"] != cache_key:
        try:
            cached = {"key": cache_key, "previews": capture_site_preview_candidates(
                slab, sites, environment_regime=environment_regime, include_extended_intermediates=extended)}
        except ValueError as error:
            st.warning(f"Geometry preview unavailable: {error}")
            return
        st.session_state["capture_site_preview_bundle"] = cached
    previews = cached["previews"]
    if not previews:
        st.info("No valid geometry seed is available for this prepared structure.")
        return
    if st.session_state.get('capture_preview_pose_recipe') != cache_key[0]:
        st.session_state['capture_preview_pose_recipe'] = cache_key[0]
        for key in ('capture_preview_binding_mode', 'capture_preview_pose'):
            st.session_state.pop(key, None)
    st.markdown("#### 3D Preview (Geometry seeds)")
    if (st.session_state.get('capture_preview_environment') != environment_regime
            or st.session_state.get("capture_preview_adsorbate") not in previews):
        st.session_state['capture_preview_environment'] = environment_regime
        st.session_state["capture_preview_adsorbate"] = next(iter(previews))
    adsorbate = st.selectbox("Preview adsorbate", list(previews), key="capture_preview_adsorbate")
    candidates = previews[adsorbate]
    modes = list(dict.fromkeys(candidate.metadata.get("binding_mode", "default") for candidate in candidates))
    if len(modes) > 1:
        if st.session_state.get("capture_preview_binding_mode") not in modes:
            st.session_state["capture_preview_binding_mode"] = modes[0]
        mode = st.selectbox("Binding mode", modes,
            format_func=lambda key: CAPTURE_BINDING_MODES.get(key, {}).get("label", key),
            key="capture_preview_binding_mode")
        candidates = [candidate for candidate in candidates if candidate.metadata.get("binding_mode", "default") == mode]
    elif modes:
        st.caption(CAPTURE_BINDING_MODES.get(modes[0], {}).get("label", modes[0]) if modes[0] != "default" else "")
    site_candidates = dict()
    for candidate in candidates:
        anchor = _capture_preview_anchor(candidate)
        label = f"{'O' if candidate.atoms[anchor].symbol == 'O' else 'metal'}_{anchor}"
        site_candidates.setdefault(label, anchor)
    labels = list(site_candidates)
    if st.session_state.get("capture_preview_site") not in labels:
        st.session_state["capture_preview_site"] = labels[0]
    selected = st.selectbox("Select site to view", labels, key="capture_preview_site")
    site_poses = [candidate for candidate in candidates if _capture_preview_anchor(candidate) == site_candidates[selected]]
    if len(site_poses) > 1:
        poses = {candidate.candidate_id: candidate for candidate in site_poses}
        if st.session_state.get('capture_preview_pose') not in poses:
            st.session_state['capture_preview_pose'] = next(iter(poses))
        chosen_id = st.selectbox('Pose / orientation', list(poses),
            format_func=lambda key: _capture_pose_label(poses[key]), key='capture_preview_pose')
        chosen = poses[chosen_id]
    else:
        chosen = site_poses[0]
    attachment = capture_attachment_review(chosen)
    contacts = attachment["contacts"]
    show_atoms_3d(chosen.atoms, height=420, width=900, tag="capture_geometry_seed", wrap=False,
                  contacts=contacts)
    if contacts:
        st.caption(adsorption_contact_caption(contacts) + ' · ' + CONTACT_DISPLAY_LEGEND
                   + ' · Initial pose before relaxation.')
    if chosen.metadata.get('co2_angle_deg') is not None or chosen.metadata.get('water_indices'):
        st.caption(_capture_pose_label(chosen) + ' · Initial candidate sampling internal angles and approach directions.')
    if attachment["all_selected_contacts_near"] is False:
        st.warning("Some adsorbates in the selected initial pose have no close surface contact.")
    counts = {"CO₂ + OH": "One added CO₂ and one added OH", "OH*": "One added OH",
              "H*": "One added H", "CO₂": "One added CO₂", "H₂O": "One added H₂O",
              "Carbonate (CO₃*)": "Existing surface O and one added CO₂",
              "Bicarbonate (HCO₃*)": "Existing surface O/H and one added CO₂",
              "H₂CO₃ candidates": "One added H₂O and one CO₂ · H transfer within the same water molecule"}
    if adsorbate == "H₂O" and chosen.metadata.get("preview_added_OH_count"):
        counts["H₂O"] = "One added OH and one added H₂O"
    st.caption(counts[adsorbate] + " · Single-site preview. Existing input atoms are preserved; calculation coverages are configured separately.")
    if chosen.kind in {'carbonate_seed', 'bicarbonate_seed', 'carbonic_acid_seed'}:
        st.caption('Reactive initial candidate. The actual bound species is classified after relaxation; this pose alone does not establish a formation pathway or barrier.')
    if st.button("Export preview CIFs (zip)", key="capture_export_previews"):
        st.download_button("Download preview_sites.zip", capture_preview_archive(candidates, adsorbate),
            file_name="preview_sites.zip", mime="application/zip", key="capture_preview_download")


def _render_capture_pending_preview(message):
    import streamlit as st
    st.info(message)


def _render_capture_pending_run(message="Complete Site selection (Step 3).", *, embedded=False):
    import streamlit as st
    if not embedded:
        st.markdown("## 4) Run calculation")
    st.info(message)


def _render_capture_pending_sections(message, *, embedded=False):
    import streamlit as st
    st.info(message)
    _render_capture_pending_run(message, embedded=embedded)


def render_capture_workflow(slab, *, material_type="oxide", stage_ready=True,
                            model_profile="auto", relax_mode="Normal", evaluation_context=None, selected_species=None, embedded=False):
    import numpy as np
    import pandas as pd
    import streamlit as st

    if not embedded:
        st.markdown("## 3) Site selection")
    if slab is None or not stage_ready:
        message = ("Load a structure first."
                   if slab is None else "Complete Surface setup (Step 2).")
        _render_capture_pending_sections(message, embedded=embedded)
        return
    regimes = ['Acid', 'Neutral', 'Basic']
    requested_regime = (evaluation_context or {}).get('environment_regime')
    initial_regime = requested_regime.capitalize() if requested_regime in ('acid', 'neutral', 'basic') else 'Basic'
    environment_regime = st.selectbox('Environment', regimes,
        index=regimes.index(initial_regime), key='capture_environment_regime').lower()
    descriptions = {'acid': 'Initial H* and protonated surface O configurations',
                    'neutral': 'Initial CO₂/H₂O configurations',
                    'basic': 'Initial OH-covered and carbonate species configurations'}
    st.caption(descriptions[environment_regime] + ' · Initial-configuration presets, not quantitative pH, concentration, or equilibrium calculations.')
    st.markdown("### A. Site generation mode")
    st.radio(
        "Choose how Step 3 should generate candidate sites",
        ["Geometry auto-detection"], horizontal=True, key="capture_site_generation_mode",
    )
    st.markdown("### B. Site selection details")
    st.caption("Representative geometry-based sites are generated from the prepared slab below.")
    st.markdown("### Geometry representative sites")
    sites = st.slider("Max representative sites per kind", 1, 8, 2, key="capture_sites")
    try:
        oxygen_all, oxygens, metals = select_capture_sites(slab, CaptureSettings(max_sites=int(sites)))
        review = capture_site_review(slab, CaptureSettings(max_sites=int(sites)))
    except ValueError as error:
        st.error(f"Could not prepare capture sites: {error}")
        _render_capture_pending_preview("Site previews will appear after the structure is checked in Step 2.")
        _render_capture_pending_run(embedded=embedded)
        return
    if not oxygens and not metals:
        st.warning("No exposed O or metal sites were found. Check the surface in Step 2.")
        _render_capture_pending_preview("No selectable sites are available yet.")
        _render_capture_pending_run(embedded=embedded)
        return
    st.dataframe(pd.DataFrame([
        {"label": f"{'O' if index in oxygens else 'metal'}_{index}",
         "kind": "O" if index in oxygens else "metal",
         "x": float(slab.positions[index, 0]), "y": float(slab.positions[index, 1])}
        for index in oxygens + metals]), hide_index=True, use_container_width=True)
    preset_identity = (environment_regime, bool(oxygen_all))
    if st.session_state.get('capture_applied_environment_preset') != preset_identity:
        # Environment changes replace only the H/OH initial-placement defaults.
        # The independent water choice and numerical search controls are kept.
        st.session_state['capture_compare_oh'] = environment_regime == 'basic'
        st.session_state['capture_include_hydrogen'] = environment_regime == 'acid'
        st.session_state['capture_coverage'] = [0.0, 0.25] if oxygen_all else [0.0]
        st.session_state['capture_surface_oh_coverages'] = [0.0, 0.25]
        st.session_state['capture_applied_environment_preset'] = preset_identity
        st.session_state.pop('capture_verification_archive', None)
    _render_capture_site_preview(slab, sites, environment_regime=environment_regime)
    with st.expander("Site details", expanded=False):
        st.dataframe(pd.DataFrame([
            {"Atom index": r["atom_index"], "Element": r["element"], "Estimated coordination number": r["coordination"],
             "Neighboring elements": str(r["neighbor_elements"]), "Selected": r["selected"], "z (Å)": r["z_A"]}
            for r in review["sites"]]), hide_index=True, use_container_width=True)
        if review["omitted_environment_count"]:
            st.caption(f"The representative-site limit omitted {review['omitted_environment_count']} coordination environments. Increase the site count if needed.")
        st.caption("Coordination numbers are estimated from nearest neighbors. Sites with added OH are also prioritized under OH-containing conditions.")
    if not embedded:
        st.markdown("## 4) Run calculation")
    water_selected = selected_species is None or 'H2O' in selected_species
    oh_selected = selected_species is None or 'OH_bound' in selected_species
    compare_wet = bool(st.checkbox('Compare dry and hydrated surfaces', value=True,
        disabled=not water_selected, key='capture_interface_comparison')) and water_selected
    compare_oh = bool(st.checkbox('Compare O and OH conditions',
        disabled=not oh_selected, key='capture_compare_oh')) and oh_selected
    include_hydrogen = st.checkbox('Include H* competition', key='capture_include_hydrogen')
    include_surface_protonation = environment_regime == 'acid' or compare_oh
    st.caption('Changing the environment updates the default H/OH configurations. Comparison options can be adjusted manually for diagnostic purposes.')
    profile = resolve_model_profile('CAPTURE', material_type, model_profile,
        interface_condition='explicit_interface' if compare_wet else 'auto')
    matched_interfaces = profile.task == 'oc25'
    incompatible_interface_model = compare_wet and not matched_interfaces
    if incompatible_interface_model:
        st.warning('Select OC25 to compare hydrated surfaces.')
    area = float(np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))
    suggested = max(1, min(128, int(round(area * 3.0 * 0.03343))))
    water_count, water_variants, water_seed = suggested, 2, 0
    surface_oh_coverages = (0.0,)
    with st.expander('Advanced capture settings', expanded=False):
        extended_intermediates = st.checkbox('Include additional capture and regeneration intermediates', value=False,
            key='capture_extended_intermediates',
            help='Generate carbonic-acid-like initial candidates using the existing water placement and CO₂ insertion logic, then compare surface-restoration endpoints after removing CO₂ from captured species with the same engine.')
        coverages = st.multiselect("Surface O protonation coverage", [0.0, 0.25, 0.5, 1.0],
            disabled=not (include_surface_protonation and bool(oxygen_all)),
            format_func=lambda x: f"{100*x:g}%", key="capture_coverage")
        if not oxygen_all:
            st.caption('No lattice O is present, so O–H coverage does not apply. Metal–OH conditions are used.')
        if not oxygen_all and oh_selected and matched_interfaces:
            surface_oh_coverages = tuple(st.multiselect('OH coverage to add on metal sites', [0.0, 0.25, 0.5, 1.0],
                disabled=not compare_oh,
                format_func=lambda x: f'{100*x:g}%', key='capture_surface_oh_coverages'))
        elif not oxygen_all and compare_oh:
            st.caption('The selected legacy model calculates a single competing OH state rather than coverage-dependent states.')
        azimuths = st.multiselect("CO₂ azimuthal orientations (°)", [0.0, 120.0, 240.0],
            default=[0.0, 120.0, 240.0], key="capture_azimuths")
        co2_binding_modes = st.multiselect('CO₂ binding modes to calculate',
            ['C_bound', 'O_bound', 'side_on_CO', 'flat_control'],
            default=['C_bound', 'O_bound', 'side_on_CO', 'flat_control'],
            format_func=lambda mode: CAPTURE_BINDING_MODES[mode]['label'],
            key='capture_calculation_binding_modes')
        regeneration_limit = st.number_input("Maximum regeneration endpoints per pathway" if extended_intermediates else "Maximum H-removal endpoints", 1, 16, 16,
            key="capture_regeneration_limit")
        if compare_wet:
            water_count = int(st.number_input('Water molecules in the hydration background', 1, 128, suggested,
                key='capture_water_count'))
            water_variants = int(st.number_input('Independent water configurations', 1, 8, 2, key='capture_water_variants'))
            water_seed = int(st.number_input('Water placement random seed', 0, 2147483647, 0, key='capture_water_seed'))
        st.caption('Water forms an initially planar hydration background with a thickness of 3 Å. Water count and OH coverage are structural conditions, not KOH concentrations or equilibrium coverages.')
    if not include_surface_protonation or not oxygen_all:
        coverages = (0.0,)
    if not compare_oh:
        surface_oh_coverages = (0.0,)
    steps = capture_relaxation_steps(relax_mode)
    settings = CaptureSettings(
        coverages=tuple(float(x) for x in coverages), max_sites=int(sites), steps=steps,
        azimuths=tuple(float(x) for x in azimuths), max_regeneration_candidates=int(regeneration_limit),
        model_name=profile.model, task=profile.task,
        include_hydrogen=include_hydrogen, include_water=water_selected and compare_wet,
        include_adsorbed_oh=compare_oh, interface_comparison=matched_interfaces,
        include_adsorbed_oxygen=bool(compare_oh and material_type == 'metal' and matched_interfaces),
        co2_binding_modes=tuple(co2_binding_modes),
        water_counts=(water_count,), water_variants=water_variants, water_seed=water_seed,
        surface_oh_coverages=surface_oh_coverages,
        include_proton_transfer=environment_regime != 'neutral',
        environment_regime=environment_regime,
        include_extended_intermediates=extended_intermediates,
    )
    evaluation_context = {**(evaluation_context or {}),
        'environment_regime': environment_regime, 'include_her': bool(include_hydrogen)}
    invalid_settings = None
    try:
        settings.validate()
    except ValueError as error:
        invalid_settings = str(error)
        st.error('Check the calculation settings: ' + invalid_settings)
    signature = hashlib.sha256(json.dumps({
        "surface": structure_fingerprint(slab), "settings": asdict(settings),
        "capture_schema": SCHEMA_VERSION,
        "constraints": [c.todict() for c in slab.constraints],
        "evaluation_context": evaluation_context, "selected_species": selected_species,
    }, sort_keys=True, default=str).encode()).hexdigest()
    if st.button("Run CO₂ capture calculation", type="primary", key="capture_run",
                 disabled=incompatible_interface_model or invalid_settings is not None):
        st.session_state.pop("capture_last_run", None)
        st.session_state.pop("capture_verification_archive", None)
        bar = None
        try:
            run_dir = Path(tempfile.gettempdir()) / "sage_capture_runs" / uuid.uuid4().hex
            bar = st.progress(0.0, text="Automatically preparing surface and CO₂ candidates.")
            def progress(done, total, candidate_id):
                phase = ("Surface-restoration endpoint" if '.restore_surface' in candidate_id else
                         "H-removal/regeneration endpoints" if ".remove_H" in candidate_id else "Interface/CO₂")
                bar.progress(done / max(total, 1), text=f"{phase}: calculating structure {done}/{total}")
            with st.spinner("Calculating CO₂ binding under the selected conditions."):
                result = run_capture_screening(
                    slab, settings, output_dir=run_dir, material_label=slab.get_chemical_formula(), progress=progress,
                )
            st.session_state["capture_last_run"] = {
                "signature": signature, "directory": str(run_dir), "result": result,
                "evaluation_context": evaluation_context, "selected_species": selected_species}
            st.session_state.pop("capture_structure_id", None)
            st.session_state.pop("capture_structure_state", None)
        except Exception as error:
            if "exceed the budget" in str(error):
                st.error(f"The candidate count exceeds the internal limit of {settings.max_candidates}. Reduce the site count or coverages in the advanced settings.")
            else:
                st.error(f"Could not complete the capture calculation: {error}")
        finally:
            if bar is not None:
                bar.empty()
    last = st.session_state.get("capture_last_run")
    if not last:
        return
    if last["signature"] != signature:
        st.info("The surface or calculation conditions have changed. Run the new conditions to update the results.")
        return
    result, directory = last["result"], Path(last["directory"])
    if not directory.exists():
        st.info("The temporary results folder for this run is no longer available. Run the calculation again.")
        return

    st.markdown("## 5) Results" if not embedded else "### CO₂ capture results")
    if result["status"] == "structures_generated_only":
        st.info(f"Generated {result['candidate_count']} structural candidates. Energies were not calculated.")
    elif result["status"] == "calculation_failed":
        st.error("All energy calculations failed. Check the calculation log for the cause.")
    frame = capture_result_frame(result)
    if not frame.empty:
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.download_button('Capture results CSV', frame.to_csv(index=False).encode('utf-8-sig'),
            'SAGE_capture_summary.csv', mime='text/csv', key='capture_summary_download')
        st.caption('Representative results validated within the same interface and carbon-state grouping. Negative values indicate favorable CO₂ binding relative to the displayed reference.')
    elif result["status"] == "energy_evaluated":
        st.info('No comparable CO₂ binding results are available. Check convergence and interface retention in the detailed results.')
    failed = result["candidate_count"] - result["converged_state_count"]
    st.caption(f"Calculated structures: {result['candidate_count']} · Converged: {result['converged_state_count']} · Comparable capture candidates: {result['rankable_capture_count']}")
    if failed and result["status"] == "energy_evaluated":
        st.warning(f"Reactions depending on {failed} unevaluated or unconverged structures were excluded from comparison.")
    energy_kind = result["calculation_identity"]["energy_kind"]
    electronic = energy_kind == 'electronic'
    st.caption('ΔE compares electronic energies; it does not describe capture capacity, capture rate, or KOH stability.' if energy_kind == 'electronic'
               else 'The reference and potential conditions for the displayed ΔG are available in the calculation record.')

    with st.expander('All interface and capture candidates', expanded=False):
        if result.get('interface_comparison'):
            st.dataframe(interface_comparison_frame(result), hide_index=True, use_container_width=True)
            st.caption('Each candidate is compared with its parent interface containing the same water/OH inventory and the CO₂ reference. Energies are excluded if the parent interface or water inventory is not retained, or if relaxation does not converge.')
        st.dataframe(capture_decision_frame(result), hide_index=True, use_container_width=True)
        st.caption('Reference surface formation and CO₂ addition energies are reported separately. The number of orientation candidates is not a measure of capacity or independent sites.')
        review_count = sum(r.get("surface_review_required") is True for r in result["capture_representatives"])
        if review_count:
            st.warning(f"Displacements exceed {FRAMEWORK_REVIEW_DISPLACEMENT_A:g} Å relative to the corresponding surface in {review_count} representative candidates. Review the relaxed structures.")
    with st.expander('H competition, regeneration, water, and OH details', expanded=False):
        molecular_parts = [row for row in result.get('state_rows', [])
                           if row.get('CO2_frozen_interaction_delta_E_eV') is not None]
        if molecular_parts:
            st.markdown('**Molecular CO₂ interaction and background reorganization**')
            st.dataframe(pd.DataFrame([{
                'Candidate': f'M{i:02d}',
                'Interface': ('Reactive-water surface' if row.get('reactive_water_count') else
                    ('OH/water' if row.get('surface_oh_count') else 'Water') if row.get('water_count') else
                    ('OH' if row.get('surface_oh_count') else 'Dry')),
                'Final state': SPECIES_LABELS.get(row['classification'], row['classification']),
                'CO₂ addition to the same background ΔE (eV)': row['CO2_frozen_interaction_delta_E_eV'],
                'Background reorganization ΔE (eV)': row['background_reorganization_delta_E_eV'],
            } for i, row in enumerate(molecular_parts, 1)]), hide_index=True, use_container_width=True)
            st.caption('The background obtained by removing only CO₂ from the final structure is evaluated with the same model to split the total ΔE into two terms. The CO₂ addition term includes the molecular deformation cost relative to the gas phase.')
        if result.get('hydrogen_evaluation_required', bool(result.get('hydrogen_summary'))):
            st.markdown('**H* competition**')
            st.dataframe(hydrogen_frame(result), hide_index=True, use_container_width=True)
            st.caption('Referenced to the corresponding surface and ½H₂. Binding energies do not determine the HER rate.')
        intermediates = [row for row in result.get('capture_summary', [])
                         if row.get('seed_kind') == 'carbonic_acid_seed']
        if intermediates:
            st.markdown('**Water-derived carbonic-acid-like intermediates**')
            st.dataframe(pd.DataFrame([{
                'Structure': row['candidate_id'], 'Reference hydrated surface': row['parent_id'],
                'Final state': SPECIES_LABELS.get(row['classification'], row['classification']),
                'CO₂ addition ΔE (eV)' if electronic else 'CO₂ addition ΔG (eV)':
                    row.get('capture_delta_E_eV' if electronic else 'capture_delta_G_U0_eV'),
                'Converged': row['converged'], 'Valid geometry': row['geometry_valid'],
                'Classified as captured species': row['rankable'],
            } for row in intermediates]), hide_index=True, use_container_width=True)
            st.caption('Reactive candidates preserve the original O/H atoms of a single water molecule. The final bound species is classified separately; a carbonic-acid-like pose alone does not establish a stable capture species or a proton-transfer pathway.')
        if result.get('regeneration_summary'):
            st.markdown('**CO₂ capture and regeneration endpoint comparison**')
            st.dataframe(regeneration_frame(result), hide_index=True, use_container_width=True)
            st.caption('H removal and surface restoration after CO₂ removal are separate endpoint comparisons. A negative retained-minus-released value means the retained endpoint has lower energy relative to the specified reservoir. Endpoint energies do not establish an actual release pathway or rate.')
        st.dataframe(comparison_frame(result["capture_representatives"], energy_kind), hide_index=True, use_container_width=True)
        st.dataframe(coupled_capture_frame(result), hide_index=True, use_container_width=True)
        st.dataframe(competition_frame(result), hide_index=True, use_container_width=True)
        st.caption('The reverse capture reaction and input surface restoration are net reaction balances. Actual regeneration pathways, barriers, and potential dependence are not calculated automatically.')

    with st.expander("Structure review and follow-up validation", expanded=False):
        labels = {row["candidate_id"]: f"C{i:02d} · {PARENT_LABELS.get(row['parent_kind'], row['parent_kind'])} · {SPECIES_LABELS.get(row['classification'], row['classification'])} · OH {100*row['actual_added_coverage']:g}%"
                  for i, row in enumerate(result["capture_representatives"], 1)}
        ids = list(labels) + [row["candidate_id"] for row in result["state_rows"] if row["candidate_id"] not in labels]
        if ids:
            selected = st.selectbox("Structure to view", ids, key="capture_structure_id", format_func=lambda name: labels.get(name, name))
            view = st.radio("Structure state", ["relaxed", "initial"],
                index=1 if result["status"] == "structures_generated_only" else 0,
                horizontal=True, key="capture_structure_state")
            path = directory / "structures" / f"{selected}_{view}.cif"
            if path.is_file():
                try:
                    from ocp_app.ui.viewers import show_atoms_3d, CONTACT_DISPLAY_LEGEND
                    xyz_path = path.with_suffix(".extxyz")
                    geometry = read(xyz_path if xyz_path.is_file() else path)
                    record = result.get("states", {}).get(selected, {}) if view == "relaxed" else {}
                    candidate = next((row for row in
                        json.loads((directory / "capture_plan.json").read_text(encoding="utf-8"))["candidates"]
                        if row["candidate_id"] == selected), {})
                    contacts = _surface_result_contacts(geometry, record, candidate)
                    show_atoms_3d(geometry, tag="capture", wrap=False, contacts=contacts)
                    if contacts:
                        st.caption(CONTACT_DISPLAY_LEGEND)
                    if view == "relaxed":
                        state = next((row for row in result["state_rows"] if row["candidate_id"] == selected), {})
                        st.caption("Classification after relaxation: " + SPECIES_LABELS.get(state.get("classification"), str(state.get("classification", "Not evaluated")))
                                   + " · Binding mode: " + str(state.get("final_binding_mode") or "Reaction species / reference state")
                                   + " · " + ("Converged" if state.get("converged") else "Not converged / review required"))
                except ImportError:
                    st.caption("If the 3D viewer is unavailable, inspect the structure using the CIF file.")
                st.download_button("Selected structure CIF", path.read_bytes(), file_name=path.name, key="capture_cif_download")
            else:
                st.info("No relaxed result is available for this structure.")
            if selected in labels:
                st.caption("Bundle the selected candidate with its corresponding reference surface, required competing states, and gas references. For DFT validation, recalculate the energy of each state using the same method.")
                if st.button("Prepare validation structures for the selected candidate", key="capture_prepare_verification"):
                    try:
                        data = verification_structure_archive(directory, result, selected)
                        st.session_state["capture_verification_archive"] = {"candidate": selected, "data": data}
                    except ValueError as error:
                        st.error(str(error))
                bundle = st.session_state.get("capture_verification_archive")
                if bundle and bundle["candidate"] == selected:
                    st.download_button("Structures for follow-up DFT validation ZIP", bundle["data"],
                        file_name="SAGE_selected_verification_structures.zip", mime="application/zip", key="capture_verification_download")

    with st.expander("Calculation record and full results", expanded=False):
        st.json({"model": result["calculation_identity"], "settings": asdict(settings)})
        st.json({"H_removal_skipped": result.get("regeneration_skipped", [])})
        st.dataframe(pd.DataFrame(result["capture_summary"]), hide_index=True, use_container_width=True)
        st.dataframe(pd.DataFrame(result["state_rows"]), hide_index=True, use_container_width=True)
        st.dataframe(pd.DataFrame(result["reactions"]), hide_index=True, use_container_width=True)
        for filename, label in [('capture_interface_comparison.csv', 'All interface comparisons CSV'),
                                ('capture_reactions.csv', 'All reactions CSV')]:
            path = directory / filename
            if path.is_file():
                st.download_button(label, path.read_bytes(), file_name=filename, mime='text/csv', key='capture_download_'+filename)
        if st.button("Prepare full results bundle", key="capture_prepare_zip"):
            last["archive"] = _archive(directory)
        if last.get("archive") is not None:
            st.download_button("Structures, reactions, and results ZIP", last["archive"], file_name="SAGE_capture_results.zip", mime="application/zip", key="capture_zip_download")
    return result
