"""Compact capture workflows using the existing geometry and calculation engines."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json

import pandas as pd
import streamlit as st

from ocp_app.core.capture_evaluation import (
    EvaluationContext, build_evaluation_plan, generate_review_states, review_archive,
    run_mof_supported, unified_report, evaluation_csv,
    mof_review_signature, mof_execution_signature,
)
from ocp_app.core.mof_odac import MOFSettings, Paused, request_stop
from ocp_app.core.mof_hydration import configure_hydration

CACHED_CHECKPOINT = '/home/junhee/.cache/fairchem/models--facebook--UMA/snapshots/f611b917d9c68566bbbeccbb0aa0f7cad1696cb2/checkpoints/uma-s-1p2p1.pt'
OUTPUT_ROOT = str(Path.cwd() / 'runs_capture_evaluation')


def _clear_mof_execution_state():
    for key in ['unified_capture_report', 'unified_report_execution', 'unified_active_run',
                'unified_capture_resume_path', 'unified_current_execution']:
        st.session_state.pop(key, None)


def _clear_mof_preparation_results():
    _clear_mof_execution_state()
    for key in ['unified_capture_bundle', 'unified_mof_review_signature', 'unified_mof_generation_key']:
        st.session_state.pop(key, None)


def _apply_mof_preparation(atoms, **settings):
    from ocp_app.core.mof_preparation import prepare_mof_structure
    from ocp_app.core.state import _push_prepared_update
    prepared, record = prepare_mof_structure(atoms, **settings)
    _push_prepared_update(prepared, 'mof_structure_preparation', record)
    st.session_state['unified_mof_prepared_atoms'] = prepared
    st.session_state['unified_mof_preparation_record'] = record
    _clear_mof_preparation_results()
    return prepared


def mof_prepared_atoms(source):
    """Return only a preparation belonging to this exact uploaded structure."""
    if source is None:
        return None
    from ocp_app.core.mof_preparation import preparation_fingerprint
    prepared = st.session_state.get('unified_mof_prepared_atoms')
    record = st.session_state.get('unified_mof_preparation_record', {})
    try:
        if (prepared is None or record.get('source_fingerprint') != preparation_fingerprint(source)
                or record.get('prepared_fingerprint') != preparation_fingerprint(prepared)):
            return None
    except (ValueError, TypeError):
        return None
    return prepared



def _clear_mof_waiting_state():
    """An incomplete input never exposes a previous geometry or result."""
    _clear_mof_preparation_results()
    for key in ('unified_mof_environment_bundle', 'unified_mof_environment_generation',
                'unified_mof_environment_signature'):
        st.session_state.pop(key, None)


def _render_mof_waiting_preparation(message):
    st.info(message)


def _render_mof_waiting_preview(message):
    st.info(message)


def _render_mof_blocked_run(regime, relax_mode='Normal'):
    st.markdown('## 4) Run calculation')
    st.info('Complete structure preparation to display the calculation settings and run button.')


def _render_mof_waiting_evaluation(regime, message, relax_mode='Normal'):
    _clear_mof_waiting_state()
    st.info(message)
    _render_mof_blocked_run(regime, relax_mode)


def render_mof_preparation(atoms, *, relax_mode='Normal'):
    """Prepare intact layered surfaces automatically; retain nonlayered pore hosts."""
    from ocp_app.core.mof_preparation import preparation_fingerprint, inspect_layered_mof
    st.markdown('## 2) Surface setup')
    st.session_state['surface_setup_stage'] = 1
    if atoms is None:
        _clear_mof_waiting_state()
        _render_mof_waiting_preparation('Upload a MOF CIF in Step 1.')
        return False
    try:
        source_key = preparation_fingerprint(atoms)
        cached = st.session_state.get('unified_mof_layer_inspection', {})
        if cached.get('source') != source_key:
            cached = {'source': source_key, 'result': inspect_layered_mof(atoms)}
            st.session_state['unified_mof_layer_inspection'] = cached
        layers = cached['result']
    except (ValueError, TypeError) as error:
        _clear_mof_waiting_state()
        st.error(str(error))
        _render_mof_waiting_preparation('The prepared MOF will appear after the input structure is checked.')
        return False
    source_changed = st.session_state.get('unified_mof_preparation_source') != source_key
    reset = (source_changed
             or st.session_state.get('unified_mof_preparation_ui_version') != 3)
    default_route = 'layered_surface' if layers['supported'] else 'periodic_pore'
    if reset:
        st.session_state['unified_mof_preparation_source'] = source_key
        st.session_state['unified_mof_preparation_ui_version'] = 3
        for key in ('unified_mof_prepared_atoms', 'unified_mof_preparation_record',
                    'unified_mof_preparation_request', 'unified_mof_surface_layer_count',
                    'unified_mof_surface_relaxation_report'):
            st.session_state.pop(key, None)
        if source_changed:
            st.session_state['unified_mof_preparation_route'] = default_route
            st.session_state['unified_mof_surface_flip'] = False
        for key in list(st.session_state):
            if key.startswith(('unified_mof_external_', 'unified_mof_repeat_',
                               'unified_mof_miller_', 'unified_mof_cut_')):
                st.session_state.pop(key, None)
        _clear_mof_preparation_results()
    st.session_state.pop('unified_mof_surface_layer_count', None)
    routes = ['layered_surface', 'periodic_pore'] if layers['supported'] else ['periodic_pore']
    if st.session_state.get('unified_mof_preparation_route') not in routes:
        st.session_state['unified_mof_preparation_route'] = default_route
    route = st.radio('Adsorption model', routes, horizontal=True,
        format_func=lambda value: {'layered_surface': 'Adsorption surface (slab)',
                                  'periodic_pore': 'Preserve pore structure'}[value],
        key='unified_mof_preparation_route')
    flip = False
    if route == 'layered_surface':
        native_count = int(layers['layer_count'])
        flip = st.checkbox('Flip the surface', key='unified_mof_surface_flip')
        st.caption(f'Retain all {native_count} complete input layers, align the surface, and add 20 Å of vacuum.')
    else:
        st.caption('Preserve the original pore structure, framework, ligands, and OH groups.')
        if not layers['supported']:
            st.info('A layered structure could not be confirmed; preserving the pore structure. ' + str(layers.get('reason', '')))
    request = {'route': route, 'flip': bool(flip),
               'vacuum_A': 20.0, 'source': source_key, 'ui_version': 3}
    request_key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    changed = st.session_state.get('unified_mof_preparation_request') != request_key
    prepared = mof_prepared_atoms(atoms)
    if changed or prepared is None:
        st.session_state['unified_mof_preparation_request'] = request_key
        st.session_state.pop('unified_mof_prepared_atoms', None)
        st.session_state.pop('unified_mof_preparation_record', None)
        st.session_state.pop('unified_mof_surface_relaxation_report', None)
        _clear_mof_preparation_results()
        try:
            settings = {'route': route}
            if route == 'layered_surface':
                settings.update(vacuum_A=20., flip=bool(flip))
            prepared = _apply_mof_preparation(atoms, **settings)
        except (ValueError, TypeError) as error:
            _clear_mof_waiting_state()
            st.error(str(error))
            _render_mof_waiting_preparation('The MOF will appear here after structure preparation is complete.')
            return False
    if route == 'layered_surface':
        if st.button('Relax surface', key='unified_mof_surface_relax'):
            try:
                from ocp_app.core.mof_surface_relaxation import relax_prepared_surface
                from ocp_app.core.state import _push_prepared_update
                from .capture_view import capture_relaxation_steps
                settings = MOFSettings(checkpoint=CACHED_CHECKPOINT, device='cuda',
                    steps=capture_relaxation_steps(relax_mode), fmax=.05, neutral_confirmed=True)
                with st.spinner('Relaxing the surface before adding adsorbates…'):
                    updated, report = relax_prepared_surface(prepared, settings, Path(OUTPUT_ROOT)/'surface_preparation')
                if not report.get('converged') or not report.get('qualified'):
                    raise RuntimeError('Surface relaxation did not converge; retaining the previously prepared structure.')
                _push_prepared_update(updated, 'mof_surface_relaxation', report)
                st.session_state['unified_mof_prepared_atoms'] = updated
                st.session_state['unified_mof_preparation_record'] = updated.info['mof_preparation']
                st.session_state['unified_mof_surface_relaxation_report'] = report
                _clear_mof_preparation_results()
                prepared = updated
            except Paused:
                st.info('Surface relaxation was interrupted. Click the same button to resume the saved calculation.')
            except (ValueError, RuntimeError, OSError) as error:
                st.error(str(error))
        relaxed = st.session_state.get('unified_mof_surface_relaxation_report', {})
        if relaxed.get('converged'):
            st.caption('Surface relaxation before adsorbate placement is complete.')
        else:
            st.caption('Initial structure with surface orientation and vacuum prepared. Surface relaxation has not been run.')
    record = st.session_state['unified_mof_preparation_record']
    st.caption(f"{prepared.get_chemical_formula()} · {len(prepared)} atoms · " +
               ('Adsorption surface (slab)' if route == 'layered_surface' else 'Pore structure'))
    st.markdown('#### Preview (Prepared)')
    from .viewers import show_atoms_3d
    show_atoms_3d(prepared, height=360, width=520, tag='mof_prepared', wrap=False,
                  surface_normal=[0.,0.,1.] if route == 'layered_surface' else None)
    with st.expander('Prepared structure and record', expanded=False):
        from ocp_app.core.structure_ops import atoms_to_cif_bytes
        st.dataframe(pd.DataFrame(prepared.cell.array, columns=['x (Å)', 'y (Å)', 'z (Å)']), hide_index=True)
        st.download_button('Prepared MOF CIF', atoms_to_cif_bytes(prepared, symprec=None), 'SAGE_prepared_MOF.cif',
                           mime='chemical/x-cif', key='unified_mof_prepared_cif')
        audit = {'preparation': record, 'constraints': [c.todict() for c in prepared.constraints],
                 'positions_A': prepared.positions.tolist(), 'numbers': prepared.numbers.tolist(),
                 'cell_A': prepared.cell.array.tolist(), 'PBC': prepared.pbc.tolist()}
        st.download_button('Structure preparation record', json.dumps(audit, ensure_ascii=False, indent=2,
            default=lambda value: value.tolist()), 'SAGE_MOF_preparation.json',
            mime='application/json', key='unified_mof_preparation_json')
    try:
        from ocp_app.core.mof_geometry import validate_host
        validate_host(prepared)
    except ValueError as error:
        st.error(str(error))
        return False
    st.session_state['surface_setup_stage'] = 5
    return True



def _mof_binding_label(mode, species=""):
    labels = {"metal_O": "O → metal", "acceptor_CO2_C": "CO₂ C → O/N site",
              "acceptor_H2O_H": "H₂O H → O/N site", "donor_guest_O": "O ← surface OH/NH"}
    if mode == 'pore_wall_physisorption':
        return 'Pore-wall physisorption (initial hypothesis)'
    return labels.get(mode, mode or "Molecular placement")


def _mof_pose_geometry_label(pose):
    parts = []
    for key, label in (('O_C_O_angle_deg', 'O–C–O'), ('H_O_H_angle_deg', 'H–O–H'),
                       ('M_O_C_angle_deg', 'M–O–C'),
                       ('water_bisector_tilt_from_approach_deg', 'Water bisector–approach axis')):
        if pose.get(key) is not None:
            parts.append(f"{label} {pose[key]:g}°")
    return ' · '.join(parts)


def _mof_pose_selection_label(index, choices):
    pose = choices[index]
    angle = (f"M–O–C {pose['M_O_C_angle_deg']:g}°" if pose.get('M_O_C_angle_deg') is not None else
             f"Water orientation {pose['water_bisector_tilt_from_approach_deg']:g}°"
             if pose.get('water_bisector_tilt_from_approach_deg') is not None else '')
    site = (f"{pose['representative_id']} / pose_{index}" if pose.get('representative_id') else f'pore_{index}')
    return ' · '.join(part for part in (site, _mof_binding_label(pose.get('binding_mode')), angle) if part)


def mof_preview_archive(atoms, species, choices, indices, *, paired_geometry=None, condition='dry'):
    """Export the same local-frame poses used by the preview and run request."""
    from io import BytesIO
    import zipfile
    from ocp_app.core.mof_geometry import guest_at
    from ocp_app.core.structure_ops import atoms_to_cif_bytes
    buffer = BytesIO()
    records = []
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for index in indices:
            if paired_geometry is None:
                pose = choices[index]
                candidate = atoms.copy()
                candidate.extend(guest_at(atoms, species, pose['fractional_center'], pose['rotation_deg']))
            else:
                candidate = paired_geometry
            suffix = '' if condition == 'dry' else '_' + condition
            name = f'pore_{index}_{species}{suffix}.cif'
            archive.writestr(name, atoms_to_cif_bytes(candidate, symprec=None))
            records.append({'file': name, 'pose': choices[index], 'condition': condition,
                'host_atom_count': len(atoms), 'symbols': candidate.get_chemical_symbols(),
                'positions_A': candidate.positions.tolist(), 'cell_A': candidate.cell.array.tolist(),
                'pbc': candidate.pbc.tolist(), 'contacts': _mof_preview_contacts(candidate, len(atoms))})
        archive.writestr('preview_manifest.json', json.dumps({
            'schema': 1, 'geometry_status': 'unrelaxed_initial_candidates',
            'atom_index_reference': 'Original ASE order; CIF order may differ. Match symbols and coordinates with periodic images.',
            'structures': records}, ensure_ascii=False, indent=2,
            default=lambda value: value.tolist() if hasattr(value, 'tolist') else str(value)))
    return buffer.getvalue()


def _review_mof_candidates(atoms, plan, bundle, grid, generation_key):
    """Keep the existing calculation choices visible in the original site UI."""
    selected = {}
    for species, choices in bundle.get('mof_candidate_options', {}).items():
        if not choices:
            continue
        label = {'CO2': 'CO₂', 'H2O': 'H₂O'}.get(species, species)
        selected[species] = st.selectbox(f'{label} calculation site', list(range(len(choices))),
            index=bundle.get('mof_candidate_indices', {}).get(species, 0),
            format_func=lambda index, poses=choices: _mof_pose_selection_label(index, poses),
            key=f'unified_mof_candidate_{species}_{generation_key[:12]}')
    if selected != bundle.get('mof_candidate_indices', {}):
        bundle = generate_review_states(atoms, plan, grid=grid, candidate_indices=selected,
                                        ref_dir='/home/junhee/projects/ref_gas')
    rows = []
    from ocp_app.core.mof_site_selection import representative_mof_sites
    is_surface = atoms.info.get('mof_preparation', {}).get('route') == 'layered_surface'
    for site in representative_mof_sites(atoms, max_per_class=2):
        row = {'label': site['representative_id'], 'class': site['site_class'],
               'represented': site['represented_count']}
        if is_surface:
            row['exposed_top'] = bool(site['exposed_top'])
        rows.append(row)
    if is_surface:
        columns = ['label', 'class', 'represented', 'exposed_top']
        st.caption('Similar sites on the upper surface are grouped to display representative sites.')
    else:
        columns = ['label', 'class', 'represented']
        st.caption('Similar chemical environments on the pore wall are grouped into representative sites. Only poses that pass molecular collision checks appear in the selection list.')
    st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, use_container_width=True)
    return bundle


def _mof_preview_contacts(preview, host_n):
    from ocp_app.core.mof_geometry import framework_contact
    host = preview[:host_n]
    contacts = []
    for offset in range(host_n, len(preview), 3):
        indices = list(range(offset, min(offset + 3, len(preview))))
        guest = preview[indices]
        formula = guest.get_chemical_formula()
        if formula not in {"CO2", "H2O"}:
            continue
        report = framework_contact(host, guest)
        if "guest_atom" not in report:
            continue
        interaction = {'metal_O': 'coordination', 'acceptor_H2O_H': 'hydrogen_bond',
                       'donor_guest_O': 'hydrogen_bond', 'acceptor_CO2_C': 'proximity_control'}.get(
                           report.get('binding_mode'), 'proximity_control')
        contacts.append({**report, "guest_atom": offset + report["guest_atom"],
                         "guest_indices": indices, "pbc": preview.pbc.tolist(),
                         "interaction_type": interaction,
                         "host_element": host[report["host_atom"]].symbol,
                         "guest_element": guest[report["guest_atom"]].symbol,
                         "label": {"CO2": "CO₂", "H2O": "H₂O"}[formula]})
    return contacts


def _render_mof_candidate_preview(atoms, bundle):
    """Display existing dry/paired poses without changing calculation choices."""
    available = {species: choices for species, choices in bundle.get('mof_candidate_options', {}).items()
                 if choices}
    if not available:
        _render_mof_waiting_preview('Valid adsorption poses will appear here when identified in the structure.')
        return
    st.markdown('#### 3D Preview (Geometry seeds)')
    if st.session_state.get('unified_mof_preview_adsorbate') not in available:
        st.session_state['unified_mof_preview_adsorbate'] = next(iter(available))
    species = st.selectbox('Preview adsorbate', list(available),
        format_func=lambda key: {'CO2': 'CO₂', 'H2O': 'H₂O'}.get(key, key),
        key='unified_mof_preview_adsorbate')
    paired = {}
    if species == 'CO2':
        for row in bundle['states']:
            meta = row['candidate'].metadata
            count = meta.get('water_count', 0)
            if row['status'] == 'hydration_pair_review' and meta.get('role') == 'capture' and count:
                paired.setdefault(f'water_{count}', row['candidate'].atoms)
    conditions = ['dry'] + list(paired)
    if st.session_state.get('unified_mof_preview_condition', 'dry') not in conditions:
        st.session_state['unified_mof_preview_condition'] = 'dry'
    condition = st.selectbox('Preview condition', conditions,
        format_func=lambda key: 'Dry' if key == 'dry' else f'CO₂ + H₂O {key.split("_")[-1]}',
        key='unified_mof_preview_condition')
    selected_index = bundle.get('mof_candidate_indices', {}).get(species, 0)
    selection_key = hashlib.sha256(json.dumps(bundle.get('mof_candidate_indices', {}),
                                              sort_keys=True).encode()).hexdigest()[:12]
    choices = available[species]
    modes = list(dict.fromkeys(pose.get('binding_mode', '') for pose in choices))
    selected_mode = choices[selected_index].get('binding_mode', '')
    if condition == 'dry' and len(modes) > 1:
        mode_key = 'unified_mof_preview_binding_mode_' + species
        if st.session_state.get(mode_key) not in modes:
            st.session_state[mode_key] = selected_mode
        selected_mode = st.selectbox('Binding mode', modes,
            format_func=_mof_binding_label, key=mode_key)
    else:
        st.caption(_mof_binding_label(selected_mode))
    view_options = ([i for i, pose in enumerate(choices) if pose.get('binding_mode', '') == selected_mode]
                    if condition == 'dry' else [selected_index])
    view_key = f'unified_mof_view_site_{species}_{condition}_{selection_key}_{selected_mode}' 
    if st.session_state.get(view_key, selected_index) not in view_options:
        st.session_state[view_key] = selected_index if selected_index in view_options else view_options[0]
    default_index = selected_index if selected_index in view_options else view_options[0]
    index = st.selectbox('Select site to view', view_options,
        index=view_options.index(default_index), format_func=lambda value: _mof_pose_selection_label(value, choices),
        disabled=len(view_options) == 1, key=view_key)
    from ocp_app.core.mof_geometry import guest_at
    from ocp_app.core.structure_ops import atoms_to_cif_bytes
    from .viewers import show_atoms_3d, adsorption_contact_caption, CONTACT_DISPLAY_LEGEND
    if condition == 'dry':
        pose = choices[index]
        preview = atoms.copy()
        preview.extend(guest_at(atoms, species, pose['fractional_center'], pose['rotation_deg']))
    else:
        preview = paired[condition].copy()
    contacts = _mof_preview_contacts(preview, len(atoms))
    preview_label = {'CO2': 'CO₂', 'H2O': 'H₂O'}[species]
    contacts.sort(key=lambda contact: contact.get('label') != preview_label)
    show_atoms_3d(preview, height=420, width=900, tag=f'mof_geom_seed_{species}_{condition}_{index}',
                  wrap=False, contacts=contacts, periodic_host_count=len(atoms))
    if contacts:
        st.caption(adsorption_contact_caption(contacts) + ' · ' + CONTACT_DISPLAY_LEGEND
                   + ' · Initial pose before relaxation.')
        if not all(row['contact_valid'] for row in contacts):
            st.warning('Some molecules have no close framework contact. Select another calculation site.')
    geometry_label = _mof_pose_geometry_label(choices[index])
    if geometry_label:
        st.caption(geometry_label + ' · Initial pose aligned to the local adsorption site; it can change freely during relaxation.')
    if st.button('Export preview CIFs (zip)', key='unified_mof_export_previews'):
        archive = mof_preview_archive(atoms, species, choices, view_options,
            paired_geometry=preview if condition != 'dry' else None, condition=condition)
        st.download_button('Download preview_sites.zip', archive, 'preview_sites.zip',
                           'application/zip', key='unified_mof_preview_zip')
    st.caption('Preview selections do not change the calculation poses. Hydrated conditions show the actual coadsorption calculation poses.')



def _render_mof_environment_review(atoms, regime):
    """Show actual, charge-unresolved initial structures without ODAC execution."""
    from ocp_app.core.mof_environment import SCHEMA, generate_mof_environment_candidates, environment_archive
    from ocp_app.core.mof_preparation import preparation_fingerprint
    from ocp_app.core.mof_geometry import MOF_PLACEMENT_RECIPE
    from .viewers import show_atoms_3d, adsorption_contact_caption, CONTACT_DISPLAY_LEGEND
    context = EvaluationContext('mof', KOH_M=None, environment_regime=regime)
    try:
        plan = build_evaluation_plan(atoms, context, ['CO2'])
        generation_key = hashlib.sha256(json.dumps({
            'source': preparation_fingerprint(atoms), 'environment': regime, 'schema': SCHEMA,
            'placement_recipe': MOF_PLACEMENT_RECIPE}, sort_keys=True).encode()).hexdigest()
        if st.session_state.get('unified_mof_environment_generation') != generation_key:
            proposals = generate_mof_environment_candidates(atoms, regime)
            st.session_state['unified_mof_environment_bundle'] = proposals
            st.session_state['unified_mof_environment_generation'] = generation_key
        proposals = st.session_state['unified_mof_environment_bundle']
    except (ValueError, TypeError) as error:
        st.error(str(error))
        _render_mof_waiting_evaluation(regime, 'Could not prepare environment candidates. Check the input structure.')
        return
    st.session_state['unified_mof_environment_signature'] = proposals['signature']
    st.markdown('### Geometry representative sites')
    rows = []
    for proposal in proposals['candidates']:
        meta = proposal['metadata']
        anchor = meta['anchor_candidate_index']
        position = proposal['host'].positions[anchor]
        rows.append({'label': proposal['candidate_id'], 'kind': proposal['recipe'],
                     'x': float(position[0]), 'y': float(position[1]), 'z': float(position[2])})
    st.dataframe(pd.DataFrame(rows, columns=['label','kind','x','y','z']),
                 hide_index=True, use_container_width=True)
    st.markdown('#### 3D Preview (Geometry seeds)')
    if proposals['candidates']:
        adsorbate = st.selectbox('Preview adsorbate', ['CO2', 'Host'],
            format_func=lambda value: 'CO₂' if value == 'CO2' else 'Modified MOF',
            key='unified_mof_environment_preview_adsorbate')
        lookup = {item['candidate_id']: item for item in proposals['candidates']}
        selected = st.selectbox('Select site to view', list(lookup),
            format_func=lambda value: (lookup[value]['recipe'] + ' · ' +
                str(lookup[value]['metadata']['anchor_source_index'])),
            key='unified_mof_environment_site_' + proposals['signature'][:12])
        proposal = lookup[selected]
        preview = proposal['complex'] if adsorbate == 'CO2' else proposal['host']
        if preview is None:
            preview = proposal['host']
            st.info('CO₂ could not be placed for this candidate within the current pore search region.')
        contacts = _mof_preview_contacts(preview, len(proposal['host']))
        show_atoms_3d(preview, height=420, width=900, tag='mof_'+selected, wrap=False, contacts=contacts,
                      periodic_host_count=len(proposal['host']))
        if contacts:
            st.caption(adsorption_contact_caption(contacts) + ' · ' + CONTACT_DISPLAY_LEGEND
                       + ' · Initial pose before relaxation.')
        if st.button('Export preview CIFs (zip)', key='unified_mof_environment_export'):
            st.download_button('Download preview_sites.zip', environment_archive(proposals),
                'preview_sites.zip', 'application/zip', key='unified_mof_environment_zip')
    else:
        st.info('This structure has no anchor that supports the selected environment. No arbitrary fragments were inserted into the pores.')
        show_atoms_3d(atoms, height=420, width=900, tag='mof_environment_no_anchor', wrap=False)
    st.caption('Initial structural candidates generated by adding H, binding OH, or removing H. They do not establish acid–base equilibrium or the actual electronic charge.')
    with st.expander('Structure details', expanded=False):
        st.json({'plan': plan, 'environment': regime, 'signature': proposals['signature'],
                 'candidates': [item['metadata'] for item in proposals['candidates']],
                 'pending': proposals['pending']})
    st.markdown('## 4) Run calculation')
    st.selectbox('Relaxation level (OCP)', ['Fast','Normal','Tight'], index=1,
                 disabled=True, key='unified_mof_environment_relaxation_level')
    st.warning('Acid/basic structural candidates require validated charge compensation and calculation methods; neutral ODAC quantitative calculations are unavailable for these candidates.')
    st.button('Run CO₂ capture calculation', disabled=True, type='primary', key='unified_capture_run')

def _render_mof_final_geometry(report):
    from ocp_app.core.mof_odac import unpack
    from .viewers import show_atoms_3d, adsorption_contact_caption, CONTACT_DISPLAY_LEGEND
    choices = []
    for row in report['state_results']:
        detail = row.get('detail', {})
        for study in detail.get('substudies') or [detail]:
            if study.get('final_geometry') is not None:
                choices.append((row['label'], study))
    if not choices:
        return
    st.markdown('#### Optimized structure')
    if st.session_state.get('unified_mof_result_structure', 0) not in range(len(choices)):
        st.session_state['unified_mof_result_structure'] = 0
    selected = st.selectbox('Calculation structure', list(range(len(choices))),
        format_func=lambda index: (choices[index][0] + ' · H₂O ' +
            str(choices[index][1].get('water_count', 0)) + ' · ' +
            str(choices[index][1].get('water_variant', 0))), key='unified_mof_result_structure')
    _, study = choices[selected]
    final = unpack(study['final_geometry'])
    host_n = int(study['framework_host_n'])
    contacts = _mof_preview_contacts(final, host_n)
    show_atoms_3d(final, height=420, width=900, tag='mof_optimized', wrap=False, contacts=contacts,
                  periodic_host_count=host_n)
    retained = study.get('adsorption_contact_retained')
    st.caption('Relaxed structure' + ' · ' +
               ('Target molecule contact retained' if retained is True else 'Detached / contact lost' if retained is False else 'Contact review required')
               + (' · Converged' if study.get('status') == 'computed_neutral_substudy' else ' · Not converged / structural review required'))
    if retained is True and study.get('all_guest_contacts_retained') is False:
        st.warning('The target molecule retained contact, but framework contacts of the water background changed. Review comparisons under hydrated conditions.')
    if contacts:
        st.caption(adsorption_contact_caption(contacts) + ' · ' + CONTACT_DISPLAY_LEGEND)


def _show_report(report):
    attempted = {'computed_neutral_substudy', 'unqualified_or_failed_substudy',
                 'partially_computed_or_unqualified'}
    if not report['reaction_rows'] and not any(row['status'] in attempted for row in report['state_results']):
        return
    st.markdown('## 5) Results')
    rows = []
    for row in report['state_results']:
        detail = row.get('detail', {})
        studies = detail.get('substudies') or [detail]
        for study in studies:
            count = study.get('water_count')
            successful = study.get('status') == 'computed_neutral_substudy'
            retained = study.get('adsorption_contact_retained')
            background_changed = retained is True and study.get('all_guest_contacts_retained') is False
            rows.append({'Molecule': row['label'],
                'Condition': f'{count} H₂O' if count else 'Dry',
                'Water configuration': study.get('water_variant', 0),
                'Adsorption ΔE (eV)': study.get('d_E') if successful and retained is not False and not background_changed else None,
                'Status': ('Water background changed / review required' if background_changed else 'Detached / contact lost' if retained is False else 'Contact retained' if successful and retained is True
                         else 'Calculation complete' if successful else 'Not calculated / review required'),
                'Notes': study.get('reason', '')})
    for missing in report.get('mof_hydration_pending', []):
        rows.append({'Molecule': 'CO₂', 'Condition': f"{missing['water_count']} H₂O",
            'Water configuration': missing.get('water_variant', 0), 'Adsorption ΔE (eV)': None,
            'Status': 'Pose generation failed', 'Notes': missing.get('reason', '')})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption('More negative ΔE indicates more favorable adsorption relative to the specified reference. Comparisons across water counts describe molecular coadsorption, not the full KOH–GPE system or capture capacity.')
    _render_mof_final_geometry(report)
    st.download_button('Results CSV', evaluation_csv(report), 'SAGE_capture_reactions.csv',
                       mime='text/csv', key='unified_evaluation_csv')
    with st.expander('Calculation and validation details', expanded=False):
        st.json(report)
        st.download_button('Full results JSON', json.dumps(report, ensure_ascii=False, indent=2, default=str),
                           'SAGE_capture_evaluation.json', key='unified_evaluation_download')


def _save_mof_report(report, bundle, settings, output, review_key):
    from ocp_app.core.mof_odac import save
    Path(output).mkdir(parents=True, exist_ok=True)
    settings_key = hashlib.sha256(json.dumps(asdict(settings), sort_keys=True).encode()).hexdigest()[:12]
    base = Path(output) / ('evaluation_' + bundle['plan']['evaluation_id'][:16] +
                          '_' + review_key[:12] + '_' + settings_key + '.json')
    data = evaluation_csv(report)
    payload = json.dumps(report, sort_keys=True, ensure_ascii=False,
                         allow_nan=False, separators=(',', ':')).encode('utf-8')
    # Changed policy/native outcomes are a new publication, never an overwrite.
    version = hashlib.sha256(payload + b'\0CSV\0' + data).hexdigest()[:24]
    def compatible(path):
        if path.exists():
            try:
                if json.loads(path.read_text(encoding='utf-8')) != report:
                    return False
            except (ValueError, UnicodeError):
                return False
        csv_path = path.with_suffix('.csv')
        return not csv_path.exists() or csv_path.read_bytes() == data
    path = base if compatible(base) else base.with_name(base.stem + '_r' + version + '.json')
    if not compatible(path):
        raise ValueError('The versioned result file has conflicting contents; the original was preserved.')
    if not path.exists():
        save(path, report)
    csv_path = path.with_suffix('.csv')
    if not csv_path.exists():
        csv_path.write_bytes(data)
    return path


def render_capture_evaluation(atoms, *, material_type, stage_ready=True, model_profile='auto', relax_mode='Normal'):
    """Use the same prepare -> settings -> run -> results flow as other reactions."""
    if material_type != 'mof':
        from .capture_view import render_capture_workflow
        return render_capture_workflow(atoms, material_type=material_type, stage_ready=stage_ready,
                                       model_profile=model_profile, relax_mode=relax_mode)
    st.markdown('## 3) Site selection')
    if atoms is None or not stage_ready:
        message = ('Upload a MOF CIF to select adsorption sites.' if atoms is None else
                   'Complete structure preparation in Step 2.')
        _render_mof_waiting_evaluation(None, message, relax_mode)
        return
    try:
        from ocp_app.core.mof_geometry import validate_host
        validate_host(atoms)
    except (ValueError, TypeError) as error:
        st.error(str(error))
        _render_mof_waiting_evaluation(None, 'Check the input structure in Step 2.', relax_mode)
        return
    regime = st.selectbox('Environment', ['acid', 'neutral', 'basic'], index=1,
        format_func=lambda value: value.title(), key='capture_environment_mof')
    if st.session_state.get('unified_mof_active_environment') != regime:
        _clear_mof_preparation_results()
        st.session_state['unified_mof_active_environment'] = regime
    st.markdown('### A. Site generation mode')
    st.radio('Choose how Step 3 should generate candidate sites', ['Geometry auto-detection'],
             horizontal=True, key='unified_mof_site_generation_mode')
    st.markdown('### B. Site selection details')
    st.caption('Representative geometry-based sites are generated from the prepared structure below.')
    if regime == 'neutral':
        hydration = st.checkbox('Compare CO₂/H₂O coadsorption', value=True, key='unified_mof_hydration_enabled')
        include_water = st.checkbox('Include water-only adsorption', key='unified_mof_include_water')
        st.caption('Neutral CO₂/H₂O coadsorption (without electrolyte)')
    if regime != 'neutral':
        _render_mof_environment_review(atoms, regime)
        return
    variants, seed, grid = 1, 0, 3
    selected = ['CO2', 'H2O'] if include_water else ['CO2']
    context = EvaluationContext('mof', KOH_M=None, environment_regime=regime)
    try:
        # The input was validated before rendering ready-state controls.
        plan = build_evaluation_plan(atoms, context, selected)
    except (ValueError, TypeError) as error:
        st.error(str(error))
        _render_mof_waiting_evaluation(regime, 'Sites and initial poses will appear after the input structure is checked.', relax_mode)
        return
    from ocp_app.core.mof_geometry import MOF_PLACEMENT_RECIPE
    water_counts = (0, 1, 2)
    if hydration:
        water_counts = tuple(st.multiselect('Additional water molecules to calculate', [0, 1, 2], default=[0, 1, 2],
            key='unified_mof_hydration_counts_' + plan['evaluation_id']))
        if not water_counts or not any(water_counts):
            st.info('Select at least one hydrated condition. To calculate only dry conditions, disable the coadsorption comparison.')
            _render_mof_blocked_run(regime, relax_mode)
            return
    controls = {'enabled': bool(hydration), 'variants': variants, 'seed': seed,
                'water_counts': list(water_counts)}
    generation_key = hashlib.sha256(json.dumps({'plan': plan['evaluation_id'], 'grid': grid,
        'hydration': controls, 'placement_recipe': MOF_PLACEMENT_RECIPE, 'pore_wall_fallback': 'intact_pore_wall_rigid_CO2_v1'}, sort_keys=True).encode()).hexdigest()
    key = 'unified_capture_bundle'
    if st.session_state.get('unified_mof_generation_key') != generation_key:
        _clear_mof_preparation_results()
        try:
            bundle = generate_review_states(atoms, plan, grid=grid, ref_dir='/home/junhee/projects/ref_gas')
        except (ValueError, TypeError) as error:
            st.error(str(error))
            _render_mof_waiting_evaluation(regime, 'Could not prepare adsorption candidates. Check the structure.', relax_mode)
            return
        st.session_state[key] = bundle
        st.session_state['unified_mof_generation_key'] = generation_key
    bundle = st.session_state[key]
    st.markdown('### Geometry representative sites')
    bundle = _review_mof_candidates(atoms, plan, bundle, grid, generation_key)
    try:
        if hydration and (not bundle.get('mof_hydration')
                or bundle['mof_hydration'].get('variants') != variants
                or bundle['mof_hydration'].get('seed') != seed
                or bundle['mof_hydration'].get('water_counts') != list(water_counts)
                or bundle['mof_hydration'].get('placement_recipe') != MOF_PLACEMENT_RECIPE):
            bundle = configure_hydration(bundle, water_counts=water_counts, variants=variants, seed=seed)
    except ValueError as error:
        _clear_mof_execution_state()
        _render_mof_candidate_preview(atoms, bundle)
        st.error(str(error))
        _render_mof_blocked_run(regime, relax_mode)
        return
    bundle['mof_hydration_controls'] = controls
    st.session_state[key] = bundle
    _render_mof_candidate_preview(atoms, bundle)
    review_key = mof_review_signature(bundle)
    if st.session_state.get('unified_mof_review_signature') != review_key:
        _clear_mof_execution_state()
        st.session_state['unified_mof_review_signature'] = review_key
    st.markdown('## 4) Run calculation')
    from .capture_view import capture_relaxation_steps
    levels = ['Fast', 'Normal', 'Tight']
    level = st.selectbox('Relaxation level (OCP)', levels,
        index=levels.index(relax_mode) if relax_mode in levels else 1,
        key='unified_mof_relaxation_level')
    steps = capture_relaxation_steps(level)
    fmax, device, checkpoint, output = 0.05, 'cuda', CACHED_CHECKPOINT, OUTPUT_ROOT
    execution_key = mof_execution_signature(bundle, checkpoint, device, steps, fmax, output)
    if st.session_state.get('unified_current_execution') != execution_key:
        st.session_state.pop('unified_active_run', None)
        st.session_state.pop('unified_capture_resume_path', None)
        st.session_state['unified_current_execution'] = execution_key
    supported = any(row['status'] == 'supported_neutral_calculation' for row in bundle['states'])
    if not supported:
        st.info('No valid adsorption poses were found. Check the structure prepared in Step 2.')
    if bundle.get('pending'):
        st.info('Poses could not be generated for some conditions. Only generated conditions will be calculated; omitted conditions are recorded in the result details.')
    if st.button('Run CO₂ capture calculation', type='primary', disabled=not supported, key='unified_capture_run'):
        st.session_state.pop('unified_capture_report', None)
        st.session_state.pop('unified_report_execution', None)
        try:
            validate_host(atoms)
            settings = MOFSettings(checkpoint=checkpoint, device=device, steps=steps,
                                   fmax=fmax, neutral_confirmed=True)
            def progress(species, run):
                st.session_state['unified_active_run'] = str(run)
                st.session_state['unified_capture_resume_path'] = str(run)
            with st.spinner('Calculating CO₂ adsorption…'):
                report = run_mof_supported(bundle, settings, output, progress=progress)
            report['mof_candidate_review'] = {'grid': grid, 'indices': bundle['mof_candidate_indices'],
                                              'signature': review_key}
            # Keep a completed result visible even if publication has an I/O error.
            st.session_state['unified_capture_report'] = report
            st.session_state['unified_report_execution'] = execution_key
            _save_mof_report(report, bundle, settings, output, review_key)
        except Paused as error:
            st.info(str(error))
        except Exception as error:
            st.error(str(error))
    with st.expander('Run history', expanded=False):
        run_path = st.session_state.get('unified_active_run', '')
        if run_path and st.button('Request safe stop', key='unified_capture_stop'):
            try:
                request_stop(run_path)
                st.success('A stop at the next checkpoint boundary was requested.')
            except Exception as error:
                st.error(str(error))
        st.caption('After stopping, remove only the STOP file for this run and use the same calculation button to reuse completed states.')
        st.json(plan)
        st.download_button('Review structures and calculation plan ZIP', review_archive(bundle),
                           'SAGE_capture_state_review.zip', mime='application/zip', key='unified_capture_handoff', on_click='ignore')
    report = st.session_state.get('unified_capture_report')
    _show_report(report if report and report['evaluation_id'] == plan['evaluation_id']
        and st.session_state.get('unified_report_execution') == execution_key else unified_report(plan, []))
