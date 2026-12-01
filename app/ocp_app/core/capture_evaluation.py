"""Shared capture evaluation plan, geometry handoff and material adapters.

No new species is authorized for ODAC by this module. A chemical criterion can
be required while its numerical method is unavailable. Stability is a separate
evidence gate and never inferred from adsorption energy alone.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from io import BytesIO, StringIO
from importlib import metadata
import hashlib
import json
import zipfile

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.io import write

from .capture_registry import CaptureCandidate, CaptureSettings, CaptureReaction
from .capture_geometry import generate_capture_candidates
from .capture_thermo import evaluate_reactions, validate_reaction
from .capture_evaluation_registry import (MATERIALS, MECHANISMS, REPRESENTATIONS, SPECIES,
                                          STABILITY_CRITERIA, capability, default_species, mechanism_requirements)
from . import mof_odac
from .mof_geometry import pore_candidates, placement_gate, MOF_POSE_METADATA_KEYS


@dataclass(frozen=True)
class EvaluationContext:
    material: str
    mechanism: str = 'direct_binding'
    representation: str = 'neutral_proxy'
    KOH_M: float | None = 1.0
    include_orr: bool = False
    include_her: bool = False
    interface_description: str = ''
    stability_evidence: str = ''
    temperature_K: float | None = None
    potential_V_RHE: float | None = None
    duration_h: float | None = None
    environment_regime: str | None = None

    def validate(self):
        if self.environment_regime not in {None, "acid", "neutral", "basic"}:
            raise ValueError("Environment must be Acid, Neutral, Basic, or unspecified")
        if self.material not in MATERIALS or self.mechanism not in MECHANISMS or self.representation not in REPRESENTATIONS:
            raise ValueError('Unknown material/evaluation mechanism/representation')
        if self.KOH_M is not None and (not np.isfinite(self.KOH_M) or self.KOH_M < 0):
            raise ValueError('KOH concentration must be finite and nonnegative, or explicitly unspecified')
        for value in [self.temperature_K,self.potential_V_RHE,self.duration_h]:
            if value is not None and not np.isfinite(value):
                raise ValueError('Condition metadata must be finite or explicitly unspecified')
        if self.temperature_K is not None and self.temperature_K<=0 or self.duration_h is not None and self.duration_h<0:
            raise ValueError('Invalid temperature/duration')


def local_capabilities(checkpoint=None):
    try:
        version = metadata.version('fairchem-core')
    except metadata.PackageNotFoundError:
        version = None
    return {'fairchem_core': version, 'cached_checkpoint_exists': bool(checkpoint and Path(checkpoint).is_file()),
            'checkpoint_task_support': 'checked by the existing loader at execution; installation alone is not proof',
            'charge_spin_control': 'OMOL-specific; do not subtract OMOL molecular energies from OC/ODAC host energies'}


def build_evaluation_plan(atoms, context, species=None, *, execution_profile=None):
    context.validate()
    selected = species if species is not None else default_species(context.mechanism, context.include_orr, context.include_her)
    if not selected or len(selected) != len(set(selected)) or any(k not in SPECIES for k in selected):
        raise ValueError('Select distinct registered evaluation species')
    if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError('A finite nonempty structure is required')
    occupancy = atoms.info.get('occupancy', {})
    if occupancy and any(len(v)!=1 or any(abs(float(x)-1)>1e-8 for x in v.values()) for v in occupancy.values()):
        raise ValueError('Resolve partial/disordered occupancy before atomistic evaluation')
    neutral_error = None
    if context.material == 'mof':
        try:
            from .mof_geometry import validate_host
            validate_host(atoms)
        except ValueError as error:
            neutral_error = str(error)
    is_environment_proposal = context.material == 'mof' and 'mof_environment_proposal' in atoms.info
    input_charge = None if is_environment_proposal else atoms.info.get('charge', 0)
    input_spin = None if is_environment_proposal else atoms.info.get('spin', 0)
    rows = []
    for key in selected:
        spec = SPECIES[key]
        rows.append({**spec.as_dict(), **capability(context.material, context.representation, key,
                    interface_defined=bool(context.interface_description)), 'energy_eV': None})
        if context.material != 'mof' and context.representation=='neutral_proxy':
            rows[-1]['planned_task'] = execution_profile.task if execution_profile and key in {'CO2','H2O','OH_bound','H_bound'} else None
            rows[-1]['planned_model'] = execution_profile.model if rows[-1]['planned_task'] else None
        else:
            rows[-1]['planned_task'] = rows[-1]['task'] if rows[-1]['status']=='supported_neutral_calculation' else None
        if neutral_error and rows[-1]['status']=='supported_neutral_calculation':
            rows[-1].update(status='input_review_required',task=None,planned_task=None,reason=neutral_error)
        if context.material == 'mof' and context.environment_regime in {'acid', 'basic'}:
            rows[-1].update(status='environment_preparation_only', task=None,
                planned_task=None, planned_model=None,
                reason='Acid/Basic H/OH framework states are geometry proposals; quantitative evaluation requires a validated charge-compensated method.')
    signature = {'numbers': atoms.numbers.tolist(), 'positions': atoms.positions.tolist(), 'cell': atoms.cell.tolist(),
                 'pbc': atoms.pbc.tolist(), 'constraints': [c.todict() for c in atoms.constraints],
                 'charge': input_charge, 'spin': input_spin,
                 'context': asdict(context), 'species': selected,
                 'mof_preparation': atoms.info.get('mof_preparation') if context.material == 'mof' else None,
                 'execution_profile':{'model':execution_profile.model,'task':execution_profile.task} if execution_profile else None}
    if is_environment_proposal:
        signature['mof_environment_proposal'] = atoms.info['mof_environment_proposal']
    key = hashlib.sha256(json.dumps(signature, sort_keys=True, default=lambda x: x.tolist(), allow_nan=False).encode()).hexdigest()
    geometry_scope = mof_odac.geometry_scope(atoms) if context.material == 'mof' else None
    if geometry_scope and geometry_scope['geometry'] == 'layered_surface':
        for row in rows:
            if row['status'] == 'supported_neutral_calculation':
                row.update(calculation_scope='neutral_layered_surface_exploration',
                    model_surface_accuracy_validated=False,
                    reason='Chemically preserved MOF slab; neutral molecular exploration with matched references, without interface-accuracy validation.')
    return {'schema': 1, 'evaluation_id': key, 'context': asdict(context), 'criteria': rows,
            'geometry_scope': geometry_scope,
            'structure_identity': {'atoms':len(atoms),'formula':atoms.get_chemical_formula(),'cell_A':atoms.cell.tolist(),
                'PBC':atoms.pbc.tolist(),'input_charge':input_charge,'input_spin':input_spin},
            'mechanism_requirements': mechanism_requirements(context.mechanism, context.include_orr, context.include_her),
            'stability_gate': {'status': 'evidence_supplied_for_review' if context.stability_evidence else 'not_assessed',
                'criteria': list(STABILITY_CRITERIA), 'evidence': context.stability_evidence,
                'established_by_adsorption_energy': False, 'KOH_stability_established': False},
            'condition_scope': ('No electrolyte concentration is specified or modeled; a label does not add electrolyte or potential'
                                if context.KOH_M is None else
                                'KOH concentration is a target experimental condition; no electrolyte or potential is added by a label'),
            'overall_target_condition_ranking_allowed': False,
            'cross_task_energy_subtraction_allowed': False,
            'environment_scope': {'regime': context.environment_regime,
                'classification': 'initial_structure_preset', 'pH_equilibrium_modeled': False,
                'electrolyte_concentration_modeled': False}}


def _review_fragment(key, ref_dir):
    """Reuse SAGE's surface-intermediate template loader, without inference."""
    spec = SPECIES[key]
    if spec.phase == 'aqueous':
        raise ValueError('Aqueous ions require a defined electrolyte; no neutral-fragment substitute')
    if key in {'CO2', 'H2O', 'O2'}:
        return molecule(key), 'existing ASE molecular-template convention'
    if key == 'H_bound':
        return Atoms('H', positions=[[0, 0, 0]]), 'existing SAGE H-seed convention'
    from .anchors.CHE_mode import _load_ads_template
    return _load_ads_template(spec.template, ref_dir=ref_dir), 'existing SAGE CHE/oxygen adsorbate template'


def mof_review_signature(bundle):
    """Identify the reviewed poses without changing their energy convention."""
    payload = {'evaluation_id': bundle['plan']['evaluation_id'],
               'grid': bundle.get('mof_grid', 3),
               'indices': bundle.get('mof_candidate_indices', {}),
               'hydration': bundle.get('mof_hydration'),
               'states': [{'species': row['species'], 'geometry': mof_odac.pack(row['candidate'].atoms)}
                          for row in bundle['states']
                          if row['status'] == 'supported_neutral_calculation' and row['species'] in {'CO2', 'H2O'}]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def mof_execution_signature(bundle, checkpoint, device, steps, fmax, output):
    """Keep displayed results scoped to their reviewed geometry and settings."""
    path = Path(checkpoint)
    stat = path.stat() if path.is_file() else None
    payload = {'review': mof_review_signature(bundle) if bundle else None,
               'checkpoint': str(checkpoint), 'size': stat.st_size if stat else None,
               'mtime_ns': stat.st_mtime_ns if stat else None,
               'device': device, 'steps': int(steps), 'fmax': float(fmax),
               'output': str(Path(output).resolve())}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def generate_review_states(atoms, plan, *, grid=3, ref_dir='ref_gas', candidate_indices=None):
    """Generate review geometry, never turn formal solution ions into radicals."""
    context = EvaluationContext(**plan['context'])
    states, pending = [], []
    candidate_options, resolved_indices = {}, {}
    candidate_indices = {} if candidate_indices is None else dict(candidate_indices)
    if context.material == 'mof' and (type(grid) is not int or grid not in range(2, 9)):
        raise ValueError('MOF grid must be an integer from 2 to 8.')
    if any(key not in {'CO2', 'H2O'} or type(index) is not int or index < 0
           for key, index in candidate_indices.items()):
        raise ValueError('Select a nonnegative existing CO2/H2O candidate index.')
    if context.material != 'mof':
        settings = CaptureSettings(max_sites=1, max_backgrounds=1, coverages=(0.,), azimuths=(0.,),
                                   include_hydrogen=context.include_her)
        existing = generate_capture_candidates(atoms, settings)
        selected = {r['key'] for r in plan['criteria']}
        for candidate in existing:
            relevant = (candidate.kind == 'base' or candidate.co2_indices and 'CO2' in selected
                        or candidate.kind in {'water_ads','water_dissociated'} and 'H2O' in selected
                        or candidate.kind == 'oh_ads' and 'OH_bound' in selected
                        or candidate.kind == 'surface_h' and context.include_her)
            if relevant:
                states.append({'candidate': candidate, 'species': candidate.kind, 'status': 'legacy_surface_review',
                               'source': 'capture_geometry.generate_capture_candidates'})
    for row in plan['criteria']:
        key = row['key']
        if row['phase'] == 'aqueous':
            pending.append({'species': key, 'status': 'electrolyte_definition_and_method_required',
                            'formal_charge': row['formal_charge'], 'geometry_generated': False})
            continue
        if context.material != 'mof':
            # Existing surface candidates above retain their actual parent atom
            # origins. ORR/O2 extensions remain explicit method/anchor handoffs.
            if key in {'O2','O_bound','OOH_bound'}:
                pending.append({'species': key, 'status': 'use_existing_OER_ORR_anchor_review', 'geometry_generated': False,
                                'reason': 'Existing OER/oxygen templates and same-site states are available; this capture runner does not infer their kinetics.'})
            continue
        try:
            if key in {'CO2','H2O'}:
                # Bounded framework-contact seeds replace free pore-center insertion.
                choices = pore_candidates(atoms, key, grid=grid, maximum=3 * grid ** 3)
                if not choices and key == 'CO2':
                    from .mof_pore_wall import pore_wall_candidates
                    choices = pore_wall_candidates(atoms, key, grid=grid, maximum=min(12, 3 * grid ** 3))
                candidate_options[key] = choices
                if not choices:
                    pending.append({'species': key, 'status': 'no_placement_in_bounded_grid', 'geometry_generated': False})
                    continue
                index = candidate_indices.get(key, 0)
                if index >= len(choices):
                    raise ValueError(f'{key} candidate index is outside the existing generated list.')
                pose = choices[index]
                resolved_indices[key] = index
                from .mof_geometry import guest_at
                guest = guest_at(atoms, key, pose['fractional_center'], pose['rotation_deg'])
                source = 'mof_geometry.pore_candidates (molecular framework-contact seed)'
                if pose.get('binding_mode') == 'pore_wall_physisorption':
                    source = 'mof_pore_wall.pore_wall_candidates (intact pore wall; geometric physisorption hypothesis)'

            else:
                fragment, source = _review_fragment(key, ref_dir)
                choices = []
                for ijk in np.ndindex(grid, grid, grid):
                    center = (np.asarray(ijk) + .5) / grid
                    guest = fragment.copy()
                    guest.set_constraint([])
                    guest.positions -= guest.get_center_of_mass()
                    guest.positions += center @ atoms.cell.array
                    guest.set_cell(atoms.cell)
                    guest.pbc = atoms.pbc
                    gate = placement_gate(atoms, guest)
                    if gate['passed']:
                        choices.append((gate['minimum_guard_margin_A'], center.tolist(), guest.copy()))
                if not choices:
                    pending.append({'species': key, 'status': 'no_placement_in_bounded_grid', 'geometry_generated': False})
                    continue
                _, center, guest = max(choices, key=lambda x: x[0])
                pose = {'fractional_center': center, 'rotation_deg': [0,0,0]}
            combined = atoms.copy()
            combined.extend(guest)
            candidate = CaptureCandidate(f"{plan['evaluation_id'][:12]}.{key}", combined, key, plan['evaluation_id'],
                origins=['input_structure']*len(atoms)+[key]*len(guest), additions={key:1},
                metadata={'species_id': key, 'placement': pose, 'calculation_capability': row['status'],
                          'binding_status':'unbound_fragment_proposal' if SPECIES[key].phase=='bound' else 'molecular_insertion_proposal',
                          'site_assignment':None, 'quantitative_bound_state_ready':False,
                          'molecular_fragment_indices': list(range(len(atoms),len(combined)))})
            if key in {'CO2', 'H2O'}:
                candidate.metadata.update(mof_grid=grid, mof_candidate_index=resolved_indices[key],
                                          mof_candidate_count=len(candidate_options[key]),
                    framework_contact=pose.get("framework_contact"),
                    **{name: pose[name] for name in MOF_POSE_METADATA_KEYS if name in pose},
                    binding_status=('pore_wall_physisorption_seed' if pose.get('binding_mode') ==
                        'pore_wall_physisorption' else 'molecular_framework_contact_seed'))
            states.append({'candidate': candidate, 'species': key,
                           'status':'unbound_fragment_proposal' if SPECIES[key].phase=='bound' else row['status'], 'source': source})
        except (ValueError, FileNotFoundError) as error:
            pending.append({'species': key, 'status': 'input_or_template_review_required', 'reason': str(error), 'geometry_generated': False})
    bundle = {'plan': plan, 'states': states, 'pending': pending}
    if context.material == 'mof':
        from .mof_geometry import MOF_PLACEMENT_RECIPE
        bundle.update(mof_placement_recipe=MOF_PLACEMENT_RECIPE, mof_grid=grid, mof_candidate_options=candidate_options,
                      mof_candidate_indices=resolved_indices)
    return bundle


def review_archive(bundle):
    stream = BytesIO()
    manifest = {'plan': bundle['plan'], 'pending': bundle['pending'], 'states': [],
                'mof_hydration': bundle.get('mof_hydration')}
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as z:
        for row in bundle['states']:
            c = row['candidate']
            text = StringIO()
            import copy
            portable=Atoms(numbers=c.atoms.numbers,positions=c.atoms.positions,cell=c.atoms.cell,pbc=c.atoms.pbc)
            portable.set_constraint(copy.deepcopy(c.atoms.constraints))
            portable.info.update({k:c.atoms.info[k] for k in ['charge','spin'] if k in c.atoms.info})
            write(text, portable, format='extxyz')
            z.writestr('structures/'+c.candidate_id+'.extxyz', text.getvalue())
            manifest['states'].append({'candidate': c.as_dict(), **{k:v for k,v in row.items() if k!='candidate'}})
        z.writestr('evaluation_handoff.json', json.dumps(manifest, indent=2, ensure_ascii=False, default=lambda v:v.tolist()))
    return stream.getvalue()


def run_mof_supported(bundle, settings, output_root, *, calculator_factory=None, progress=None):
    """Execute only authorized neutral substates, preserving other criteria."""
    plan = bundle['plan']
    if plan['context']['material'] != 'mof':
        raise ValueError('Use the existing surface capture engine for metal/oxide')
    if plan['context'].get('environment_regime') in {'acid', 'basic'}:
        raise ValueError('Acid/Basic MOF states are geometry proposals; a validated charge-compensated method is required before quantitative evaluation.')
    if bundle.get('mof_hydration'):
        if capability('mof', plan['context']['representation'], 'CO2')['status'] != 'supported_neutral_calculation':
            raise ValueError('Hydration pairs require the supported neutral molecular MOF path.')
        from .mof_hydration import run_hydration
        outcomes = run_hydration(bundle, settings, output_root,
                                 calculator_factory=calculator_factory, progress=progress)
        report = unified_report(plan, outcomes)
        report['mof_hydration'] = bundle['mof_hydration']
        report['mof_hydration_pending'] = [r for r in bundle['pending'] if r.get('hydration_pair')]
        if report['mof_hydration_pending']:
            for row in report['state_results']:
                if row['species'] == 'CO2':
                    row['status'] = 'partially_computed_or_unqualified'
            if 'CO2' not in report['missing_or_unvalidated_states']:
                report['missing_or_unvalidated_states'].append('CO2')
        report['all_hydration_conditions_computed'] = (
            not report['mof_hydration_pending']
            and all(r['status'] == 'computed_neutral_substudy' for r in outcomes))
        return report
    outcomes = []
    identities = []
    for row in bundle['states']:
        key = row['species']
        current=capability(plan['context']['material'],plan['context']['representation'],key)
        if row['status'] != 'supported_neutral_calculation' or key not in {'CO2','H2O'} or current['status']!='supported_neutral_calculation':
            continue
        c = row['candidate']
        n = c.metadata['molecular_fragment_indices'][0]
        host = c.atoms[:n]
        pose = c.metadata['placement']
        run, created = mof_odac.prepare_run(host, [{'species':key,'fractional_center':pose['fractional_center'],
            'rotation':pose['rotation_deg'],
            **{name:pose[name] for name in MOF_POSE_METADATA_KEYS if name in pose},
            **({'generator_sha256':pose['generator_sha256']} if pose.get('generator_sha256') else {})}], output_root, settings,
            source_label='SAGE unified capture evaluation '+plan['evaluation_id']+' '+key)
        if progress:
            progress(key, run)
        try:
            summary = mof_odac.run_prepared(run, calculator_factory=calculator_factory)
        except RuntimeError as error:
            # A transformed/unconverged state remains stability-review evidence;
            # it is not assigned an adsorption score or silently discarded.
            observations=[]
            for name in ['host','gas_guest_0_'+key,'complex']:
                path=run/name/'result.json'
                if path.is_file():
                    r=mof_odac.load(path)
                    observations.append({'state':name,'qualified':r['qualified'],'converged':r['converged'],
                                         'QC':r['qc'],'fmax_raw_eV_A':r['fmax_raw_eV_A']})
            outcomes.append({'species':key,'status':'unqualified_or_failed_substudy','d_E':None,
                             'run':str(run),'reason':str(error),'geometry_observations':observations})
            continue
        identities.append(summary['identity'])
        reaction = mof_capture_reaction(run, summary, settings, key)
        complex_record = mof_odac.load(run/'complex/result.json')
        outcomes.append({**mof_endpoint_report(run, summary, settings, key),
            'species':key, 'status':'computed_neutral_substudy', 'run':str(run),
            'd_E':reaction['delta_E_proxy_eV'], 'reaction':reaction, 'cycle':summary['cycle'],
            'calculation_identity':summary['identity'], 'target_KOH_condition_established':False,
            'geometry_observations':[{'state':'complex', 'QC':complex_record['qc'],
                    'fixed_atoms':complex_record['geometry']['fixed'],
                    'fmax_raw_eV_A':complex_record['fmax_raw_eV_A']}]})
    if identities and any(i != identities[0] for i in identities):
        raise ValueError('Mixed task/checkpoint/settings cannot be combined in one evaluation')
    return unified_report(plan, outcomes)


def mof_endpoint_report(run, summary, settings, species=None):
    """Verified final geometry and adsorption contact, independent of energy validity."""
    manifest = mof_odac.verify_manifest(run)
    records = mof_odac.verified_completed_records(run, manifest, settings, summary['identity'])
    record = records['complex']
    all_contacts = record['qc'].get('framework_contacts', {})
    scope = manifest.get('geometry_scope', {'geometry': 'periodic_pore'})
    from copy import deepcopy
    final_geometry = deepcopy(record['geometry'])
    if scope.get('geometry') == 'layered_surface':
        from .mof_geometry import framework_contact
        final_geometry['geometry_scope'] = deepcopy(scope)
        final = mof_odac.unpack(final_geometry)
        host = final[:len(manifest['host']['numbers'])]
        all_contacts = {name: framework_contact(host, final[indices])
                        for name, indices in manifest['groups'].items()}
    chosen = {name: report for name, report in all_contacts.items()
              if species is None or name.endswith('_'+species)}
    retained = all(row.get('contact_valid', False) for row in chosen.values()) if chosen else False
    requested = {f"guest_{index}_{item['species']}": {name:item.get(name) for name in
        ('binding_mode','host_anchor_index','molecular_anchor_index')}
        for index,item in enumerate(manifest['placements']) if species is None or item['species']==species}
    mode_retained = {name: bool(chosen.get(name, {}).get('contact_valid')
        and (not mode.get('binding_mode') or mode['binding_mode']==chosen[name].get('binding_mode'))
        and (mode.get('host_anchor_index') is None or mode['host_anchor_index']==chosen[name].get('host_atom'))
        and (mode.get('molecular_anchor_index') is None or mode['molecular_anchor_index']==chosen[name].get('guest_atom')))
        for name,mode in requested.items()}
    wall_contacts = {}
    for index, placement in enumerate(manifest['placements']):
        if placement.get('binding_mode') != 'pore_wall_physisorption':
            continue
        from .mof_pore_wall import wall_proximity
        final = mof_odac.unpack(final_geometry)
        name = f"guest_{index}_{placement['species']}"
        if species is None or placement['species'] == species:
            wall_contacts[name] = wall_proximity(final[:len(manifest['host']['numbers'])],
                                                final[manifest['groups'][name]])
    if wall_contacts:
        retained = all(row['near_pore_wall'] for row in wall_contacts.values())
        mode_retained.update({name: row['near_pore_wall'] for name, row in wall_contacts.items()})
    return {'pore_wall_proximity': wall_contacts,
            'chemical_binding_claimed': False if wall_contacts else None,
            'pore_wall_status': ('near_wall' if retained else 'wall_contact_lost') if wall_contacts else None,
            'final_geometry': final_geometry, 'framework_host_n': len(manifest['host']['numbers']),
            'geometry_scope': scope,
            'guest_groups': manifest['groups'], 'framework_contacts': all_contacts,
            'requested_binding_modes': requested, 'requested_binding_mode_retained': mode_retained,
            'adsorption_contact_retained': retained,
            'adsorption_status': 'contact_retained' if retained else 'desorbed_or_binding_mode_unresolved',
            'all_guest_contacts_retained': (all(row.get('contact_valid', False) for row in all_contacts.values())
                if scope.get('geometry') == 'layered_surface' else record['qc'].get('adsorption_contact_retained')),
            'energy_cycle_validity_separate_from_adsorption_contact': True}


def mof_capture_reaction(run, summary, settings, species):
    """Thin adapter to the existing balanced SAGE Capture evaluator.

    The MOF engine verifies task/checkpoint/cell/constraints, independent gas
    references and frozen-fragment closure first. No new adsorption formula is
    introduced here; the shared evaluator must reproduce that verified cycle.
    """
    manifest = mof_odac.verify_manifest(run)
    records = mof_odac.verified_completed_records(run, manifest, settings, summary['identity'])
    host = CaptureCandidate('host', mof_odac.unpack(records['host']['geometry']), 'base', 'host')
    bound = CaptureCandidate('complex', mof_odac.unpack(records['complex']['geometry']), species, 'host',
                             parent_id='host', additions={species:1.0})
    reaction = CaptureReaction('formation:complex', {'complex':1.0,'host':-1.0,species:-1.0},
                               'capture' if species=='CO2' else 'surface_state_formation', 'complex',
                               'Independent neutral host + '+species+'(g) -> host-guest')
    validate_reaction(reaction, [host,bound])
    shared_records = {name:{**record,'geometry_valid':record['qc']['qualified']}
                      for name,record in records.items() if name in {'host','complex'}}
    gas = records['gas_guest_0_'+species]
    row = evaluate_reactions([reaction], shared_records, {species:gas['energy_eV']})[0]
    if not row['available'] or not np.isclose(row['delta_E_proxy_eV'],summary['cycle']['DeltaE_independent_eV'],atol=1e-8,rtol=0):
        raise ValueError('Shared SAGE reaction energy disagrees with verified MOF independent-reference cycle')
    return row


def reaction_display_rows(reactions, *, species='', identity=None):
    """Preserve existing reaction rows; d_E is only their electronic-energy alias."""
    return [{**r, 'species':species, 'd_E':r.get('delta_E_proxy_eV') if r.get('available') and r.get('energy_kind')=='electronic' else None,
             'energy_unit':'eV', 'calculation_identity':identity,
             'd_E_basis':'sum(stoichiometry * existing SAGE state/reservoir energies); products positive'} for r in reactions]


def evaluation_csv(report):
    """Use SAGE's existing UTF-8 BOM/nested-field CSV writer, without rounding."""
    import tempfile
    from .capture_engine import _write_csv
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'capture_reactions.csv'
        # Keep the existing writer, padding heterogeneous dry/wet provenance
        # columns so every verified reference field survives the CSV.
        rows = report['reaction_rows']
        columns = list(dict.fromkeys(k for row in rows for k in row))
        _write_csv(path, [{k: row.get(k) for k in columns} for row in rows])
        return path.read_bytes()


def unified_report(plan, outcomes):
    # Multiple molecular water arrangements are separate observations. Never
    # silently replace one with the last run or invent an aggregate score.
    lookup = {}
    for outcome in outcomes:
        lookup.setdefault(outcome['species'], []).append(outcome)
    rows = []
    for criterion in plan['criteria']:
        group = lookup.get(criterion['key'], [])
        evaluated = [r for outcome in group if outcome.get('reaction')
                     for r in reaction_display_rows([outcome['reaction']], species=criterion['key'],
                                                     identity=outcome.get('calculation_identity'))]
        if len(group) == 1:
            row = group[0]
            status, value, detail = row['status'], row.get('d_E'), row
            identity = row.get('calculation_identity')
        elif group:
            status = ('computed_neutral_substudy' if all(r['status'] == 'computed_neutral_substudy' for r in group)
                      else 'partially_computed_or_unqualified')
            value, identity = None, group[0].get('calculation_identity')
            detail = {'substudies': group, 'aggregate_energy': None,
                      'comparison': 'separate explicit molecular configurations; no RH/uptake ranking'}
        else:
            status, value, identity = criterion['status'], None, None
            detail = {'reason': criterion['reason']}
        rows.append({'species': criterion['key'], 'label': criterion['label'], 'phase': criterion['phase'],
                     'formal_charge': criterion['formal_charge'], 'required_status': criterion['status'],
                     'status': status, 'd_E': value, 'evaluated_reactions': evaluated,
                     'calculation_identity': identity, 'detail': detail})
    reaction_rows = [r for outcome in outcomes if outcome.get('reaction')
                     for r in reaction_display_rows([outcome['reaction']], species=outcome['species'],
                                                     identity=outcome.get('calculation_identity'))]
    return {'schema': 1, 'evaluation_id': plan['evaluation_id'], 'context': plan['context'], 'state_results': rows,
            'reaction_rows': reaction_rows,
            'environment_scope': plan.get('environment_scope', {
                'regime': plan['context'].get('environment_regime'),
                'pH_equilibrium_modeled': False, 'electrolyte_concentration_modeled': False}),
            'stability_gate': plan['stability_gate'], 'mechanism_requirements': plan['mechanism_requirements'],
            'target_condition_ranking_allowed': False, 'aggregate_capture_score': None,
            'missing_or_unvalidated_states': [r['species'] for r in rows if r['status'] != 'computed_neutral_substudy']}


def surface_report(plan, result):
    """Adapt existing neutral surface calculations without claiming KOH proof."""
    report = unified_report(plan, [])
    report.update({'surface_state_results':result.get('state_rows',[]), 'surface_capture_summary':result.get('capture_summary',[]),
                   'surface_interface_comparison':result.get('interface_comparison',[]),
                   'surface_reactions':result.get('reactions',[]), 'calculation_identity':result.get('calculation_identity'),
                   'legacy_surface_proxy':True})
    report['reaction_rows']=reaction_display_rows(result.get('reactions',[]),identity=result.get('calculation_identity'))
    kinds = {'CO2':{'co2_ads','carbonate_seed','bicarbonate_seed','carbonic_acid_seed'}, 'H2O':{'water_ads','water_dissociated'},
             'OH_bound':{'oh_ads','protonated_surface'}, 'H_bound':{'surface_h'}}
    interface = {r['candidate_id']: r for r in result.get('interface_comparison', [])}
    hydrogen = {r['candidate_id']: r for r in result.get('hydrogen_summary', [])}
    def qualified(state):
        good = bool(state.get('converged') and state.get('geometry_valid'))
        good = good and state.get('reactive_water_environment_accepted') is not False
        if state.get('environment_id'):
            if state.get('kind') in kinds['CO2']:
                good = good and bool(interface.get(state['candidate_id'], {}).get('available'))
            elif state.get('kind') == 'surface_h':
                good = good and bool(hydrogen.get(state['candidate_id'], {}).get('available'))
            else:
                good = good and state.get('environment_retained') is True
        return good
    for row in report['state_results']:
        matched = [s for s in result.get('state_rows',[]) if
            s.get('kind') in kinds.get(row['species'],set()) or
            (s.get('kind') in {'interface_background','base','protonated_surface'} and s.get('environment_id') and
             (row['species']=='H2O' and (s.get('water_count') or 0)>0 or
              row['species']=='OH_bound' and (s.get('surface_oh_count') or 0)>0))]
        if matched:
            row['status'] = 'computed_legacy_neutral_proxy' if any(qualified(s) for s in matched) else 'unqualified_or_uncomputed'
            row['detail'] = {'matched_states':matched, 'comparison':'use same-parent/site balanced reaction rows; no aggregate energy'}
            row['calculation_identity'] = result.get('calculation_identity')
            state_ids={s['candidate_id']for s in matched if qualified(s)}
            row['evaluated_reactions']=[r for r in report['reaction_rows'] if r.get('candidate_id')in state_ids
                and r.get('role')in {'capture','surface_state_formation','hydrogen_adsorption'}]
            values=[r['d_E']for r in row['evaluated_reactions'] if r['d_E']is not None]
            row['d_E']=values[0]if len(values)==1 else None
    report['missing_or_unvalidated_states'] = [r['species'] for r in report['state_results']
        if r['status'] not in {'computed_neutral_substudy','computed_legacy_neutral_proxy'}]
    return report
