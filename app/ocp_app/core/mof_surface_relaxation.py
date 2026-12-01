"""Optional bare-surface relaxation using the existing sealed ODAC host job.

This is neutral fixed-cell structural preparation. It does not validate the
accuracy of the potential for an external MOF surface or assign adsorption.
"""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import mof_odac as engine
from .mof_geometry import clean_copy, validate_host
from .mof_preparation import PREPARATION_KEY, preparation_fingerprint


def relax_prepared_surface(atoms, settings, output_root, *, calculator_factory=None):
    """Return a converged copy, preserving the uploaded source preparation link.

    Repeated requests resume a durable host job or verify its sealed result.
    Unconverged or chemically changed endpoints never replace the UI structure.
    """
    settings.validate()
    validate_host(atoms)
    preparation = deepcopy(atoms.info.get(PREPARATION_KEY, {}))
    if preparation.get('route') != 'layered_surface' or not preparation.get('chemical_cut_verified'):
        raise ValueError('Prepare a chemically preserved layered MOF surface first.')
    initial = clean_copy(atoms)
    checksum = engine.sha(settings.checkpoint)
    code_paths = [Path(engine.__file__), Path(__file__),
                  Path(__file__).with_name('mof_geometry.py'),
                  Path(__file__).with_name('mof_preparation.py'),
                  Path(__file__).with_name('mof_surface.py')]
    plan = {'schema': engine.SCHEMA, 'workflow': 'bare_layered_surface_relaxation',
        'host': engine.pack(initial), 'preparation': preparation,
        'settings': asdict(settings), 'checkpoint_sha256': checksum,
        'code_sha256': {path.name: engine.sha(path) for path in code_paths},
        'scope': 'neutral fixed-cell bare MOF surface; geometric preparation only'}
    request = engine.digest(plan)
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = output / ('mof_surface_' + request[:24])
    with engine.file_lock(output / '.registry.lock'):
        if not run.exists():
            run.mkdir()
            engine.save(run / 'manifest.json', {**plan, 'request_hash': request, 'UTC': engine.now()})
            engine.save(run / 'status.json', {'phase': 'prepared', 'UTC': engine.now()})
    with engine.file_lock(run / '.run.lock'):
        persisted = engine.verify_manifest(run)
        if persisted['request_hash'] != request:
            raise ValueError('Bare-surface preparation differs from the persisted run.')
        identity_path = run / 'actual_model_identity.json'
        identity = engine.load(identity_path) if identity_path.is_file() else None
        result_path = run / 'host/result.json'
        if result_path.with_suffix('.integrity.json').is_file():
            if identity is None:
                raise ValueError('Bare-surface model identity is missing; saved calculation preserved.')
            final, record = engine.verified_result(run, 'host', initial, len(initial), {}, settings, identity)
        else:
            lock = Path(settings.gpu_lock) if settings.device == 'cuda' else run / '.cpu.lock'
            with engine.file_lock(lock):
                try:
                    calc = (calculator_factory or engine.create_calculator)(settings, checksum)
                    actual = engine.identity_of(calc, checksum)
                    if identity is not None and actual != identity:
                        raise ValueError('Actual model identity changed; prior surface run preserved.')
                    if identity is None:
                        engine.save(identity_path, actual)
                    identity = actual
                    final, record = engine._job(run, 'host', initial, len(initial), {}, calc, identity, settings)
                except Exception as error:
                    engine.save(run / 'status.json', {'phase': 'paused' if isinstance(error, engine.Paused) else 'failed',
                        'reason': str(error), 'UTC': engine.now()})
                    raise
        if not record['qualified'] or not record['converged']:
            engine.save(run / 'status.json', {'phase': 'unqualified', 'UTC': engine.now()})
            raise RuntimeError('Bare MOF surface did not reach a converged, intact endpoint. ' + str(run))
        if not (np.array_equal(final.numbers, atoms.numbers) and np.array_equal(final.cell, atoms.cell)
                and np.array_equal(final.pbc, atoms.pbc)):
            raise ValueError('Bare-surface relaxation changed the atom/cell contract.')
        updated = atoms.copy()
        updated.set_positions(final.positions, apply_constraint=False)
        updated.calc = None
        report = {'status': 'converged', 'converged': True, 'qualified': True, 'run': str(run),
            'request_hash': request, 'energy_eV': record['energy_eV'],
            'fmax_mobile_eV_A': record['fmax_mobile_eV_A'], 'steps': record['steps'],
            'model_identity': record['identity'],
            'source_fingerprint': preparation['source_fingerprint'],
            'input_prepared_fingerprint': preparation['prepared_fingerprint'],
            'scope': plan['scope'], 'model_surface_accuracy_validated': False}
        preparation['bare_relaxation'] = deepcopy(report)
        preparation['prepared_fingerprint'] = preparation_fingerprint(updated)
        report['prepared_fingerprint'] = preparation['prepared_fingerprint']
        preparation['bare_relaxation'] = deepcopy(report)
        updated.info[PREPARATION_KEY] = preparation
        validate_host(updated)
        engine.save(run / 'surface_preparation_report.json', report)
        engine.save(run / 'status.json', {'phase': 'completed', 'UTC': engine.now()})
        return updated, report
