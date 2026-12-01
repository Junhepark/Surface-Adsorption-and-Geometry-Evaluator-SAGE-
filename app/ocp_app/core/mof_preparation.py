"""Non-destructive MOF preparation within SAGE's shared structure sequence.

Periodic pore hosts keep their native ligands, hydroxyls, charge compensation,
and boundary conditions. External surfaces are review/handoff structures: this
module never guesses a termination or relabels them as bulk ODAC inputs.
"""
from __future__ import annotations

import hashlib
import json
from math import prod

import numpy as np


PREPARATION_SCHEMA = 1
PREPARATION_KEY = 'mof_preparation'
ROUTES = {'periodic_pore', 'layered_surface', 'external_surface'}


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported structure metadata type: {type(value).__name__}')


def preparation_fingerprint(atoms):
    """Identify physical input, including atom order, positions and constraints.

    Preparation annotations are deliberately excluded to avoid a recursive
    fingerprint; calculator charge/spin inputs and CIF occupancy are retained.
    """
    payload = {
        'numbers': atoms.numbers.tolist(), 'positions': atoms.positions.tolist(),
        'cell': atoms.cell.array.tolist(), 'pbc': atoms.pbc.tolist(),
        'constraints': [c.todict() for c in atoms.constraints],
        'initial_charges': atoms.get_initial_charges().tolist(),
        'initial_magmoms': atoms.get_initial_magnetic_moments().tolist(),
        'metadata': {key: atoms.info[key] for key in (
            'charge', 'spin', 'total_charge', 'net_charge', 'multiplicity',
            'spin_multiplicity', 'occupancy') if key in atoms.info},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False,
                                     default=_json_value).encode()).hexdigest()


def _validate_input(atoms):
    if (not len(atoms) or not np.isfinite(atoms.positions).all()
            or not np.isfinite(atoms.cell.array).all()
            or abs(float(atoms.cell.volume)) < 1e-6):
        raise ValueError('MOF preparation requires finite atoms and a nonsingular cell.')
    occupancy = atoms.info.get('occupancy', {})
    try:
        valid_occupancy = (isinstance(occupancy, dict) and all(
            isinstance(row, dict) and len(row) == 1 and all(
                np.isfinite(float(value)) and abs(float(value) - 1.) <= 1e-8
                for value in row.values()) for row in occupancy.values()))
    except (ValueError, TypeError):
        valid_occupancy = False
    if not valid_occupancy:
        raise ValueError('Resolve partial or disordered CIF occupancy before preparation.')
    preparation_fingerprint(atoms)


def require_periodic_capture_input(atoms):
    """Guard periodic calculator inputs without confusing pore and slab routes.

    Legacy inputs without a preparation record remain supported. A prepared
    external surface cannot enter the pore runner even if its CIF uses PBC-z.
    """
    record = atoms.info.get(PREPARATION_KEY)
    if record is None:
        return
    if (not isinstance(record, dict) or record.get('schema') != PREPARATION_SCHEMA
            or record.get('route') not in {'periodic_pore', 'layered_surface'}):
        raise ValueError('MOF external surfaces are review/handoff only; the periodic pore ODAC runner cannot evaluate them.')
    if record.get('route') == 'layered_surface' and (
            not record.get('chemical_cut_verified') or not record.get('surface_capture_allowed')
            or record.get('pore_capture_allowed') is not False
            or record.get('geometry') != 'layered_surface'):
        raise ValueError('MOF layered surfaces require a verified whole-sheet preparation record.')
    if (not np.all(atoms.pbc) or record.get('prepared_fingerprint') != preparation_fingerprint(atoms)):
        raise ValueError('Prepared MOF geometry or boundary conditions changed; repeat structure preparation and review.')
    if record.get('route') == 'layered_surface':
        from .mof_surface import validate_layered_surface_record
        validate_layered_surface_record(atoms, record)


def prepare_mof_structure(atoms, *, repeat=(1, 1, 1), route='periodic_pore',
                          termination_reviewed=False, termination_note='', max_atoms=10000,
                          vacuum_A=20., flip=False, layer_count=None):
    """Return a prepared copy and provenance, without deleting native atoms.

    The layered-surface route preserves every native sheet and atom. Periodic
    pore hosts support native-cell repetition. Generic metal/oxide cutters
    cannot establish chemically valid ligand terminations.
    """
    _validate_input(atoms)
    if route not in ROUTES:
        raise ValueError('Unknown MOF preparation route.')
    repeat = tuple(repeat)
    if (len(repeat) != 3 or any(type(n) is not int or not 1 <= n <= 4 for n in repeat)):
        raise ValueError('MOF repeats must be three integers from 1 to 4.')
    if type(max_atoms) is not int or max_atoms < 1:
        raise ValueError('MOF atom budget must be a positive integer.')
    if route == 'layered_surface':
        if repeat != (1, 1, 1):
            raise ValueError('Layered MOF preparation preserves all native layers and the native in-plane cell; supercell repeats are not applied.')
        from .mof_surface import prepare_layered_mof
        return prepare_layered_mof(atoms, vacuum_A=vacuum_A, flip=flip,
                                  layer_count=layer_count, max_atoms=max_atoms)
    expected_n = len(atoms) * prod(repeat)
    if expected_n > max(max_atoms, len(atoms)):
        raise ValueError(f'This supercell would contain {expected_n} atoms; reduce repeats before preparation.')
    source_fingerprint = preparation_fingerprint(atoms)
    if route == 'periodic_pore':
        from .mof_geometry import validate_host
        validate_host(atoms)
    elif repeat != (1, 1, 1):
        raise ValueError('External-surface handoff preserves the uploaded CIF; prepare its cell explicitly before upload.')
    prepared = atoms.copy() if repeat == (1, 1, 1) else atoms.repeat(repeat)
    if len(prepared) != expected_n or not np.array_equal(prepared.pbc, atoms.pbc):
        raise ValueError('Native repetition changed the atom count or boundary conditions unexpectedly.')
    record = {
        'schema': PREPARATION_SCHEMA, 'route': route, 'repeat': list(repeat),
        'source_fingerprint': source_fingerprint,
        'prepared_fingerprint': preparation_fingerprint(prepared),
        'source_atoms': len(atoms), 'prepared_atoms': len(prepared),
        'native_atoms_removed': 0, 'native_ligands_and_OH_preserved': True,
        'automatic_termination': False,
        'termination_reviewed_by_user': bool(termination_reviewed),
        'termination_note': str(termination_note).strip(),
        'periodic_capture_allowed': route == 'periodic_pore',
        'scope': ('periodic pore host; no slab/vacuum conversion' if route == 'periodic_pore'
                  else 'uploaded external surface; termination and method review/handoff only'),
    }
    prepared.info[PREPARATION_KEY] = record
    if route == 'periodic_pore':
        require_periodic_capture_input(prepared)
    return prepared, record


def inspect_layered_mof(atoms):
    """Inspect whole-sheet surface support without changing the input."""
    from .mof_surface import inspect_layered_mof as inspect
    return inspect(atoms)


def generate_mof_external_surfaces(atoms, *, miller=(0, 0, 1), min_slab_size=12.,
                                   min_vacuum_size=20., max_candidates=4, max_atoms=10000):
    """Reuse SAGE's existing cutter for explicit, unqualified MOF surface proposals.

    Cleavage may sever ligands or coordination bonds. No candidate is chemically
    ranked, capped, or admitted to the periodic pore ODAC runner. Constraint
    mapping through a changed slab basis is not guessed.
    """
    _validate_input(atoms)
    from .mof_geometry import validate_host
    validate_host(atoms)
    if atoms.constraints:
        raise ValueError('Automatic MOF cleavage cannot safely remap fixed-atom constraints. Use an unconstrained bulk input or upload a reviewed external-surface CIF.')
    miller = tuple(miller)
    if (len(miller) != 3 or any(type(i) is not int or not -3 <= i <= 3 for i in miller)
            or miller == (0, 0, 0)):
        raise ValueError('Select three integer Miller indices from -3 to 3, excluding (0, 0, 0).')
    if (not np.isfinite(min_slab_size) or not 3 <= min_slab_size <= 100
            or not np.isfinite(min_vacuum_size) or not 5 <= min_vacuum_size <= 80
            or type(max_candidates) is not int or not 1 <= max_candidates <= 6
            or type(max_atoms) is not int or max_atoms < 1):
        raise ValueError('Invalid bounded MOF surface-cut settings.')
    source_key = preparation_fingerprint(atoms)
    # Use the same Miller-cut generator as the common SAGE slab sequence.
    # Its generic center_slab heuristic assumes a nearby neighbor for the
    # first atom, which can fail on open/fragmented MOF terminations. Geometric
    # ASE centering avoids that chemical assumption and leaves the cell fixed.
    from . import slabify
    from pymatgen.io.ase import AseAtomsAdaptor
    if not slabify.HAS_SLABIFY:
        raise RuntimeError('The existing surface-cut dependency is unavailable.')
    try:
        generator = slabify.SlabGenerator(
            initial_structure=AseAtomsAdaptor.get_structure(atoms.copy()),
            miller_index=miller, min_slab_size=float(min_slab_size),
            min_vacuum_size=float(min_vacuum_size), center_slab=False,
            in_unit_planes=False, primitive=False, reorient_lattice=True)
        raw = generator.get_slabs(symmetrize=False)[:max_candidates]
        surfaces = []
        for slab in raw:
            surface = AseAtomsAdaptor.get_atoms(slab)
            surface.center(axis=2)
            surfaces.append(surface)
    except (ValueError, IndexError, RuntimeError) as error:
        raise ValueError('This MOF could not be cleaved with the selected settings; preserve the pore host or upload a reviewed external-surface CIF. ' + str(error)) from error
    if preparation_fingerprint(atoms) != source_key:
        raise ValueError('Surface cutter changed the source MOF input.')
    result = []
    for index, surface in enumerate(surfaces):
        _validate_input(surface)
        if len(surface) > max_atoms:
            continue
        record = {
            'operation': 'cleave_from_bulk', 'source_fingerprint': source_key,
            'candidate_fingerprint': preparation_fingerprint(surface), 'candidate_index': index,
            'miller': list(miller), 'min_slab_size_A': float(min_slab_size),
            'min_vacuum_size_A': float(min_vacuum_size),
            'cutter': 'slabify.SlabGenerator',
            'centering': 'ASE geometric center(axis=2); fixed cell',
            'primitive_reduction': False,
            'chemical_termination_established': False,
            'ligand_connectivity_preserved': None,
        }
        result.append({'atoms': surface.copy(), 'record': record})
    if not result:
        raise ValueError('No external surface was produced within the atom budget; preserve the bulk host or upload a reviewed external-surface CIF.')
    return result


def prepare_mof_external_surface(source, surface, cut_record, *, termination_reviewed=False,
                                 termination_note=''):
    """Select a generated cut without losing its original MOF provenance."""
    _validate_input(source)
    if (not isinstance(cut_record, dict) or cut_record.get('operation') != 'cleave_from_bulk'
            or cut_record.get('source_fingerprint') != preparation_fingerprint(source)
            or cut_record.get('candidate_fingerprint') != preparation_fingerprint(surface)):
        raise ValueError('The surface proposal no longer matches its source or geometry; generate it again.')
    prepared, record = prepare_mof_structure(surface, route='external_surface',
        termination_reviewed=termination_reviewed, termination_note=termination_note)
    record.update(source_fingerprint=preparation_fingerprint(source), source_atoms=len(source),
                  native_atoms_removed=None, native_ligands_and_OH_preserved=None,
                  cut=dict(cut_record), chemical_termination_established=False)
    prepared.info[PREPARATION_KEY] = record
    return prepared, record
