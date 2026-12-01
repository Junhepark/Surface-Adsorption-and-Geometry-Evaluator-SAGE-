"""Optimize generated coordinates without implying defect formation energies."""
from dataclasses import replace
import numpy as np
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.optimize import BFGS
from .environment import cluster_z_layers
from .validation import validate_engineered_structure
from ocp_app.core.structure_check import _radius
from ocp_app.core.uma_runtime import serialized_calculation, model_scope, get_uma_calculator


@serialized_calculation
def relax_engineered_candidate(candidate, calculator, *, steps=600, fmax=0.05, logfile=None):
    if candidate.validation.get('status') == 'reject':
        raise ValueError('Rejected geometries must be corrected before relaxation.')
    if int(steps) <= 0 or not np.isfinite(fmax) or fmax <= 0:
        raise ValueError('Relaxation needs a positive step budget and force tolerance.')
    initial = candidate.atoms.copy()
    atoms = initial.copy()
    fixed = set()
    remaining = []
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            fixed.update(int(i) for i in constraint.get_indices())
        else:
            remaining.append(constraint)
    # Pin the bottom parent plane; an added atom must remain free.
    parent_indices = [int(i) for i in candidate.atom_provenance.get('parent_to_child', {}).values() if i is not None]
    if not parent_indices:
        raise ValueError('A parent-to-child atom mapping is required for relaxation.')
    layers = cluster_z_layers(atoms[parent_indices])
    if len(layers) > 1:
        fixed.update(parent_indices[i] for i in layers[-1])
    atoms.set_constraint(remaining + [FixAtoms(indices=sorted(fixed))])
    atoms.calc = calculator
    before = float(atoms.get_potential_energy())
    optimizer = BFGS(atoms, logfile=logfile, maxstep=0.10)
    converged = bool(optimizer.run(fmax=float(fmax), steps=int(steps)))
    after = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    if not np.isfinite(forces).all() or not np.isfinite([before, after]).all():
        raise ValueError('The calculator returned nonfinite energies or forces.')
    if fixed and not np.allclose(atoms.positions[sorted(fixed)], initial.positions[sorted(fixed)], atol=1e-8):
        raise ValueError('Fixed parent atoms moved during relaxation.')
    _, displacements = find_mic(atoms.positions - initial.positions, atoms.cell,
                                pbc=(bool(atoms.pbc[0]), bool(atoms.pbc[1]), False))
    parent = initial[parent_indices]
    # Validation only uses the parent cell/PBC and adatom parent top position.
    modified = (candidate.atom_provenance['added_child_index'],) if candidate.recipe.operation == 'single_adatom' else candidate.recipe.target_indices
    validation = validate_engineered_structure(atoms, parent_atoms=parent,
                      operation=candidate.recipe.operation.replace('single_', ''),
                      modified_indices=modified,
                      allow_surface_incorporation=True,
                      effective_fraction=candidate.recipe.parameters.get('effective_fraction'))
    relaxation = {'converged': converged, 'steps': optimizer.nsteps, 'step_budget': int(steps),
                  'fmax_target_eV_A': float(fmax),
                  'max_force_eV_A': float(np.linalg.norm(forces,axis=1).max()),
                  'initial_energy_eV': before, 'final_energy_eV': after,
                  'energy_change_eV': after-before,
                  'energy_comparison': 'same candidate composition only; not formation energy',
                  'max_displacement_A': float(displacements.max()),
                  'fixed_atom_indices': sorted(fixed),
                  'model_identity': dict(getattr(calculator, 'sage_cache_identity', {}) or {}),
                  'kinetics_evaluated': False}
    if candidate.recipe.operation == 'single_adatom':
        idx = int(candidate.atom_provenance['added_child_index'])
        contacts = [j for j in parent_indices if atoms.get_distance(idx,j,mic=True) <=
                    1.35*(_radius(atoms[idx].symbol)+_radius(atoms[j].symbol))]
        relaxation.update(adatom_bound=bool(contacts), adatom_contact_indices=contacts,
                          adatom_displacement_A=float(displacements[idx]))
        if not contacts:
            validation['errors'].append('relaxed_adatom_unbound')
    if not converged:
        validation['warnings'].append('ML_relaxation_not_converged')
    validation['status'] = 'reject' if validation['errors'] else ('warn' if validation['warnings'] else 'pass')
    atoms.calc = None
    return replace(candidate, atoms=atoms, validation=validation, relaxation=relaxation,
                   initial_atoms=(candidate.initial_atoms or initial).copy())


def relax_candidate_with_model(candidate, profile, *, relax_mode='Normal', logfile=None):
    steps = {'Fast':300, 'Normal':600, 'Tight':900}[str(relax_mode)]
    with model_scope(profile):
        calculator = get_uma_calculator(profile.model, profile.task, 'auto')
        return relax_engineered_candidate(candidate, calculator, steps=steps, fmax=0.05, logfile=logfile)
