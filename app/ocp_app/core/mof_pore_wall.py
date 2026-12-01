"""Bounded, rigid neutral-molecule seeds near an intact periodic pore wall.

Fallback only: canonical chemical-anchor candidates always take precedence.
No host atom, ligand, bond, cell, or steric guard is changed.
"""
from hashlib import sha256
from itertools import product
from pathlib import Path
import numpy as np
from ase.geometry import find_mic
from .mof_geometry import guest_at, placement_gate, validate_host

PORE_WALL_RECIPE = 'intact_pore_wall_rigid_CO2_v1'


def wall_proximity(host, guest):
    """Geometric proximity only; this does not assert chemical bonding."""
    organic = [i for i, z in enumerate(host.numbers) if int(z) in (6, 7, 8)]
    if not organic:
        return {'near_pore_wall': False, 'reason': 'no_organic_wall_heavy_atoms'}
    vectors = (guest.positions[:, None] - host.positions[organic][None]).reshape(-1, 3)
    _, distances = find_mic(vectors, host.cell, pbc=host.pbc)
    distances = distances.reshape(len(guest), len(organic))
    gi, oi = np.unravel_index(int(np.argmin(distances)), distances.shape)
    distance = float(distances[gi, oi])
    return {'near_pore_wall': bool(3.0 <= distance <= 4.2),
            'nearest_organic_host_index': int(organic[oi]), 'guest_atom_index': int(gi),
            'nearest_organic_heavy_distance_A': distance,
            'interpretation': 'geometric pore-wall proximity; no chemical bond or affinity established'}


def pore_wall_candidates(host, species, grid=3, maximum=12):
    validate_host(host)
    if type(grid) is not int or grid not in range(2, 9) or maximum < 1:
        raise ValueError('Grid must be 2..8 and maximum positive.')
    if species != 'CO2' or not all(host.pbc):
        return []
    if host.info.get('mof_preparation', {}).get('route') == 'layered_surface':
        return []
    # Cartesian axes and face diagonals; CO2 stays linear and rigid.
    rotations = [(0., 0., 0.), (0., 90., 0.), (90., 0., 0.),
                 (0., 45., 0.), (45., 0., 0.), (90., 0., 45.)]
    rows = []
    # A finite multiresolution search, never arbitrary insertion at a clash.
    for size in sorted({max(4, grid), min(8, max(6, grid))}):
        for ijk in product(range(size), repeat=3):
            center = (np.asarray(ijk, float) + .5) / size
            for rotation in rotations:
                guest = guest_at(host, species, center, rotation)
                proximity = wall_proximity(host, guest)
                if not proximity['near_pore_wall']:
                    continue
                # Empty chemical-site list keeps the stricter base steric guards.
                gate = placement_gate(host, guest, sites=[])
                if not gate['passed']:
                    continue
                row = {**gate, **proximity,
                    'fractional_center': center.tolist(), 'rotation_deg': list(rotation),
                    'binding_mode': 'pore_wall_physisorption', 'site_kind': 'pore_wall',
                    'placement_recipe': PORE_WALL_RECIPE,
                    'generator_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
                    'search_grid': size, 'host_modified': False,
                    'selection_scope': 'geometric spatial coverage; no energy ranking',
                    'interpretation': 'intact periodic pore-wall physisorption hypothesis, not chemical binding'}
                rows.append(row)
        if rows:
            break
    if not rows:
        return []
    # Retain several wall regions before extra orientations at an existing center.
    centers, secondary = [], []
    for row in rows:
        p = np.asarray(row['fractional_center']) @ host.cell.array
        separated = all(float(find_mic(p - np.asarray(r['fractional_center']) @ host.cell.array,
            host.cell, pbc=host.pbc)[1]) >= 2.0 for r in centers)
        (centers if separated else secondary).append(row)
    selected = (centers + secondary)[:maximum]
    for index, row in enumerate(selected):
        row['representative_id'] = f'pore_wall_{index + 1}'
    return selected
