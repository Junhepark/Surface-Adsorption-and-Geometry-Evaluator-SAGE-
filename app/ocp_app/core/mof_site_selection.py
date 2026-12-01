"""Chemical representatives independent of CIF atom order and image wrapping.

The native periodic host is never cropped or translated.  Chemical/environment
groups precede a central representative and periodic spatial coverage.  Small
clearance differences are geometry gates, not an energetic site ranking.
"""
from collections import Counter, defaultdict
import json

import numpy as np
from ase.geometry import find_mic


ENVIRONMENT_DISTANCE_TOLERANCE_A = .12


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _signature(site):
    value = site.get('_chemical_signature', site.get('coordination_signature', {
        'kind': site.get('site_kind'), 'element': site.get('host_anchor_element'),
        'coordination_heavy': site.get('coordination_heavy')}))
    return json.dumps(_jsonable(value), sort_keys=True, separators=(',', ':'))


def _fractional_key(host, site, axes):
    fractional = np.asarray(host.positions[site['host_anchor_index']]) @ np.linalg.inv(host.cell.array)
    # Quantization removes roundoff when one atom has been moved by an exact
    # lattice image.  A boundary coordinate is represented by zero, never one.
    fractional = np.round(fractional, 9)
    for axis in axes:
        fractional[axis] %= 1.
        if abs(fractional[axis] - 1.) < 1e-8 or abs(fractional[axis]) < 1e-8:
            fractional[axis] = 0.
    return tuple(float(value) for value in fractional)


def _position_key(host, site, axes):
    return (_fractional_key(host, site, axes), _signature(site), str(site.get('site_kind', '')))


def _periodic_distance(host, left, right, axes):
    delta = np.asarray(left, float) - np.asarray(right, float)
    delta[[axis for axis in range(3) if axis not in axes]] = 0.
    _, distance = find_mic(delta @ host.cell.array, host.cell, pbc=[axis in axes for axis in range(3)])
    return float(distance)


def _shell_difference(left, right):
    a = np.asarray(left.get('coordination_distances_A', []), float)
    b = np.asarray(right.get('coordination_distances_A', []), float)
    if a.shape != b.shape:
        return float('inf')
    return float(np.max(np.abs(a - b))) if a.size else 0.


def _environment_clusters(host, rows, axes):
    """Deterministic complete-link groups, without chain-merging outliers."""
    by_signature = defaultdict(list)
    for site in rows:
        by_signature[_signature(site)].append(site)
    clusters = []
    for signature in sorted(by_signature):
        ordered = sorted(by_signature[signature], key=lambda site: (
            tuple(np.round(site.get('coordination_distances_A', []), 8)),
            _position_key(host, site, axes)))
        groups = []
        for site in ordered:
            for group in groups:
                if all(_shell_difference(site, old) <= ENVIRONMENT_DISTANCE_TOLERANCE_A + 1e-8
                       for old in group):
                    group.append(site)
                    break
            else:
                groups.append([site])
        clusters.extend(groups)
    return clusters


def select_representative_sites(host, by_class, max_per_class=2, periodic_axes=(0, 1, 2)):
    """Select up to two representatives *per distinct chemical environment*.

    A class with multiple chemical/distance environments is split into explicit
    environment classes; its minority environments are never discarded to meet
    a two-site cap.  Within an environment, shell-distance medoids define a
    tolerance band.  Centrality chooses the first representative in that band,
    and periodic spatial coverage chooses the next one.  Atom indices are only
    returned as identity metadata, never used as a selection or tie-break key.
    """
    if type(max_per_class) is not int or not 1 <= max_per_class <= 2:
        raise ValueError('Use one or two representative sites per chemical environment.')
    axes = tuple(sorted(set(periodic_axes)))
    if not axes or any(type(axis) is not int or axis not in (0, 1, 2) for axis in axes):
        raise ValueError('Periodic axes must contain one or more cell axes.')
    representatives = []
    for base_class in sorted(by_class):
        rows = []
        for original in by_class[base_class]:
            clearance = float(original.get('_clearance', float('inf')))
            if np.isnan(clearance) or clearance <= 0.:
                continue
            site = dict(original)
            site.setdefault('site_class', base_class)
            site['coordination_distances_A'] = sorted(float(value) for value in
                site.get('coordination_distances_A', []))
            rows.append(site)
        clusters = _environment_clusters(host, rows, axes)
        for environment_index, group in enumerate(clusters, start=1):
            site_class = (str(base_class) if len(clusters) == 1 else
                          f'{base_class}_env{environment_index}')
            scores = {id(site): float(np.mean([_shell_difference(site, old) for old in group]))
                      for site in group}
            medoid_score = min(scores.values())
            # Geometry changes within the declared environment tolerance do not
            # override centrality through differences of a few milliangstroms.
            typical = [site for site in group if scores[id(site)] <=
                       medoid_score + ENVIRONMENT_DISTANCE_TOLERANCE_A + 1e-8]
            fractions = {id(site): _fractional_key(host, site, axes) for site in group}
            centers = {id(site): _periodic_distance(host, fractions[id(site)], [.5, .5, .5], axes)
                       for site in group}
            first = min(typical, key=lambda site: (
                round(centers[id(site)], 7), _position_key(host, site, axes)))
            chosen = [first]
            while len(chosen) < min(max_per_class, len(group)):
                used = {_position_key(host, site, axes) for site in chosen}
                available = [site for site in typical if _position_key(host, site, axes) not in used]
                if not available:
                    break
                def coverage_key(site):
                    separation = min(_periodic_distance(host, fractions[id(site)], fractions[id(old)], axes)
                                     for old in chosen)
                    return (-round(separation, 7), round(centers[id(site)], 7),
                            _position_key(host, site, axes))
                chosen.append(min(available, key=coverage_key))
            assigned = {id(site): [] for site in chosen}
            for site in group:
                representative = min(chosen, key=lambda old: (
                    round(_periodic_distance(host, fractions[id(site)], fractions[id(old)], axes), 7),
                    _position_key(host, old, axes)))
                assigned[id(representative)].append(int(site['host_anchor_index']))
            for ordinal, original in enumerate(chosen, start=1):
                site = dict(original)
                represented = sorted(assigned[id(original)])
                site.update(site_class=site_class, represented_count=len(represented),
                    represented_anchor_indices=represented,
                    representative_id=f'{site_class}_{ordinal}',
                    representative_selection='chemical environment; central typical site then periodic spatial coverage',
                    environment_medoid_distance_A=scores[id(original)],
                    representative_center_distance_A=centers[id(original)])
                site.pop('_chemical_signature', None)
                site.pop('_clearance', None)
                representatives.append(site)
    return representatives


def representative_mof_sites(host, max_per_class=2):
    """Representative surface or native periodic-pore chemical anchors."""
    from .mof_surface_sites import is_layered_surface, representative_surface_sites
    if is_layered_surface(host):
        return representative_surface_sites(host, max_per_class=max_per_class)
    from .mof_geometry import _bulk_adsorption_sites, _environments
    neighbors = _environments(host)
    by_class = defaultdict(list)
    for original in _bulk_adsorption_sites(host):
        anchor = original['host_anchor_index']
        rows = neighbors[anchor]
        shell = tuple(sorted(Counter(host[j].symbol for j, _, _ in rows).items()))
        second = tuple(sorted((host[j].symbol,
            tuple(sorted(Counter(host[k].symbol for k, _, _ in neighbors[j]).items())))
            for j, _, _ in rows))
        kind = original['site_kind']
        if kind == 'node_metal':
            heavy = Counter(host[j].symbol for j, _, _ in rows if host[j].symbol != 'H')
            suffix = ''.join(f'{element}{count}' for element, count in sorted(heavy.items()))
            site_class = host[anchor].symbol + suffix
        elif kind == 'framework_acceptor':
            site_class = 'ligand_' + host[anchor].symbol
        else:
            site_class = 'native_' + host[original['donor_parent_index']].symbol + 'H_donor'
        site = dict(original)
        site.update(site_class=site_class, host_anchor_element=host[anchor].symbol,
            coordination_signature={'neighbors': dict(shell),
                'neighbor_chemical_graph': [[symbol, list(signature)] for symbol, signature in second]},
            coordination_distances_A=sorted(float(np.linalg.norm(vector)) for _, vector, _ in rows),
            local_accessible_direction_count=len(site['directions']),
            surface_site_scope='periodic pore chemical anchor; molecular accessibility checked by placement gate',
            _chemical_signature=(shell, second))
        by_class[site_class].append(site)
    return select_representative_sites(host, by_class, max_per_class=max_per_class,
                                       periodic_axes=(0, 1, 2))
