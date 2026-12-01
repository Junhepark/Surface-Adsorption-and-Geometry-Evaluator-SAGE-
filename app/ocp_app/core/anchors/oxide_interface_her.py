# ocp_app/core/anchors/oxide_interface_her.py
from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from ase.geometry import find_mic
from ase import Atoms

from ocp_app.core.ads_sites import ANION_SYMBOLS


METAL_SYMBOLS_DEFAULT = {"Cu", "Ni", "Co", "Fe", "Mn", "Pt", "Pd", "Rh", "Ru", "Ir", "Ag", "Au"}
H_SEED_POLICY = 'exposed_surface_v2'


def _slab_pbc(atoms):
    pbc = atoms.get_pbc()
    return [bool(pbc[0]), bool(pbc[1]), False]


def _seed_offset(center, support_positions, height):
    # A height above a bridge/face is not a metal-H bond length. In particular,
    # 1.05 A above an ontop atom is an overlapping starting geometry.
    radius_sq = np.sum((support_positions - center) ** 2, axis=1)
    bond_floor_offset = np.sqrt(max(0.0, 1.55 ** 2 - float(np.min(radius_sq))))
    return max(float(height), bond_floor_offset)


def _local_site_positions(atoms, center, support_indices):
    vectors, distances = find_mic(atoms.positions - center, atoms.cell, _slab_pbc(atoms))
    return np.asarray(vectors), np.asarray(distances)


def _exterior_direction(vectors, distances, direction, support_indices, tolerance=0.15):
    # A ray through an interstitial void is not an exposed adsorption face.
    # Demand a local supporting plane, rather than only empty points on a ray.
    mask = (distances > 1e-7) & (distances <= 4.5)
    mask[list(support_indices)] = False
    return not np.any(vectors[mask] @ direction > float(tolerance))


def _clear_h_position(atoms, center, direction, offset, support_indices,
                      min_clearance=0.75):
    hpos = center + float(offset) * direction
    vectors, distances = find_mic(atoms.positions - hpos, atoms.cell, _slab_pbc(atoms))
    support = set(support_indices)
    floors = np.array([max(float(min_clearance), 1.35) if i in support else
                       max(float(min_clearance), 1.10 if a.symbol in ANION_SYMBOLS
                           else 0.80 if a.symbol == 'H' else 1.45)
                       for i, a in enumerate(atoms)])
    if np.any(distances < floors - 1e-8):
        return False, float(np.min(distances))
    if support and np.max(distances[list(support)]) > 2.25:
        return False, float(np.min(distances))
    # Check the entire outward segment continuously, including atoms several
    # angstroms above a low interface site; short sampled rays miss overhangs.
    length = max(4.0, float(np.ptp(atoms.positions[:, 2])) + 2.0)
    along = np.clip(np.asarray(vectors) @ direction, 0.0, length)
    segment_dist = np.linalg.norm(vectors - along[:, None] * direction, axis=1)
    if np.any(segment_dist < floors - 1e-8):
        return False, float(np.min(distances))
    return True, float(np.min(distances))


def _is_metal_symbol(sym: str) -> bool:
    s = str(sym)
    return s.upper() != "H" and s not in ANION_SYMBOLS


def _safe_float(x, default=np.nan) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _pbc_distance(atoms, i: int, j: int) -> float:
    pos = atoms.get_positions()
    _vec, dist = find_mic(
        np.asarray(pos[int(j)], dtype=float) - np.asarray(pos[int(i)], dtype=float),
        atoms.get_cell(),
        atoms.get_pbc(),
    )
    return float(dist)


def _pbc_vector_from_point(atoms, point_xyz, atom_index: int):
    pos = atoms.get_positions()
    vec, dist = find_mic(
        np.asarray(pos[int(atom_index)], dtype=float) - np.asarray(point_xyz, dtype=float),
        atoms.get_cell(),
        atoms.get_pbc(),
    )
    return np.asarray(vec, dtype=float), float(dist)


def _frac_xy(atoms, xy) -> tuple[float, float]:
    cell = np.asarray(atoms.get_cell(), dtype=float)
    a = cell[0, :2]
    b = cell[1, :2]
    A = np.column_stack([a, b])
    xy = np.asarray(xy, dtype=float).reshape(2)
    try:
        f = np.linalg.solve(A, xy)
        return float(f[0] % 1.0), float(f[1] % 1.0)
    except Exception:
        ax = max(float(np.linalg.norm(a)), 1.0)
        by = max(float(np.linalg.norm(b)), 1.0)
        return float((xy[0] / ax) % 1.0), float((xy[1] / by) % 1.0)


def _inside_fractional_margin(atoms, xy, margin: float) -> bool:
    if margin <= 0:
        return True
    try:
        fx, fy = _frac_xy(atoms, xy)
        m = float(margin)
        return bool(m < fx < 1.0 - m and m < fy < 1.0 - m)
    except Exception:
        return True


def bridge_pair_label(symbols: Iterable[str]) -> str:
    vals = [str(x) for x in symbols if str(x)]
    if not vals:
        return "NA"
    vals = sorted(vals)
    return "-".join(vals)


def local_metal_environment(atoms, center_xyz, cutoff: float = 3.5) -> dict[str, object]:
    """Return local metal composition around a point.

    The output is intentionally flat so it can be merged directly into a D2 row.
    """
    syms = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    rows = []
    for i, sym in enumerate(syms):
        if not _is_metal_symbol(str(sym)):
            continue
        _vec, dist = _pbc_vector_from_point(atoms, center_xyz, int(i))
        if np.isfinite(dist) and float(dist) <= float(cutoff):
            rows.append((int(i), str(sym), float(dist)))

    rows.sort(key=lambda r: (r[2], r[0]))
    counts = Counter(sym for _, sym, _ in rows)
    n = int(sum(counts.values()))
    out = {
        "local_metal_cutoff(Å)": float(cutoff),
        "local_metal_count": n,
        "local_metal_indices": ",".join(str(i) for i, _, _ in rows),
        "local_metal_symbols": ",".join(sym for _, sym, _ in rows),
    }
    for key in ("Cu", "Ni", "Co", "Fe", "Mn"):
        out[f"local_{key}_count"] = int(counts.get(key, 0))
        out[f"local_{key}_fraction"] = float(counts.get(key, 0) / n) if n > 0 else float("nan")
    return out


def surface_metal_indices(
    atoms,
    *,
    z_window: float = 3.0,
    include_symbols: set[str] | None = None,
) -> list[int]:
    """Return near-top metal/cation indices for interface-aware D2 site generation."""
    syms = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    metal_idx = []
    for i, sym in enumerate(syms):
        s = str(sym)
        if not _is_metal_symbol(s):
            continue
        if include_symbols is not None and s not in set(include_symbols):
            continue
        metal_idx.append(int(i))
    if not metal_idx:
        return []

    z = pos[np.asarray(metal_idx, dtype=int), 2]
    zmax = float(np.max(z))
    return [int(i) for i in metal_idx if pos[int(i), 2] >= zmax - float(z_window)]


def _open_seed_direction(atoms, center, support_indices, preferred=()):
    """Return a gas-facing local surface normal, with no interstitial seeds.

    Bridge normals are perpendicular to their bond, hollow normals to their
    triangle. Geometry screening does not predict the minimum-energy H site.
    """
    center = np.asarray(center, float)
    support_indices = tuple(int(i) for i in support_indices)
    vectors, distances = _local_site_positions(atoms, center, support_indices)
    support_positions = center + vectors[list(support_indices)]
    offset = _seed_offset(center, support_positions, 1.05)
    directions = [np.asarray(v, float) for v in preferred]
    if len(support_indices) == 3:
        normal = np.cross(support_positions[1] - support_positions[0],
                          support_positions[2] - support_positions[0])
        directions = [normal, -normal]
    else:
        neighbours = (distances > .01) & (distances <= 3.5)
        neighbours[list(support_indices)] = False
        if np.any(neighbours):
            directions.append(-np.sum(vectors[neighbours] / distances[neighbours, None] ** 3, axis=0))
        directions.append(np.array([0., 0., 1.]))
        for dz in (0.0, 0.25, 0.55, 0.85):
            for phi in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                radial = np.sqrt(1.0 - dz * dz)
                directions.append(np.array([radial * np.cos(phi), radial * np.sin(phi), dz]))
    best = None
    for direction in directions:
        if len(support_indices) == 2:
            bond = support_positions[1] - support_positions[0]
            bond /= np.linalg.norm(bond)
            direction = direction - np.dot(direction, bond) * bond
        norm = float(np.linalg.norm(direction))
        if norm < 1e-10:
            continue
        direction = direction / norm
        if direction[2] < -1e-8 or not _exterior_direction(vectors, distances, direction, support_indices):
            continue
        clear, clearance = _clear_h_position(atoms, center, direction, offset, support_indices)
        if not clear:
            continue
        score = clearance + 0.10 * float(direction[2])
        if best is None or score > best[0]:
            best = (score, direction, clearance)
    return (None, 0.0) if best is None else (best[1], best[2])


def generate_interface_metal_targets(atoms, *, max_per_kind=2, include_symbols=None):
    """Shared D2 generator for preview and execution: top, bridge and hollow.

    Budget is applied separately by kind, metal composition and exposed region.
    No element (including Cu) is silently selected or excluded by default.
    """
    syms = atoms.get_chemical_symbols()
    allowed = None if include_symbols is None else set(include_symbols)
    metals = [i for i, s in enumerate(syms) if _is_metal_symbol(s)
              and (allowed is None or s in allowed)]
    if not metals or int(max_per_kind) <= 0:
        return []
    pos = np.asarray(atoms.positions, float)
    zmax = float(np.max(pos[metals, 2]))
    anions = [i for i, s in enumerate(syms) if s in ANION_SYMBOLS]
    support_top = float(np.max(pos[anions, 2])) if anions else zmax
    metals = [i for i in metals if pos[i, 2] >= min(zmax - 3.2, support_top - 2.0)]
    # Include deep decorated atoms as candidates, but avoid bottom support
    # planes by requiring a free corridor towards the upper gas-facing side.
    all_metals = [i for i, s in enumerate(syms) if _is_metal_symbol(s)]
    candidates = []
    for i in metals:
        neighbours = [j for j in all_metals if j != i]
        _, distances = find_mic(pos[neighbours] - pos[i], atoms.get_cell(), _slab_pbc(atoms))
        if len(distances):
            nearest = float(np.min(distances))
            coordination = int(np.count_nonzero(distances <= 1.25 * nearest))
            # A nearly complete close-packed metal shell is a buried site,
            # even if a narrow geometrical ray can pass through the shell.
            if coordination >= 11:
                continue
        candidates.append(i)
    exposed = {i: _open_seed_direction(atoms, pos[i], (i,)) for i in candidates}
    indices = [i for i in candidates if exposed[i][0] is not None]
    pair_vectors = {}
    for i, j in combinations(indices, 2):
        vector, distance = find_mic(pos[j] - pos[i], atoms.get_cell(), _slab_pbc(atoms))
        if 2.0 <= float(distance) <= 3.9:
            pair_vectors[(i, j)] = np.asarray(vector, float)
    candidates = []

    def append(support, center, kind, preferred=()):
        direction, clearance = _open_seed_direction(atoms, center, support, preferred)
        if direction is None:
            return
        symbols = [syms[i] for i in support]
        composition = bridge_pair_label(symbols)
        region = ('interface_edge' if float(center[2]) < zmax - 2.5 else
                  'side' if float(direction[2]) < 0.85 else 'top')
        rec = {
            'site_label': f"D2_{composition}_{kind}_{'_'.join(map(str, support))}",
            'site_kind': f'metal_{kind}',
            'raw_site_kind': 'ontop' if kind == 'top' else kind,
            'xy': np.asarray(center[:2], float),
            'initial_xyz': np.asarray(center, float),
            'surface_indices': tuple(support),
            'surface_metal_symbols': ','.join(symbols),
            'seed_source': 'oxide_exposed_metal_geometry',
            'D2_policy': H_SEED_POLICY,
            'seed_direction': np.asarray(direction, float),
            'site_region': region,
            'seed_corridor_clearance_A': float(clearance),
            'target_metal_symbols': None if allowed is None else sorted(allowed),
            'initial_bridge_pair': composition,
            'initial_interface_like': len(set(symbols)) > 1,
            'initial_bridge_metal_1': symbols[0],
            'initial_bridge_index_1': int(support[0]),
        }
        if len(support) >= 2:
            rec.update({'initial_bridge_metal_2': symbols[1],
                        'initial_bridge_index_2': int(support[1]),
                        'initial_bridge_indices': ','.join(map(str, support)),
                        'initial_M1_M2_distance(Å)': _pbc_distance(atoms, support[0], support[1]),
                        'initial_pair_dz(Å)': abs(float(pos[support[0], 2] - pos[support[1], 2]))})
        rec.update({f'initial_{k}': v for k, v in local_metal_environment(atoms, center).items()})
        try:
            preview = add_interface_h_seed(atoms, rec)
        except ValueError:
            return
        rec['seed_h_xyz'] = preview.positions[-1].copy()
        candidates.append(rec)

    for i in indices:
        append((i,), pos[i], 'top', (exposed[i][0],))
    for (i, j), vector in pair_vectors.items():
        append((i, j), pos[i] + 0.5 * vector, 'bridge')
    for i, j, k in combinations(indices, 3):
        if not all(pair in pair_vectors for pair in ((i, j), (i, k), (j, k))):
            continue
        v1, v2 = pair_vectors[(i, j)], pair_vectors[(i, k)]
        lengths = [np.linalg.norm(v1), np.linalg.norm(v2), np.linalg.norm(pair_vectors[(j, k)])]
        # A square-face diagonal is not an independent threefold hollow.
        if max(lengths) > 1.25 * min(lengths):
            continue
        # Reject triangles whose wrapped edges do not form one local patch.
        if np.linalg.norm(v2 - v1 - pair_vectors[(j, k)]) > 0.20:
            continue
        normal = np.cross(v1, v2)
        if np.linalg.norm(normal) < 0.5:
            continue
        append((i, j, k), pos[i] + (v1 + v2) / 3.0, 'hollow', (normal, -normal))

    groups = {}
    for rec in candidates:
        key = (rec['site_kind'], rec['initial_bridge_pair'], rec['site_region'])
        groups.setdefault(key, []).append(rec)
    result = []
    for key in sorted(groups, key=lambda k: ({'metal_top': 0, 'metal_bridge': 1, 'metal_hollow': 2}[k[0]], k[1:])):
        group = sorted(groups[key], key=lambda r: r['surface_indices'])
        chosen = [group.pop(0)]
        while group and len(chosen) < int(max_per_kind):
            def separation(rec):
                distances = [float(find_mic(rec['initial_xyz'] - prior['initial_xyz'],
                                           atoms.get_cell(), _slab_pbc(atoms))[1])
                             for prior in chosen]
                return min(distances)
            rec = group.pop(max(range(len(group)), key=lambda i: separation(group[i])))
            chosen.append(rec)
        result.extend(chosen)
    return result


def add_interface_h_seed(atoms, target, height=1.05, min_clearance=0.75):
    """Place H outside its local supporting plane; reject impossible seeds."""
    result = atoms.copy()
    anchor = np.asarray(target['initial_xyz'], float)
    direction = np.asarray(target.get('seed_direction', [0, 0, 1]), float)
    norm = np.linalg.norm(direction)
    if not np.all(np.isfinite(anchor)) or not np.isfinite(norm) or norm < 1e-10 or not np.isfinite(height) or height <= 0:
        raise ValueError('Invalid H seed anchor, height or direction.')
    direction = direction / norm
    support = tuple(int(i) for i in target.get('surface_indices', ()))
    vectors, distances = _local_site_positions(result, anchor, support)
    # Legacy callers without indices may only recover atoms in the local site
    # plane. They must not silently treat an interstitial anchor as a surface.
    if not support:
        support = tuple(int(i) for i, a in enumerate(result)
                        if _is_metal_symbol(a.symbol) and distances[i] < 2.3
                        and abs(float(vectors[i] @ direction)) <= .15)
    if not support or any(i < 0 or i >= len(result) for i in support):
        raise ValueError('H seed has no valid surface-metal support atoms.')
    if any(not _is_metal_symbol(result[i].symbol) for i in support):
        raise ValueError('D2 seed support atoms must be metals.')
    if direction[2] < -1e-8 or not _exterior_direction(vectors, distances, direction, support):
        raise ValueError('H seed points into a buried/interstitial metal site.')
    if any(abs(float(vectors[i] @ direction)) > .15 for i in support):
        raise ValueError('H seed direction is not normal to the support site.')
    offset = _seed_offset(anchor, anchor + vectors[list(support)], height)
    for extra in np.arange(0.0, .51, .05):
        clear, _ = _clear_h_position(result, anchor, direction, offset + extra, support, min_clearance)
        if clear:
            hpos = anchor + (offset + extra) * direction
            break
    else:
        raise ValueError('No exterior, metal-bound H seed along this surface normal.')
    result += Atoms('H', positions=[hpos])
    return result


def h_surface_geometry_qc(atoms, h_index=-1):
    """Reject overlaps and enclosed H without an open path to the gas side.

    Convex membership alone wrongly calls an accessible concave terrace buried.
    The envelope test is therefore paired with continuous escape-path screening.
    """
    from scipy.spatial import ConvexHull, QhullError
    h_index = int(h_index) % len(atoms)
    vectors, distances = find_mic(atoms.positions - atoms.positions[h_index], atoms.cell, _slab_pbc(atoms))
    flags = []
    others = [i for i in range(len(atoms)) if i != h_index]
    floors = [0.70 if atoms[i].symbol in ANION_SYMBOLS or atoms[i].symbol == 'H' else 1.10
              for i in others]
    if np.any(distances[others] < np.asarray(floors)):
        flags.append('H_atom_overlap')
    metal_vectors = np.array([vectors[i] for i in others if _is_metal_symbol(atoms[i].symbol)
                              and distances[i] < 4.5])
    if len(metal_vectors) >= 4 and np.linalg.matrix_rank(metal_vectors - metal_vectors[0]) == 3:
        try:
            hull = ConvexHull(metal_vectors)
            if np.max(hull.equations[:, 3]) < -0.05:
                directions = [np.array([0., 0., 1.])]
                for dz in (0., .25, .55, .85):
                    for phi in np.linspace(0.,2*np.pi,24,endpoint=False):
                        r=np.sqrt(1.-dz*dz)
                        directions.append(np.array([r*np.cos(phi),r*np.sin(phi),dz]))
                exterior = False
                obstacle_vectors = vectors[others]
                clearance = np.array([1.10 if atoms[i].symbol in ANION_SYMBOLS else
                                      .80 if atoms[i].symbol == 'H' else 1.55 for i in others])
                for direction in directions:
                    # Do not reject the existing chemisorption bond at the
                    # origin of the ray; test outward motion starting at 0.25 A.
                    v=obstacle_vectors-.25*direction
                    along=np.clip(v@direction,0.,max(4.,float(np.ptp(atoms.positions[:,2]))+2.))
                    ray_distance=np.linalg.norm(v-along[:,None]*direction,axis=1)
                    if np.all(ray_distance >= clearance-1e-8):
                        exterior=True
                        break
                if not exterior:
                    flags.append('buried_interstitial_H')
        except QhullError:
            flags.append('unresolved_H_surface_envelope')
    return flags


def _pair_center_mic(atoms, i: int, j: int) -> np.ndarray:
    pos = np.asarray(atoms.get_positions(), dtype=float)
    p1 = np.asarray(pos[int(i)], dtype=float)
    vec, _dist = find_mic(
        np.asarray(pos[int(j)], dtype=float) - p1,
        atoms.get_cell(),
        atoms.get_pbc(),
    )
    return p1 + 0.5 * np.asarray(vec, dtype=float)


def generate_interface_metal_bridge_targets(
    atoms,
    *,
    max_per_pair: int = 4,
    z_window: float = 3.0,
    min_mm_dist: float = 2.0,
    max_mm_dist: float = 3.8,
    max_pair_dz: float = 2.0,
    local_cutoff: float = 3.5,
    frac_margin: float = 0.05,
    prefer_mixed_pairs: bool = True,
) -> list[dict[str, object]]:
    """Generate D2 metal-bridge H* targets resolved by local metal pair identity.

    This is intended for mixed oxide / oxide-interface models such as CuO/NiO or
    CuO/Co3O4.  It returns dict records, not AdsSite objects, so it can be used
    directly by oxide_descriptor.py without changing the generic ads_sites.py API.
    """
    syms = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    idx = surface_metal_indices(atoms, z_window=float(z_window))
    if len(idx) < 2:
        return []

    records: list[dict[str, object]] = []
    for a, i in enumerate(idx):
        for j in idx[a + 1:]:
            i = int(i)
            j = int(j)
            if abs(float(pos[i, 2] - pos[j, 2])) > float(max_pair_dz):
                continue
            mm = _pbc_distance(atoms, i, j)
            if not (float(min_mm_dist) <= mm <= float(max_mm_dist)):
                continue

            center = _pair_center_mic(atoms, i, j)
            if not _inside_fractional_margin(atoms, center[:2], frac_margin):
                continue

            s1, s2 = str(syms[i]), str(syms[j])
            pair = bridge_pair_label([s1, s2])
            mixed = bool(s1 != s2)
            local = local_metal_environment(atoms, center, cutoff=float(local_cutoff))
            local_short = {f"initial_{k}": v for k, v in local.items()}

            rec = {
                "site_label": f"D2_interface_bridge_{pair}_{i}_{j}",
                "site_kind": "metal_bridge",
                "raw_site_kind": "interface_bridge",
                "xy": np.asarray(center[:2], dtype=float),
                "initial_xyz": np.asarray(center[:3], dtype=float),
                "surface_indices": (int(i), int(j)),
                "surface_metal_symbols": f"{s1},{s2}",
                "seed_source": "oxide_interface_metal_bridge",
                "D2_policy": "interface_metal_bridge_resolved_Hstar",
                "initial_bridge_pair": pair,
                "initial_bridge_metal_1": s1,
                "initial_bridge_metal_2": s2,
                "initial_bridge_index_1": int(i),
                "initial_bridge_index_2": int(j),
                "initial_bridge_indices": f"{int(i)},{int(j)}",
                "initial_M1_M2_distance(Å)": float(mm),
                "initial_pair_dz(Å)": float(abs(pos[i, 2] - pos[j, 2])),
                "initial_interface_like": mixed,
            }
            rec.update(local_short)
            records.append(rec)

    if not records:
        return []

    # Prefer mixed-interface bridges, then central sites, then shorter M-M distances.
    def sort_key(rec: dict[str, object]):
        pair = str(rec.get("initial_bridge_pair", ""))
        mixed_rank = 0 if (bool(rec.get("initial_interface_like", False)) and prefer_mixed_pairs) else 1
        fx, fy = _frac_xy(atoms, np.asarray(rec.get("xy"), dtype=float))
        center_d2 = (fx - 0.5) ** 2 + (fy - 0.5) ** 2
        return (mixed_rank, pair, center_d2, _safe_float(rec.get("initial_M1_M2_distance(Å)"), 999.0))

    records.sort(key=sort_key)

    # Limit number of sites per bridge pair.
    out: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    seen = set()
    for rec in records:
        pair = str(rec.get("initial_bridge_pair", "NA"))
        if counts[pair] >= int(max_per_pair):
            continue
        xy = np.asarray(rec.get("xy"), dtype=float).reshape(2)
        fx, fy = _frac_xy(atoms, xy)
        key = (pair, round(fx, 3), round(fy, 3))
        if key in seen:
            continue
        seen.add(key)
        counts[pair] += 1
        # Make label compact and deterministic after limiting.
        rec = dict(rec)
        rec["site_label"] = f"D2_{pair}_bridge_{counts[pair]}"
        out.append(rec)

    return out


def classify_final_h_metal_environment(
    atoms_with_h,
    *,
    h_index: int = -1,
    metal_cutoff: float = 2.45,
    local_cutoff: float = 3.5,
) -> dict[str, object]:
    """Classify relaxed H environment by the nearest metal pair.

    This complements the existing nearest-metal / nearest-anion D2 QC.
    """
    if h_index < 0:
        h_index = len(atoms_with_h) + int(h_index)

    syms = np.asarray(atoms_with_h.get_chemical_symbols(), dtype=object)
    pos = np.asarray(atoms_with_h.get_positions(), dtype=float)
    hpos = np.asarray(pos[int(h_index)], dtype=float)

    metal_rows = []
    for i, sym in enumerate(syms):
        if i == int(h_index) or not _is_metal_symbol(str(sym)):
            continue
        _vec, dist = _pbc_vector_from_point(atoms_with_h, hpos, int(i))
        metal_rows.append({"index": int(i), "symbol": str(sym), "distance": float(dist)})

    metal_rows.sort(key=lambda r: (r["distance"], r["index"]))
    close = [r for r in metal_rows if np.isfinite(r["distance"]) and r["distance"] <= float(metal_cutoff)]

    if len(close) >= 2:
        m1, m2 = close[0], close[1]
        pair = bridge_pair_label([m1["symbol"], m2["symbol"]])
        kind = "metal_bridge" if len(close) == 2 else "metal_hollow_or_multimetal"
        idx1, idx2 = int(m1["index"]), int(m2["index"])
        mm = _pbc_distance(atoms_with_h, idx1, idx2)
    elif len(close) == 1:
        m1 = close[0]
        m2 = {"index": -1, "symbol": "NA", "distance": float("nan")}
        pair = str(m1["symbol"])
        kind = "metal_top"
        idx1, idx2 = int(m1["index"]), -1
        mm = float("nan")
    else:
        m1 = metal_rows[0] if metal_rows else {"index": -1, "symbol": "unknown", "distance": float("nan")}
        m2 = metal_rows[1] if len(metal_rows) > 1 else {"index": -1, "symbol": "NA", "distance": float("nan")}
        pair = "unresolved"
        kind = "unresolved"
        idx1, idx2 = int(m1.get("index", -1)), int(m2.get("index", -1))
        mm = float("nan")

    local = local_metal_environment(atoms_with_h, hpos, cutoff=float(local_cutoff))
    out = {
        "final_bridge_pair": pair,
        "final_bridge_kind": kind,
        "final_bridge_metal_1": str(m1.get("symbol", "unknown")),
        "final_bridge_metal_2": str(m2.get("symbol", "NA")),
        "final_bridge_index_1": int(idx1),
        "final_bridge_index_2": int(idx2),
        "final_bridge_indices": f"{idx1},{idx2}" if idx2 >= 0 else str(idx1),
        "final_M1_M2_distance(Å)": float(mm),
        "final_H_M1_distance(Å)": float(m1.get("distance", float("nan"))),
        "final_H_M2_distance(Å)": float(m2.get("distance", float("nan"))),
        "final_interface_like": bool(str(m1.get("symbol", "")) != str(m2.get("symbol", "")) and idx2 >= 0),
    }
    out.update({f"final_{k}": v for k, v in local.items()})
    return out


def summarize_d2_bridge_distribution(
    d2_df: pd.DataFrame,
    *,
    energy_col: str = "ΔG_H (eV)",
    pair_col: str = "final_bridge_pair",
    validity_col: str = "D2_descriptor_valid",
    near_zero_window: float = 0.30,
) -> pd.DataFrame:
    """Summarize D2 ΔG_H distribution by bridge-pair class."""
    if d2_df is None or d2_df.empty:
        return pd.DataFrame()

    df = d2_df.copy()
    if energy_col not in df.columns:
        energy_col = "ΔG (eV)" if "ΔG (eV)" in df.columns else None
    if energy_col is None:
        return pd.DataFrame()

    if pair_col not in df.columns:
        pair_col = "initial_bridge_pair" if "initial_bridge_pair" in df.columns else None
    if pair_col is None:
        return pd.DataFrame()

    valid = pd.Series([True] * len(df), index=df.index)
    if validity_col in df.columns:
        s = df[validity_col]
        if getattr(s, "dtype", None) == bool:
            valid = s.fillna(False).astype(bool)
        else:
            valid = s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])

    df["_energy"] = pd.to_numeric(df[energy_col], errors="coerce")
    df["_pair"] = df[pair_col].astype(str).fillna("NA")
    df["_valid"] = valid & df["_energy"].notna()
    df_valid = df[df["_valid"]].copy()
    if df_valid.empty:
        return pd.DataFrame()

    rows = []
    for pair, g in df_valid.groupby("_pair", dropna=False):
        vals = pd.to_numeric(g["_energy"], errors="coerce").dropna()
        if vals.empty:
            continue
        near = vals.abs() <= float(near_zero_window)
        best_idx = vals.abs().idxmin()
        rows.append({
            "bridge_pair": str(pair),
            "N_valid_sites": int(len(vals)),
            "mean_ΔG_H(eV)": float(vals.mean()),
            "median_ΔG_H(eV)": float(vals.median()),
            "min_ΔG_H(eV)": float(vals.min()),
            "max_ΔG_H(eV)": float(vals.max()),
            "best_abs_ΔG_H(eV)": float(vals.abs().min()),
            "best_ΔG_H(eV)": float(vals.loc[best_idx]),
            "best_site_label": str(g.loc[best_idx].get("site_label", "")),
            f"near_zero_fraction_|ΔG|<={float(near_zero_window):.2f}eV": float(near.mean()),
            "near_zero_site_count": int(near.sum()),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["near_zero_site_count", f"near_zero_fraction_|ΔG|<={float(near_zero_window):.2f}eV", "best_abs_ΔG_H(eV)"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def bridge_distribution_summary_for_global_row(dist_df: pd.DataFrame, near_zero_window: float = 0.30) -> dict[str, object]:
    """Flatten the bridge distribution table into scalar summary columns."""
    out: dict[str, object] = {}
    if dist_df is None or dist_df.empty:
        out["D2_primary_bridge_pair"] = "NA"
        return out

    near_col = f"near_zero_fraction_|ΔG|<={float(near_zero_window):.2f}eV"
    out["D2_primary_bridge_pair"] = str(dist_df.iloc[0].get("bridge_pair", "NA"))
    out["D2_bridge_pair_classes"] = ",".join(str(x) for x in dist_df["bridge_pair"].tolist())
    for _, row in dist_df.iterrows():
        pair = str(row.get("bridge_pair", "NA")).replace("-", "_")
        out[f"D2_{pair}_site_count"] = int(_safe_float(row.get("N_valid_sites", 0), 0))
        out[f"D2_{pair}_best_ΔG_H(eV)"] = _safe_float(row.get("best_ΔG_H(eV)"))
        out[f"D2_{pair}_best_abs_ΔG_H(eV)"] = _safe_float(row.get("best_abs_ΔG_H(eV)"))
        out[f"D2_{pair}_near_zero_fraction"] = _safe_float(row.get(near_col))
    return out
