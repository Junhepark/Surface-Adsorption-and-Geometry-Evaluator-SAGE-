import inspect

import numpy as np
from ase import Atoms
from ase.geometry import find_mic

from ocp_app.core.ads_sites import AdsSite, _oxide_o_based_ads_position

def _oxide_o_based_ads_position_compat(atoms, site, dz: float = 1.0, extra_z: float = 0.0):
    """Call _oxide_o_based_ads_position with best-effort kwarg compatibility.

    Different ocp_app versions have used different parameter names:
      - dz_h_oh, dz_h, or dz
    This helper inspects the callable signature and only passes supported kwargs.

    Returns
    -------
    (x, y, z): tuple[float, float, float]
    """
    try:
        params = inspect.signature(_oxide_o_based_ads_position).parameters
    except Exception:
        params = {}

    kwargs = {}
    if "dz_h_oh" in params:
        kwargs["dz_h_oh"] = float(dz)
    elif "dz_h" in params:
        kwargs["dz_h"] = float(dz)
    elif "dz" in params:
        kwargs["dz"] = float(dz)

    if "extra_z" in params:
        kwargs["extra_z"] = float(extra_z)

    out = _oxide_o_based_ads_position(atoms, site, **kwargs) if kwargs else _oxide_o_based_ads_position(atoms, site)
    # Be tolerant to older return formats
    try:
        x, y, z = out
    except Exception:
        raise RuntimeError(f"_oxide_o_based_ads_position returned unexpected value: {out!r}")
    return float(x), float(y), float(z)

def _pbc_min_image_xy_distance_sq(atoms, xy_ref, xy_target):
    """2D minimum-image distance squared in the slab plane."""
    try:
        cell = np.array(atoms.get_cell(), dtype=float)
        A = np.column_stack([cell[0, :2], cell[1, :2]])
        invA = np.linalg.inv(A)
        f_ref = invA @ np.asarray(xy_ref, dtype=float)
        f_tgt = invA @ np.asarray(xy_target, dtype=float)
        df = f_tgt - f_ref
        df -= np.round(df)
        dxy = A @ df
        return float(np.dot(dxy, dxy))
    except Exception:
        d = np.asarray(xy_target, dtype=float) - np.asarray(xy_ref, dtype=float)
        return float(np.dot(d, d))


def _xy_frac_and_center_distance_sq(atoms, xy):
    """Return wrapped fractional (fx, fy) and squared distance to cell center (0.5, 0.5)."""
    cell = np.array(atoms.get_cell(), dtype=float)
    A = np.column_stack([cell[0, :2], cell[1, :2]])
    invA = np.linalg.inv(A)
    f = invA @ np.asarray(xy, dtype=float)
    fx, fy = f - np.floor(f)
    d2 = float((fx - 0.5) ** 2 + (fy - 0.5) ** 2)
    return float(fx), float(fy), d2


def _inside_fractional_margin(atoms, xy, frac_margin: float = 0.15):
    """True if xy lies away from PBC boundaries in fractional xy coordinates."""
    try:
        fx, fy, _ = _xy_frac_and_center_distance_sq(atoms, xy)
        m = float(frac_margin)
        return (m < fx < (1.0 - m)) and (m < fy < (1.0 - m))
    except Exception:
        return True


def _top_surface_o_indices(atoms, z_window: float = 2.2, min_expand_to: float = 4.0):
    syms = np.array(atoms.get_chemical_symbols(), dtype=object)
    pos = atoms.get_positions()
    z = pos[:, 2]
    zmax = float(np.max(z))
    o_idx = np.where(syms == 'O')[0]
    if len(o_idx) == 0:
        return []
    for win in (float(z_window), 2.8, 3.4, float(min_expand_to)):
        idx = [int(i) for i in o_idx if z[i] >= (zmax - float(win))]
        if idx:
            return idx
    # fallback: highest oxygen only
    i_best = int(o_idx[np.argmax(z[o_idx])])
    return [i_best]


def _o_anchor_accessible(atoms, index, bond_length=1.0):
    """D1 uses a vertical O-H probe: reject O buried under a decorated cluster."""
    anchor = atoms.positions[int(index)]
    seed = anchor + np.array([0., 0., float(bond_length)])
    pbc = atoms.get_pbc()
    vectors, distances = find_mic(atoms.positions - seed, atoms.cell,
                                 [bool(pbc[0]), bool(pbc[1]), False])
    floors = np.array([.80 if i == int(index) else
                       1.10 if a.symbol == 'O' else .80 if a.symbol == 'H' else 1.45
                       for i, a in enumerate(atoms)])
    if np.any(distances < floors):
        return False
    along = np.clip(vectors[:, 2], 0., max(4., float(np.ptp(atoms.positions[:, 2])) + 2.))
    remainder = vectors.copy()
    remainder[:, 2] -= along
    return bool(np.all(np.linalg.norm(remainder, axis=1) >= floors - 1e-8))


def _generate_oxide_her_oanchor_sites(
    atoms,
    max_sites: int = 6,
    z_window: float = 2.2,
    min_xy_sep: float = 1.5,
    frac_margin: float = 0.15,
):
    """Generate oxide-HER O-top seeds with preference for central top-surface O anchors.

    The initial H/OH seed is still physically equivalent under PBC if placed near a cell boundary,
    but center-biased seeds are easier to interpret visually and reduce fallback/label ambiguity.
    """
    pos = atoms.get_positions()
    top_o = _top_surface_o_indices(atoms, z_window=float(z_window))
    if not top_o:
        return []

    # Prefer top-surface O atoms that are away from fractional cell boundaries and close to cell center.
    central = [int(i) for i in top_o if _inside_fractional_margin(atoms, pos[int(i), :2], frac_margin=frac_margin)]
    candidates = central if central else [int(i) for i in top_o]

    def _sort_key(i):
        try:
            fx, fy, d2c = _xy_frac_and_center_distance_sq(atoms, pos[int(i), :2])
        except Exception:
            d2c = 0.0
        # prioritize centrality first, then highest z as tie-breaker
        return (float(d2c), -float(pos[int(i), 2]))

    chosen = []
    for idx in sorted(candidates, key=_sort_key):
        xy_i = pos[idx, :2]
        too_close = False
        for j in chosen:
            if _pbc_min_image_xy_distance_sq(atoms, xy_i, pos[j, :2]) < float(min_xy_sep) ** 2:
                too_close = True
                break
        if too_close:
            continue
        chosen.append(int(idx))
        if len(chosen) >= int(max_sites):
            break

    # Fallback: if the central set was exhausted or empty after separation filtering, add more top-O anchors.
    if len(chosen) < int(max_sites):
        for idx in sorted([int(i) for i in top_o], key=_sort_key):
            if idx in chosen:
                continue
            xy_i = pos[idx, :2]
            too_close = False
            for j in chosen:
                if _pbc_min_image_xy_distance_sq(atoms, xy_i, pos[j, :2]) < float(min_xy_sep) ** 2:
                    too_close = True
                    break
            if too_close:
                continue
            chosen.append(int(idx))
            if len(chosen) >= int(max_sites):
                break

    sites = []
    for k, idx in enumerate(chosen):
        sites.append(AdsSite(kind='anion_ontop', position=tuple(float(x) for x in pos[idx]), surface_indices=(int(idx),)))
    return sites


def _project_single_oxide_her_site_to_otop(atoms, site, dz: float = 1.0, extra_z: float = 0.0):
    """Project one oxide HER seed to a top-surface oxygen anchor.

    Uses a top-layer O-only search in the slab plane, avoiding buried / bottom-layer oxygen selection.
    """
    pos = atoms.get_positions()
    top_o = _top_surface_o_indices(atoms, z_window=2.2)
    if not top_o:
        # Fallback to legacy helper if no top oxygen could be identified
        new_x, new_y, new_z = _oxide_o_based_ads_position_compat(atoms, site, dz=float(dz), extra_z=float(extra_z))
        return AdsSite(kind='o_top', position=(float(new_x), float(new_y), float(new_z)), surface_indices=getattr(site, 'surface_indices', None))

    # If the incoming site already references a top O, keep that anchor.
    surf_idx = list(getattr(site, 'surface_indices', []) or [])
    anchor_idx = None
    for i in surf_idx:
        try:
            ii = int(i)
        except Exception:
            continue
        if ii in top_o and atoms.get_chemical_symbols()[ii] == 'O':
            anchor_idx = ii
            break

    # Otherwise, choose the nearest top-surface O in the slab plane.
    if anchor_idx is None:
        xy_ref = np.asarray(getattr(site, 'position', (0.0, 0.0, 0.0))[:2], dtype=float)
        anchor_idx = min(top_o, key=lambda i: _pbc_min_image_xy_distance_sq(atoms, xy_ref, pos[int(i), :2]))

    x, y, z = [float(v) for v in pos[int(anchor_idx)]]
    return AdsSite(kind='anion_ontop', position=(x, y, z + float(dz) + float(extra_z)), surface_indices=(int(anchor_idx),))


def add_oxide_her_h_seed(atoms, site, bond_length=1.0):
    """Preserve the explicit D1 O anchor instead of reselecting an O by XY."""
    projected = _project_single_oxide_her_site_to_otop(atoms, site, dz=bond_length)
    result = atoms.copy()
    result += Atoms('H', positions=[projected.position])
    return result


def _project_oxide_her_sites_to_otop(atoms, sites, dz: float = 1.0, extra_z: float = 0.0):
    if not sites:
        return sites
    if isinstance(sites, dict):
        return {label: _project_single_oxide_her_site_to_otop(atoms, site, dz=dz, extra_z=extra_z) for label, site in sites.items()}
    if isinstance(sites, tuple):
        return tuple(_project_single_oxide_her_site_to_otop(atoms, site, dz=dz, extra_z=extra_z) for site in sites)
    if isinstance(sites, list):
        return [_project_single_oxide_her_site_to_otop(atoms, site, dz=dz, extra_z=extra_z) for site in sites]
    return sites
