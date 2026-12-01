"""Keep the edited neighborhood represented in subsequent geometry screening."""
import numpy as np
from ase.geometry import find_mic
from ocp_app.core.ads_sites import select_representative_sites, AdsSite

def select_engineered_representatives(sites, *, atoms, focus_position=None, per_kind=2):
    selected=select_representative_sites(sites, per_kind=per_kind)
    if focus_position is None or per_kind <= 0:
        return selected
    focus=np.asarray(focus_position,dtype=float)
    sites=list(sites)
    # Legacy edge pruning can remove the edited atom's ontop seed entirely.
    # Restore this explicit metal seed; do not invent an atom at a vacancy.
    if 'O' not in atoms.get_chemical_symbols():
        _, lengths=find_mic(atoms.positions-focus,atoms.cell,
                           pbc=(bool(atoms.pbc[0]),bool(atoms.pbc[1]),False))
        idx=int(np.argmin(lengths))
        if lengths[idx] < 1e-5 and not any(s.kind=='ontop' and s.surface_indices==(idx,) for s in sites):
            pos=atoms.positions[idx].copy(); pos[2]+=1.0
            sites.append(AdsSite(kind='ontop',position=tuple(pos),surface_indices=(idx,)))
    def distance(site):
        delta=np.asarray(site.position)-focus; delta[2]=0.0
        return float(find_mic(delta,atoms.cell,pbc=(bool(atoms.pbc[0]),bool(atoms.pbc[1]),False))[1])
    for kind in dict.fromkeys(s.kind for s in sites):
        nearest=min((s for s in sites if s.kind==kind),key=distance)
        group=[i for i,s in enumerate(selected) if s.kind==kind]
        if group:
            if not any(s is nearest for s in selected): selected[group[0]]=nearest
        else:
            selected.append(nearest)
    return selected
