"""Representative exposed chemical sites on verified whole-sheet MOF slabs.

This is a bounded initial-geometry screen, not a claim of quantitatively
validated molecular adsorption on a MOF surface with the ODAC model.
"""
from collections import Counter
import numpy as np
from ase import Atoms
from ase.data import covalent_radii,vdw_radii
from ase.geometry import find_mic

SURFACE_SITE_KEYS=(
    'site_class','represented_count','represented_anchor_indices','representative_id',
    'exposed_top','exposed_side','surface_normal_A','coordination_signature',
    'coordination_distances_A','local_accessible_direction_count','surface_site_scope','surface_top_projection_A')


def surface_scope(atoms):
    record=atoms.info.get('mof_preparation',{})
    if isinstance(record,dict) and record.get('route')=='layered_surface':
        return record
    record=atoms.info.get('mof_surface_scope',{})
    if isinstance(record,dict) and record.get('geometry')=='layered_surface':
        return record
    return None


def is_layered_surface(atoms):
    return surface_scope(atoms) is not None


def _host_and_normal(atoms):
    record=surface_scope(atoms)
    if record is None:
        raise ValueError('Representative surface sites require a layered_surface scope.')
    count=int(record.get('prepared_atoms',record.get('host_atom_count',len(record.get('atom_layer_indices',[])) or len(atoms))))
    if not 1<=count<=len(atoms):
        raise ValueError('Invalid MOF surface host atom count.')
    host=atoms[:count]
    normal=np.cross(host.cell[0],host.cell[1]);normal/=np.linalg.norm(normal)
    expected=np.array(record.get('normal_cartesian',normal),float)
    if np.dot(normal,expected)<0:normal=-normal
    top={int(i) for i in record.get('top_layer_indices',[]) if 0<=int(i)<count}
    if not top:
        raise ValueError('Verified MOF surface top-layer indices are required.')
    return host,normal,top


def _top_exposed(host,anchor,normal):
    vectors,_=find_mic(host.positions-host.positions[anchor],host.cell,pbc=[True,True,False])
    height=vectors@normal
    lateral=np.linalg.norm(vectors-height[:,None]*normal,axis=1)
    return not any(j!=anchor and atom.symbol!='H' and height[j]>.35 and lateral[j]<1.25
                   for j,atom in enumerate(host))


def _probe_clearance(host,anchor,direction,site_kind):
    symbol='O' if site_kind in {'node_metal','native_donor'} else 'H'
    distance=(covalent_radii[host.numbers[anchor]]+covalent_radii[8]+.35
              if site_kind=='node_metal' else 1.9)
    position=host.positions[anchor]+distance*direction
    _,distances=find_mic(host.positions-position,host.cell,pbc=[True,True,False])
    number=8 if symbol=='O' else 1
    cr=covalent_radii[number]+covalent_radii[host.numbers]
    vr=vdw_radii[number]+vdw_radii[host.numbers]
    guards=np.maximum(cr+.5,.85*np.where(np.isfinite(vr),vr,cr+1.))
    keep=np.arange(len(host))!=anchor
    return float(np.min(distances[keep]-guards[keep])) if np.any(keep) else float('inf')


def _surface_site_candidates(atoms):
    from .mof_geometry import _bulk_adsorption_sites,_environments,_unit,_frame
    host,normal,top=_host_and_normal(atoms)
    neighbors=_environments(host);by_class={}
    for original in _bulk_adsorption_sites(host):
        anchor=original['host_anchor_index']
        if anchor not in top or not _top_exposed(host,anchor,normal):continue
        rows=neighbors[anchor]
        if original['site_kind']=='node_metal':
            shell=Counter(host[j].symbol for j,v,s in rows if host[j].symbol!='H')
            suffix=''.join(f'{element}{number}' for element,number in sorted(shell.items()))
            site_class=host[anchor].symbol+suffix
        elif original['site_kind']=='framework_acceptor':site_class='ligand_'+host[anchor].symbol
        else:site_class='native_'+host[original['donor_parent_index']].symbol+'H_donor'
        directions=[]
        candidates=([normal] if original['site_kind']!='native_donor' else [])+list(original['directions'])
        if original['site_kind']!='native_donor':
            tangent=_frame(normal,list(original['local_frame'].T)+list(host.cell.array))
            for tilt in (15.,30.,45.):
                for azimuth in (0.,60.,120.,180.,240.,300.):
                    side=np.cos(np.deg2rad(azimuth))*tangent[:,1]+np.sin(np.deg2rad(azimuth))*tangent[:,2]
                    candidates.append(np.cos(np.deg2rad(tilt))*normal+np.sin(np.deg2rad(tilt))*side)
        for direction in candidates:
            direction=_unit(direction)
            if np.dot(direction,normal)<=1e-6:continue
            minimum=65. if original['site_kind']=='node_metal' else 60.
            if original['site_kind']!='native_donor' and any(np.dot(direction,_unit(v))>np.cos(np.deg2rad(minimum))+1e-8 for v in original['neighbor_vectors']):continue
            if any(np.dot(direction,old)>1.-1e-8 for old in directions):continue
            clearance=_probe_clearance(host,anchor,direction,original['site_kind'])
            if clearance<=0:continue
            directions.append(direction)
        if not directions:continue
        shell=tuple(sorted(Counter(host[j].symbol for j,v,s in rows).items()))
        second=tuple(sorted((host[j].symbol,tuple(sorted(Counter(host[k].symbol for k,v,s in neighbors[j]).items()))) for j,v,s in rows))
        distances=sorted(float(np.linalg.norm(vector)) for j,vector,s in rows)
        site=dict(original)
        site.update(directions=directions,site_class=site_class,
            surface_normal_A=normal.tolist(),exposed_top=True,exposed_side='top',
            surface_top_projection_A=float(max(host.positions[i]@normal for i,atom in enumerate(host) if atom.symbol!='H')),
            coordination_signature={'neighbors':dict(shell),'neighbor_chemical_graph':[[symbol,list(signature)] for symbol,signature in second]},
            coordination_distances_A=distances,local_accessible_direction_count=len(directions),
            surface_site_scope='representative exposed top-layer geometry; quantitative MOF surface adsorption unvalidated',
            _chemical_signature=(shell,second),
            _clearance=max(_probe_clearance(host,anchor,d,site['site_kind']) for d in directions))
        by_class.setdefault(site_class,[]).append(site)
    return by_class


def exposed_surface_sites(atoms):
    """All accessible top anchors for contact/QC; sampling uses representatives."""
    sites=[]
    for rows in _surface_site_candidates(atoms).values():
        for site in rows:
            site=dict(site);site.pop('_chemical_signature',None);site.pop('_clearance',None)
            anchor=site['host_anchor_index']
            site.update(represented_count=1,represented_anchor_indices=[anchor],
                        representative_id=f"{site['site_class']}_{anchor}")
            sites.append(site)
    return sites


def representative_surface_sites(atoms,max_per_class=2):
    """Typical chemical environments, centered before periodic spatial coverage."""
    from .mof_site_selection import select_representative_sites
    host,normal,top=_host_and_normal(atoms)
    return select_representative_sites(host,_surface_site_candidates(atoms),
        max_per_class=max_per_class,periodic_axes=(0,1))