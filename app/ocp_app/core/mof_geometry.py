"""Fixed-cell, neutral molecular ODAC geometry gates (not transport predictions).

Thresholds follow the bounded CO2/H2O campaign checks. A changed distance
graph is a conservative review flag, not evidence of a chemical reaction.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.constraints import FixAtoms
from ase.data import covalent_radii, vdw_radii
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list

LIMITS = {
    "scope": "neutral periodic fixed-cell molecular CO2/H2O; local geometry only",
    "accessibility": "not established: a periodic bulk cell has no surface entrance",
    "not_implemented": ["diffusion barriers", "GCMC", "Henry coefficients", "RH/550ppm capacity",
                        "KOH chemistry", "potential-dependent redox/regeneration", "thermodynamic DeltaG"],
}


def fixed_indices(atoms):
    fixed = set()
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise ValueError("MOF supports only explicit FixAtoms constraints; no silent conversion.")
        fixed.update(int(i) for i in constraint.get_indices())
    return sorted(fixed)


def validate_host(host):
    from .mof_preparation import require_periodic_capture_input
    require_periodic_capture_input(host)
    if not len(host) or not np.isfinite(host.positions).all():
        raise ValueError("Host must contain finite atomic coordinates.")
    if not np.all(host.pbc) or abs(np.linalg.det(host.cell)) < 1e-6:
        raise ValueError("MOF requires a nonsingular fully periodic bulk cell; no slab/vacuum conversion.")
    if not np.isfinite(host.cell).all():
        raise ValueError("Invalid cell.")
    neutral_metadata(host)
    fixed_indices(host)


def neutral_metadata(atoms):
    """Canonical calculator-input whitelist; never silently drop charge/spin.

    FAIRChem consumes atoms.info['charge'/'spin']. Absent values are explicitly
    normalized to zero, matching its defaults; unsupported aliases are rejected.
    Unrelated structure annotations are kept outside calculator serialization.
    """
    if "mof_environment_proposal" in atoms.info:
        raise ValueError("Acid/basic MOF environment proposals require an explicit charge-compensated method; neutral ODAC is not authorized.")
    if np.any(atoms.get_initial_charges()) or np.any(atoms.get_initial_magnetic_moments()):
        raise ValueError("Explicit charge/spin arrays are outside this neutral ODAC branch.")
    for key in ("total_charge", "net_charge", "multiplicity", "spin_multiplicity"):
        if key in atoms.info:
            raise ValueError(f"Unsupported charge/spin metadata alias: {key}")
    for key in ("charge", "spin"):
        value = np.asarray(atoms.info.get(key, 0))
        if value.shape != () or value.dtype.kind not in "iuf" or not np.isfinite(value) or value != 0:
            raise ValueError(f"Neutral ODAC requires finite scalar {key}=0; explicit nonzero/invalid metadata is unsupported.")
    return {"charge": 0, "spin": 0}


def fingerprint(atoms):
    payload = {"numbers": atoms.numbers.tolist(), "positions": atoms.positions.tolist(),
               "cell": atoms.cell.tolist(), "pbc": atoms.pbc.tolist(),
               "fixed": fixed_indices(atoms), "calculation_metadata": neutral_metadata(atoms)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def clean_copy(atoms):
    """Preserve exact coordinates and constraints, omit fragile inherited arrays."""
    out = Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
    out.info.update(neutral_metadata(atoms))
    idx = fixed_indices(atoms)
    if idx:
        out.set_constraint(FixAtoms(indices=idx))
    return out


def guest_at(host, species, fractional_center=(.5, .5, .5), rotation=(0., 0., 0.)):
    validate_host(host)
    if species not in {"CO2", "H2O"}:
        raise ValueError("Only molecular CO2/H2O are supported.")
    center = np.asarray(fractional_center, float)
    angles = np.asarray(rotation, float)
    if center.shape != (3,) or angles.shape != (3,) or not np.isfinite([center, angles]).all():
        raise ValueError("Center/rotation must each contain three finite numbers.")
    if species == "H2O":
        half = np.deg2rad(104.5/2.)
        guest = Atoms("OHH", positions=[[0.,0.,0.],
            [.958*np.sin(half),0.,.958*np.cos(half)],[-.958*np.sin(half),0.,.958*np.cos(half)]])
    else:
        guest = molecule(species)  # neutral linear CO2; no activation/bending template
    guest.positions -= guest.get_center_of_mass()
    for angle, axis in zip(angles, "xyz"):
        guest.rotate(float(angle), axis)
    guest.positions += center @ host.cell.array
    guest.set_cell(host.cell)
    guest.set_pbc(True)
    return guest


MOF_PLACEMENT_RECIPE = "representative_chemical_environments_v6"
MOF_POSE_METADATA_KEYS = (
    'binding_mode','host_anchor_index','molecular_anchor_index','placement_recipe','site_kind',
    'host_anchor_element','molecular_anchor_element','anchor_atom_pair','approach_direction_A',
    'local_frame','molecular_internal_angle_deg','O_C_O_angle_deg','H_O_H_angle_deg',
    'M_O_C_angle_deg','approach_angle_deg','approach_angle_definition',
    'water_bisector_tilt_from_approach_deg','water_plane_normal_angle_from_approach_deg',
    'water_plane_tilt_deg','azimuth_local_deg','requested_approach_angle_deg',
    'requested_water_bisector_tilt_deg','orientation_sampling_scope', 'site_class','represented_count','represented_anchor_indices','representative_id',
    'exposed_top','exposed_side','surface_normal_A','coordination_signature','coordination_distances_A',
    'local_accessible_direction_count','surface_site_scope','surface_top_projection_A',
    'representative_selection','environment_medoid_distance_A','representative_center_distance_A')
NONMETALS = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Se", "Br", "Kr", "Xe"}


def _portable_metadata(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {key:_portable_metadata(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [_portable_metadata(item) for item in value]
    return value


def _unit(vector):
    vector = np.asarray(vector, float)
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-9 else None


def _frame(primary, alternatives):
    first = _unit(primary)
    for vector in alternatives:
        second = _unit(np.asarray(vector) - np.dot(vector, first) * first)
        if second is not None:
            return np.column_stack((first, second, np.cross(first, second)))
    raise ValueError("A nondegenerate local frame is required.")


def _environments(host):
    neighbors = [[] for _ in host]
    ii, jj, shifts, vectors = neighbor_list("ijSD", host, 1.25*covalent_radii[host.numbers])
    for i, j, shift, vector in zip(ii, jj, shifts, vectors):
        if host[i].symbol == "H" or host[j].symbol == "H":
            if np.linalg.norm(vector) >= 1.25:
                continue
        neighbors[int(i)].append((int(j), np.asarray(vector), tuple(int(v) for v in shift)))
    inverse=np.linalg.inv(host.cell.array)
    for rows in neighbors:
        rows.sort(key=lambda row:(round(float(np.linalg.norm(row[1])),8),
            host[row[0]].symbol,tuple(np.round(row[1]@inverse,8))))
    return neighbors


def _directions(host, neighbors, anchor, minimum_angle=60.):
    heavy = [row[1] for row in neighbors[anchor] if host[row[0]].symbol != "H"]
    frame = _frame(heavy[0] if heavy else host.cell[0], heavy[1:]+list(host.cell.array))
    pool = []
    outward = _unit(-sum((_unit(vector) for vector in heavy), np.zeros(3)))
    if outward is not None:
        pool.append(outward)
    for coefficient in list(np.ndindex(3,3,3))[::-1]:
        local = np.asarray(coefficient,float)-1
        if np.linalg.norm(local):
            pool.append(frame@_unit(local))
    def blockage(direction):
        return max((float(np.dot(direction,_unit(v))) for v in heavy),default=-1.)
    pool.sort(key=lambda direction:round(blockage(direction),8))
    selected=[]
    for direction in pool:
        if blockage(direction) > np.cos(np.deg2rad(minimum_angle))+1e-8:
            continue
        if any(np.dot(direction,old) > np.cos(np.deg2rad(45.))+1e-8 for old in selected):
            continue
        selected.append(direction)
        if len(selected)==8:
            break
    return selected,frame


def adsorption_sites(host):
    from .mof_surface_sites import is_layered_surface,exposed_surface_sites
    if is_layered_surface(host):
        return exposed_surface_sites(host)
    return _bulk_adsorption_sites(host)


def _bulk_adsorption_sites(host):
    """Conservative chemical anchors; no oxidation state, charge or pKa inference.

    A node vacancy is a geometric proposal: fewer than six non-H nonmetal
    neighbors and an unoccupied >=65 degree approach cone. Metal neighbors
    remain in approach geometry and the reported all-heavy coordination.
    This is not an assigned coordination number/valence for that metal. N
    acceptors require zero H, 1..2 heavy neighbors and no metal neighbor;
    ambiguous three-coordinate N is omitted.
    """
    neighbors=_environments(host)
    sites=[]
    for anchor,atom in enumerate(host):
        rows=neighbors[anchor]
        heavy=[row for row in rows if host[row[0]].symbol!='H']
        hydrogens=[row for row in rows if host[row[0]].symbol=='H']
        kind=None
        if (atom.symbol not in NONMETALS
                and len([row for row in heavy if host[row[0]].symbol in NONMETALS])<6):
            kind='node_metal'
        elif atom.symbol=='O' and not hydrogens and 1<=len(heavy)<=2:
            kind='framework_acceptor'
        elif (atom.symbol=='N' and not hydrogens and 1<=len(heavy)<=2
              and all(host[row[0]].symbol in NONMETALS for row in heavy)):
            kind='framework_acceptor'
        if kind:
            directions,frame=_directions(host,neighbors,anchor,65. if kind=='node_metal' else 60.)
            if directions:
                sites.append({'host_anchor_index':anchor,'site_kind':kind,
                    'coordination_heavy':len(heavy),'directions':directions,'local_frame':frame,
                    'neighbor_vectors':[row[1] for row in heavy]})
        if atom.symbol=='H':
            parents=[row for row in rows if host[row[0]].symbol in {'O','N'}]
            if len(parents)==1:
                parent,vector,_=parents[0]
                direction=-_unit(vector)
                frame=_frame(direction,[row[1] for row in neighbors[parent]]+list(host.cell.array))
                sites.append({'host_anchor_index':anchor,'site_kind':'native_donor',
                    'donor_parent_index':parent,'coordination_heavy':1,'directions':[direction],
                    'local_frame':frame,'neighbor_vectors':[]})
    return sites


def _contact_vectors(context, guest):
    vectors, distances = find_mic((guest.positions[:,None]-context.positions[None]).reshape(-1,3),
                                context.cell,pbc=context.pbc)
    return vectors.reshape(len(guest),len(context),3),distances.reshape(len(guest),len(context))


def _base_guards(context,guest):
    cr=covalent_radii[guest.numbers,None]+covalent_radii[context.numbers][None]
    vr=vdw_radii[guest.numbers,None]+vdw_radii[context.numbers][None]
    return np.maximum(cr+.5,.85*np.where(np.isfinite(vr),vr,cr+1.))


def _molecule_roles(guest):
    symbols=guest.get_chemical_symbols()
    if Counter(symbols)==Counter({'C':1,'O':2}):
        carbon=symbols.index('C'); oxygen=[i for i,symbol in enumerate(symbols) if symbol=='O']
        return 'CO2',carbon,oxygen,[]
    if Counter(symbols)==Counter({'O':1,'H':2}):
        oxygen=[symbols.index('O')]; hydrogens=[i for i,symbol in enumerate(symbols) if symbol=='H']
        return 'H2O',None,oxygen,hydrogens
    return None,None,[],[]


def _angle(first,second):
    first,second=_unit(first),_unit(second)
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(first,second)),np.dot(first,second))))


def _molecular_orientation_metadata(host,guest,anchor,binding,mode):
    species,carbon,oxygens,hydrogens=_molecule_roles(guest)
    vectors,_=_contact_vectors(host,guest)
    direction=_unit(vectors[binding,anchor])
    result={'host_anchor_element':host[anchor].symbol,'molecular_anchor_element':guest[binding].symbol,
        'anchor_atom_pair':f"{host[anchor].symbol}[{anchor}]--{guest[binding].symbol}_guest[{binding}]"}
    if species=='CO2':
        internal=_angle(guest.positions[oxygens[0]]-guest.positions[carbon],guest.positions[oxygens[1]]-guest.positions[carbon])
        result.update(molecular_internal_angle_deg=internal,O_C_O_angle_deg=internal)
        if mode in {'metal_O','donor_guest_O'}:
            approach=_angle(-direction,guest.positions[carbon]-guest.positions[binding])
            definition='M-O-C' if mode=='metal_O' else 'donor_H-O-C'
            if mode=='metal_O':result['M_O_C_angle_deg']=approach
        else:
            approach=_angle(-direction,guest.positions[oxygens[0]]-guest.positions[carbon])
            definition='acceptor-C-CO2_axis'
    else:
        oxygen=oxygens[0]
        internal=_angle(guest.positions[hydrogens[0]]-guest.positions[oxygen],guest.positions[hydrogens[1]]-guest.positions[oxygen])
        bisector=guest.positions[hydrogens].mean(axis=0)-guest.positions[oxygen]
        normal=np.cross(guest.positions[hydrogens[0]]-guest.positions[oxygen],
                        guest.positions[hydrogens[1]]-guest.positions[oxygen])
        normal_angle=min(_angle(normal,direction),180.-_angle(normal,direction))
        result.update(molecular_internal_angle_deg=internal,H_O_H_angle_deg=internal,
            water_bisector_tilt_from_approach_deg=_angle(direction,bisector),
            water_plane_normal_angle_from_approach_deg=normal_angle,
            water_plane_tilt_deg=90.-normal_angle)
        if mode=='acceptor_H2O_H':
            approach=_angle(-direction,guest.positions[oxygen]-guest.positions[binding])
            definition='acceptor-H-O'
        else:
            approach=_angle(-direction,bisector)
            definition='M-O-water_H_bisector' if mode=='metal_O' else 'donor_H-O-water_H_bisector'
    result.update(approach_angle_deg=approach,approach_angle_definition=definition)
    return result


def _chemical_contacts(host,guest,sites=None):
    species,carbon,oxygens,hydrogens=_molecule_roles(guest)
    if species is None:
        return []
    sites=adsorption_sites(host) if sites is None else sites
    vectors,distances=_contact_vectors(host,guest)
    guards=_base_guards(host,guest)
    contacts=[]
    for site in sites:
        anchor=site['host_anchor_index']; kind=site['site_kind']
        if site.get('exposed_top'):
            normal=np.asarray(site['surface_normal_A'])
        else:normal=None
        if normal is not None and np.min(guest.positions@normal)<site['surface_top_projection_A']-.25:
            continue
        if kind=='node_metal':
            choices=[('metal_O',oxygen) for oxygen in oxygens]
        elif kind=='framework_acceptor':
            choices=([('acceptor_CO2_C',carbon)] if species=='CO2' else
                     [('acceptor_H2O_H',hydrogen) for hydrogen in hydrogens])
        else:
            choices=[('donor_guest_O',oxygen) for oxygen in oxygens]
        for mode,binding in choices:
            distance=float(distances[binding,anchor]); direction=_unit(vectors[binding,anchor])
            if direction is None:
                continue
            if normal is not None and np.dot(direction,normal)<=1e-6:
                continue
            if kind=='node_metal' or kind=='framework_acceptor':
                angle=65. if kind=='node_metal' else 60.
                if any(np.dot(direction,_unit(v))>np.cos(np.deg2rad(angle))+1e-8 for v in site['neighbor_vectors']):
                    continue
            else:
                if np.dot(direction,site['directions'][0])<np.cos(np.deg2rad(50.))-1e-8:
                    continue
            orientation=True
            if mode in {'metal_O','donor_guest_O'}:
                if species=='CO2':
                    orientation=np.dot(_unit(guest.positions[carbon]-guest.positions[binding]),direction)>=np.cos(np.deg2rad(80. if mode=='metal_O' else 45.))-1e-8
                else:
                    bisector=_unit(guest.positions[hydrogens].mean(axis=0)-guest.positions[binding])
                    orientation=np.dot(bisector,direction)>=-1e-8
            elif mode=='acceptor_CO2_C':
                axis=_unit(guest.positions[oxygens[0]]-guest.positions[carbon])
                orientation=abs(np.dot(axis,direction))<=np.sin(np.deg2rad(30.))+1e-8
            else:
                donor=_unit(guest.positions[oxygens[0]]-guest.positions[binding])
                orientation=np.dot(donor,direction)>=np.cos(np.deg2rad(50.))-1e-8
            if not orientation:
                continue
            if mode=='metal_O':
                guard=float(covalent_radii[host.numbers[anchor]]+covalent_radii[guest.numbers[binding]]+.15)
                target=guard+.20; maximum=guard+.65; label='metal_oxygen_contact'
            elif mode in {'acceptor_H2O_H','donor_guest_O'}:
                guard=1.65; target=1.90; maximum=2.20; label='hydrogen_bond'
            else:
                guard=float(guards[binding,anchor]); target=guard+.10; maximum=guard+.60; label='nonreactive_C_acceptor_contact'
            contacts.append({'host_atom':anchor,'guest_atom':binding,'molecular_anchor_index':binding,
                'binding_mode':mode,'site_kind':kind,'coordination_heavy':site['coordination_heavy'],
                'distance_A':distance,'guard_distance_A':guard,'guard_margin_A':distance-guard,
                'target_distance_A':target,'maximum_contact_distance_A':maximum,
                'contact_kind':label,'contact_valid':bool(guard<distance<=maximum),
                'minimum_image_vector_A':vectors[binding,anchor].tolist(),
                'approach_direction_A':direction.tolist(),
                'donor_parent_index':site.get('donor_parent_index'),
                'placement_recipe':MOF_PLACEMENT_RECIPE,
                **{key:_portable_metadata(site[key]) for key in MOF_POSE_METADATA_KEYS if key in site},
                **(_molecular_orientation_metadata(host,guest,anchor,binding,mode) if guard<distance<=maximum else {})})
    return contacts


def _contact_guards(context,guest,sites=None):
    guards=_base_guards(context,guest); kinds=np.full(guards.shape,'steric_guard',dtype=object)
    for contact in _chemical_contacts(context,guest,sites):
        i,j=contact['guest_atom'],contact['host_atom']
        guards[i,j]=min(guards[i,j],contact['guard_distance_A'])
        kinds[i,j]=contact['contact_kind']
    return guards,kinds


def _placement_report(guest,distances,guards,cutoff):
    _,_,shifts=neighbor_list('ijS',guest,cutoff)
    images=int(np.any(shifts!=0,axis=1).sum()); margins=distances-guards
    return {'passed':bool(margins.min()>0 and images==0),
        'minimum_distance_A':float(distances.min()),'minimum_guard_margin_A':float(margins.min()),
        'guest_image_edges_within_cutoff':images,'cutoff_A':cutoff,
        'interpretation':'chemical-anchor molecular geometry only; adsorption energy and bulk accessibility unknown'}


def placement_gate(context,guest,cutoff=6.,*,sites=None):
    _,distances=_contact_vectors(context,guest)
    guards,_=_contact_guards(context,guest,sites)
    return _placement_report(guest,distances,guards,cutoff)


def framework_contact(host,guest,*,sites=None):
    """Chemical binding-mode contact assessment, separate from energy/QC validity."""
    if not len(host) or not len(guest):
        return {'contact_valid':False,'reason':'No framework or molecular atoms.',
                'placement_recipe':MOF_PLACEMENT_RECIPE}
    contacts=_chemical_contacts(host,guest,sites)
    if not contacts:
        return {'contact_valid':False,'reason':'No compatible chemical anchor and molecular orientation.',
                'placement_recipe':MOF_PLACEMENT_RECIPE}
    selected=min(contacts,key=lambda row:(not row['contact_valid'],
        round(abs(row['distance_A']-row['target_distance_A']),8),row['host_atom'],row['guest_atom']))
    selected=dict(selected)
    guards,_=_contact_guards(host,guest,sites)
    _,distances=_contact_vectors(host,guest)
    selected['contact_valid']=bool(selected['contact_valid'] and np.all(distances>guards))
    selected['interpretation']='chemical binding-mode initial contact; no adsorption stability claim'
    return selected


def _template_frame(guest,mode,binding):
    species,carbon,oxygens,hydrogens=_molecule_roles(guest)
    if mode=='acceptor_CO2_C':
        primary=guest.positions[oxygens[0]]-guest.positions[carbon]
    elif mode=='acceptor_H2O_H':
        primary=guest.positions[oxygens[0]]-guest.positions[binding]
    elif species=='CO2':
        primary=guest.positions[carbon]-guest.positions[binding]
    else:
        primary=guest.positions[hydrogens].mean(axis=0)-guest.positions[binding]
    alternatives=[guest.positions[i]-guest.positions[binding] for i in range(len(guest))]
    return _frame(primary,alternatives+list(np.eye(3)))


def _representative_sites(host,sites,maximum):
    """Compatibility wrapper; selection follows chemical environments, not order."""
    from .mof_site_selection import representative_mof_sites
    return representative_mof_sites(host)

def _bounded_orientation_selection(buckets,maximum):
    """Family and approach-angle coverage precede extra sites/azimuths."""
    candidates=[]
    for index in range(max((len(bucket) for bucket in buckets),default=0)):
        candidates.extend(bucket[index] for bucket in buckets if index<len(bucket))
    families={}
    for row in candidates:
        angle=(row.get('requested_approach_angle_deg') if row.get('requested_approach_angle_deg') is not None
               else row.get('requested_water_bisector_tilt_deg'))
        families.setdefault(row['binding_mode'],{}).setdefault(angle,[]).append(row)
    strata=[]
    for index in range(max((len(angles) for angles in families.values()),default=0)):
        for angles in families.values():
            if index<len(angles):
                rows=list(angles.values())[index]
                anchors={}
                for row in rows:anchors.setdefault(row['host_anchor_index'],[]).append(row)
                queue=[]
                for offset in range(max((len(values) for values in anchors.values()),default=0)):
                    queue.extend(values[offset] for values in anchors.values() if offset<len(values))
                strata.append(queue)
    selected=[]
    for index in range(max((len(rows) for rows in strata),default=0)):
        for rows in strata:
            if index<len(rows):selected.append(rows[index])
            if len(selected)>=maximum:return selected
    return selected


def _molecular_site_buckets(host,species,site,template,validation_sites):
    from scipy.spatial.transform import Rotation
    import warnings
    _,carbon,oxygens,hydrogens=_molecule_roles(template)
    buckets=[];seen=set()
    anchor=site['host_anchor_index'];kind=site['site_kind']
    if kind=='node_metal':mode,binding='metal_O',oxygens[0]
    elif kind=='framework_acceptor':
        mode,binding=('acceptor_CO2_C',carbon) if species=='CO2' else ('acceptor_H2O_H',hydrogens[0])
    else:mode,binding='donor_guest_O',oxygens[0]
    if mode=='metal_O':distance=covalent_radii[host.numbers[anchor]]+covalent_radii[template.numbers[binding]]+.35
    elif mode in {'acceptor_H2O_H','donor_guest_O'}:distance=1.90
    else:distance=_base_guards(host,template)[binding,anchor]+.10
    intrinsic=_template_frame(template,mode,binding)
    for direction in site['directions']:
        bucket=[]
        tangent=_frame(direction,list(site['local_frame'].T)+list(host.cell.array))
        if mode=='metal_O' and species=='CO2':
            approaches=(130.,110.,150.); azimuths=(0.,120.,240.)
        elif mode=='metal_O' and species=='H2O':
            approaches=(55.,90.,30.,0.); azimuths=(0.,120.,240.)
        else:
            approaches=(0.,);azimuths=(0.,120.,240.) if species=='H2O' else ((0.,60.,120.) if mode=='acceptor_CO2_C' else (0.,))
        for azimuth in azimuths:
            radians=np.deg2rad(azimuth)
            side=np.cos(radians)*tangent[:,1]+np.sin(radians)*tangent[:,2]
            for approach in approaches:
                if mode=='metal_O' and species=='CO2':
                    tilt=np.deg2rad(180.-approach)
                    primary=np.cos(tilt)*direction+np.sin(tilt)*side
                    target_frame=_frame(primary,[np.cross(direction,side)])
                elif mode=='metal_O' and species=='H2O':
                    tilt=np.deg2rad(approach)
                    primary=np.cos(tilt)*direction+np.sin(tilt)*np.cross(direction,side)
                    target_frame=_frame(primary,[side])
                elif mode=='acceptor_CO2_C':target_frame=_frame(side,[direction])
                else:target_frame=_frame(direction,[side])
                rotation=target_frame@intrinsic.T
                placed=template.copy();placed.positions=template.positions@rotation.T
                placed.positions+=host.positions[anchor]+direction*distance-placed.positions[binding]
                if site.get('exposed_top') and np.min(placed.positions@np.asarray(site['surface_normal_A'])) < site['surface_top_projection_A']-1e-6:
                    continue
                _,distances=_contact_vectors(host,placed)
                guards,_=_contact_guards(host,placed,validation_sites)
                gate=_placement_report(placed,distances,guards,6.)
                if not gate['passed']:continue
                contact=next((row for row in _chemical_contacts(host,placed,validation_sites)
                    if row['host_atom']==anchor and row['guest_atom']==binding and row['binding_mode']==mode and row['contact_valid']),None)
                if contact is None:continue
                fractional=(placed.get_center_of_mass()@np.linalg.inv(host.cell.array)).tolist()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',UserWarning)
                    euler=Rotation.from_matrix(rotation).as_euler('xyz',degrees=True).tolist()
                identity=(anchor,mode,tuple(np.round(direction,8)),round(azimuth,8),approach)
                if identity in seen:continue
                seen.add(identity)
                orientation=_molecular_orientation_metadata(host,placed,anchor,binding,mode)
                bucket.append({'fractional_center':fractional,'rotation_deg':euler,**gate,
                    'placement_recipe':MOF_PLACEMENT_RECIPE,'framework_contact':contact,
                    'host_anchor_index':anchor,'guest_contact_index':binding,'molecular_anchor_index':binding,
                    'binding_mode':mode,'site_kind':kind,'approach_direction_A':direction.tolist(),
                    'local_frame':site['local_frame'].tolist(),'azimuth_local_deg':azimuth,
                    'requested_approach_angle_deg':approach if species=='CO2' and mode=='metal_O' else None,
                    'requested_water_bisector_tilt_deg':approach if species=='H2O' and mode=='metal_O' else None,
                    'orientation_sampling_scope':'initial geometry hypotheses; not an energetic ranking',
                    **{key:_portable_metadata(site[key]) for key in MOF_POSE_METADATA_KEYS if key in site},**orientation})
        if bucket:buckets.append(bucket)
    return buckets


def pore_candidates(host,species,grid=4,maximum=12,*,include_equivalent_members=False):
    """Sample representative chemical environments with molecular clash gates.

    Whole-molecule orientation varies; internal neutral CO2/H2O geometry is
    retained. An obstructed representative can use an equivalent member of
    its own chemical/spatial group without weakening the placement checks.
    """
    from .mof_site_selection import representative_mof_sites
    from .mof_surface_sites import is_layered_surface
    validate_host(host)
    if grid not in range(2,9) or maximum<1:
        raise ValueError('Grid must be 2..8 and maximum positive.')
    if type(include_equivalent_members) is not bool:
        raise ValueError('Equivalent-member sampling must be explicitly enabled or disabled.')
    all_sites=adsorption_sites(host)
    representatives=representative_mof_sites(host)
    by_anchor={site['host_anchor_index']:site for site in all_sites}
    template=guest_at(host,species)
    buckets=[]
    scaled=host.get_scaled_positions(wrap=False)
    axes=(0,1) if is_layered_surface(host) else tuple(np.flatnonzero(host.pbc))
    canonical=scaled.copy()
    canonical[:,list(axes)]%=1.
    for representative in representatives:
        anchor=representative['host_anchor_index']
        members=[index for index in representative['represented_anchor_indices']
                 if index!=anchor and index in by_anchor]
        def fallback_key(index):
            _,distance=find_mic(host.positions[index]-host.positions[anchor],host.cell,
                                pbc=[axis in axes for axis in range(3)])
            return (round(float(distance),6),tuple(np.round(canonical[index],8)))
        members.sort(key=fallback_key)
        for index in [anchor]+members:
            site=dict(representative)
            if index!=anchor:
                site.update(by_anchor[index])
                site['coordination_distances_A']=sorted(float(np.linalg.norm(vector))
                    for _,vector,_ in _environments(host)[index])
            current=_molecular_site_buckets(host,species,site,template,all_sites)
            if current:
                buckets.extend(current)
                if not include_equivalent_members:
                    break
    return _bounded_orientation_selection(buckets,maximum)

def framework_graph(atoms):
    """Declared radii graph with periodic multiplicity and component cycle rank.

    Atom identities and edge counts are independent of per-atom image wrapping.
    Cutoff sensitivity is reported conservatively by endpoint comparison.
    """
    if not len(atoms):
        return {"edge_multiplicity": {}, "component_size_periodic_rank": [], "H_parents": {},
                "criterion": "1.2 covalent radii sum; H contacts <1.25 A; geometry heuristic"}
    cutoffs = 1.2 * covalent_radii[atoms.numbers]
    ii, jj, shifts, dd = neighbor_list("ijSd", atoms, cutoffs)
    edges = set()
    for i, j, s, d in zip(ii, jj, shifts, dd):
        if (atoms[i].symbol == "H" or atoms[j].symbol == "H") and d >= 1.25:
            continue
        edge = (int(i), int(j), tuple(int(v) for v in s))
        reverse = (int(j), int(i), tuple(int(-v) for v in s))
        edges.add(min(edge, reverse))
    counts = Counter((i, j) for i, j, _ in edges)
    adjacency = {i: [] for i in range(len(atoms))}
    for i, j, s in edges:
        adjacency[i].append((j, np.array(s)))
        adjacency[j].append((i, -np.array(s)))
    seen, components = set(), []
    for root in adjacency:
        if root in seen:
            continue
        assigned, todo, cycles = {root: np.zeros(3, int)}, [root], []
        seen.add(root)
        while todo:
            i = todo.pop()
            for j, s in adjacency[i]:
                wanted = assigned[i] + s
                if j in assigned:
                    cycles.append(wanted - assigned[j])
                else:
                    assigned[j] = wanted
                    seen.add(j)
                    todo.append(j)
        rank = int(np.linalg.matrix_rank(np.asarray(cycles, float))) if cycles else 0
        components.append([len(assigned), rank])
    return {"edge_multiplicity": {f"{i}:{j}": v for (i, j), v in sorted(counts.items())},
            "component_size_periodic_rank": sorted(components), "H_parents": h_parents(atoms),
            "criterion": "1.2 covalent radii sum; H contacts <1.25 A; geometry heuristic"}



def ni_coordination_framework_graph(atoms):
    """Declared radii graph with periodic multiplicity and component cycle rank.

    Atom identities and edge counts are independent of per-atom image wrapping.
    Cutoff sensitivity is reported conservatively by endpoint comparison.
    """
    if not len(atoms):
        return {"edge_multiplicity": {}, "component_size_periodic_rank": [], "H_parents": {},
                "criterion": "Ni-N/O <2.6 A; other covalent1.2r; bridged Ni-Ni auxiliary; H <1.25 A"}
    sy = np.array(atoms.get_chemical_symbols())
    radii = covalent_radii[atoms.numbers]
    limits = 1.2 * (radii[:,None] + radii[None,:])
    ni = sy == "Ni"
    donors = np.isin(sy, ["N", "O"])
    limits[(ni[:,None] & donors[None,:]) | (donors[:,None] & ni[None,:])] = 2.6
    distances = atoms.get_all_distances(mic=True)
    donor_sets = {int(i):set(np.flatnonzero(donors & (distances[i] < 2.6))) for i in np.flatnonzero(ni)}
    shortest = min(np.linalg.norm(np.array(t) @ atoms.cell.array)
        for t in __import__('itertools').product((-1,0,1),repeat=3) if any(t))
    ii, jj, shifts, dd = neighbor_list("ijSd", atoms, float(np.max(limits)))
    edges = set()
    for i, j, s, d in zip(ii, jj, shifts, dd):
        if d >= limits[i,j]:
            continue
        # Retained N/O bridges define these Ni clusters. Raw Ni-Ni proximity
        # remains in the separately reported strict graph, not a covalent bond.
        if (i != j and ni[i] and ni[j] and shortest > 5.2
                and donor_sets[int(i)] & donor_sets[int(j)]):
            continue
        if (atoms[i].symbol == "H" or atoms[j].symbol == "H") and d >= 1.25:
            continue
        edge = (int(i), int(j), tuple(int(v) for v in s))
        reverse = (int(j), int(i), tuple(int(-v) for v in s))
        edges.add(min(edge, reverse))
    counts = Counter((i, j) for i, j, _ in edges)
    adjacency = {i: [] for i in range(len(atoms))}
    for i, j, s in edges:
        adjacency[i].append((j, np.array(s)))
        adjacency[j].append((i, -np.array(s)))
    seen, components = set(), []
    for root in adjacency:
        if root in seen:
            continue
        assigned, todo, cycles = {root: np.zeros(3, int)}, [root], []
        seen.add(root)
        while todo:
            i = todo.pop()
            for j, s in adjacency[i]:
                wanted = assigned[i] + s
                if j in assigned:
                    cycles.append(wanted - assigned[j])
                else:
                    assigned[j] = wanted
                    seen.add(j)
                    todo.append(j)
        rank = int(np.linalg.matrix_rank(np.asarray(cycles, float))) if cycles else 0
        components.append([len(assigned), rank])
    return {"edge_multiplicity": {f"{i}:{j}": v for (i, j), v in sorted(counts.items())},
            "component_size_periodic_rank": sorted(components), "H_parents": h_parents(atoms),
            "criterion": "Ni-N/O <2.6 A; other covalent1.2r; bridged Ni-Ni auxiliary; H <1.25 A"}


def h_parents(atoms):
    d = atoms.get_all_distances(mic=True)
    hetero = [i for i, a in enumerate(atoms) if a.symbol in {"C", "N", "O"}]
    return {str(i): [j for j in hetero if d[i, j] < 1.25]
            for i, a in enumerate(atoms) if a.symbol == "H"}


def endpoint_qc(initial, final, host_n, groups, *, framework_policy="strict_radius_v1"):
    if not (np.array_equal(initial.numbers, final.numbers) and np.array_equal(initial.cell, final.cell)
            and np.array_equal(initial.pbc, final.pbc) and fixed_indices(initial) == fixed_indices(final)
            and neutral_metadata(initial) == neutral_metadata(final)):
        raise ValueError("Atom, cell, PBC or constraint contract changed.")
    fixed = fixed_indices(initial)
    fixed_ok = not fixed or np.array_equal(initial.positions[fixed], final.positions[fixed])
    old, new = framework_graph(initial[:host_n]), framework_graph(final[:host_n])
    framework_ok = old == new
    if framework_policy not in {"strict_radius_v1", "ni_coordination_v2"}:
        raise ValueError("Unknown framework QC policy")
    if framework_policy == "ni_coordination_v2":
        coordination_old = ni_coordination_framework_graph(initial[:host_n])
        coordination_new = ni_coordination_framework_graph(final[:host_n])
        framework_ok = coordination_old == coordination_new
    parents = h_parents(final)
    d = final.get_all_distances(mic=True)
    chemistry, contacts, metal_contacts = {}, [], []
    nonmetals = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Se", "Br", "Kr", "Te", "I", "Xe"}
    for name, indices in groups.items():
        formula = final[indices].get_chemical_formula()
        context = [i for i in range(len(final)) if i not in indices]
        if formula == "CO2":
            c = next(i for i in indices if final[i].symbol == "C")
            oo = [i for i in indices if final[i].symbol == "O"]
            bonds = [float(d[c, j]) for j in oo]
            angle = float(final.get_angle(oo[0], c, oo[1], mic=True))
            new_bonds = [j for j in context if
                         (final[j].symbol in {"O", "N"} and d[c, j] < 1.7) or
                         (final[j].symbol == "H" and min(d[i, j] for i in indices) < 1.25)]
            intact = all(1.05 < b < 1.5 for b in bonds) and angle > 155 and not new_bonds
        elif formula == "H2O":
            o = next(i for i in indices if final[i].symbol == "O")
            hh = [i for i in indices if final[i].symbol == "H"]
            bonds = [float(d[o, j]) for j in hh]
            angle = float(final.get_angle(hh[0], o, hh[1], mic=True))
            new_bonds = [j for j in hh if parents[str(j)] != [o]]
            new_bonds += [j for j in context if final[j].symbol == "H" and d[o, j] < 1.25]
            intact = all(.8 < b < 1.25 for b in bonds) and 85 < angle < 125 and not new_bonds
        else:
            raise ValueError("Invalid molecule group: " + formula)
        chemistry[name] = {"formula": formula, "intact": bool(intact), "bonds_A": bonds,
                           "angle_deg": angle, "transferred_or_new_covalent_indices": new_bonds}
        for i in indices:
            for j in context:
                if j < host_n and final[j].symbol not in nonmetals and d[i, j] < 1.2 * (
                        covalent_radii[final.numbers[i]] + covalent_radii[final.numbers[j]]):
                    metal_contacts.append({"guest_atom": int(i), "host_atom": int(j),
                                           "host_element": final[j].symbol, "distance_A": float(d[i, j])})
                threshold = max(.65 * (covalent_radii[final.numbers[i]] + covalent_radii[final.numbers[j]]), .8)
                if d[i, j] < threshold or (final[i].symbol in {"C", "N", "O"} and
                    final[j].symbol in {"C", "N", "O"} and
                    d[i, j] < 1.2 * (covalent_radii[final.numbers[i]] + covalent_radii[final.numbers[j]])):
                    contacts.append([int(i), int(j), float(d[i, j])])
    # Covers lattice self contacts too, unlike a diagonal-masked MIC matrix.
    _, _, short = neighbor_list("ijd", final, .65)
    images_ok = True
    for idx in groups.values():
        _, _, shifts = neighbor_list("ijS", final[idx], 6.)
        images_ok = images_ok and not bool(np.any(shifts != 0))
    qualified = fixed_ok and framework_ok and all(r["intact"] for r in chemistry.values()) and not contacts and not len(short) and images_ok
    framework_contacts = {}
    if host_n > 0:
        for name, indices in groups.items():
            report = framework_contact(final[:host_n], final[indices])
            before = framework_contact(initial[:host_n], initial[indices])
            report['initial_binding_mode'] = before.get('binding_mode')
            report['binding_mode_retained'] = bool(before.get('contact_valid') and report.get('contact_valid')
                and before.get('binding_mode') == report.get('binding_mode')
                and before.get('host_atom') == report.get('host_atom')
                and before.get('guest_atom') == report.get('guest_atom'))
            framework_contacts[name] = report
    adsorption_retained = (all(row.get('contact_valid', False) for row in framework_contacts.values())
                           if framework_contacts else None)
    return {"qualified": bool(qualified), "fixed_coordinates_retained": bool(fixed_ok),
            "strict_framework_graph_unchanged": old == new, "framework_initial": old,
            "framework_final": new, "chemistry": chemistry, "flagged_contacts": contacts,
            "guest_metal_coordination_contacts": metal_contacts, "all_H_CNO_parents": parents,
            "framework_contacts": framework_contacts, "adsorption_contact_retained": adsorption_retained,
            "adsorption_contact_assessment": ("chemical_anchor_geometry" if framework_contacts else "not_applicable_host_or_gas_reference"),
            "severe_periodic_overlap_edges": len(short), "guest_image_isolated": images_ok,
            "interpretation": "conservative distance/QC gate; graph changes require review, not a reaction assignment",
            **({"framework_qc_policy": framework_policy,
                "coordination_aware_framework_unchanged": bool(framework_ok),
                "framework_coordination_initial": coordination_old,
                "framework_coordination_final": coordination_new,
                "raw_radius_changes_preserved_for_review": old != new}
               if framework_policy == "ni_coordination_v2" else {})}
