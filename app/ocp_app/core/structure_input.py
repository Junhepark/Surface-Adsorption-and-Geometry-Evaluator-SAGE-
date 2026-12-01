"""Identify uploads and reject unrelated constraint sidecars before calculation.

Surface engines retain their existing relaxation policies. A sidecar produced
here is an input audit record, never an instruction to replace those policies.
"""
from pathlib import Path
import hashlib
import json
import uuid

import numpy as np
from ase.io import read, write

POLICY = 'audit_only_existing_SAGE_relaxation_policy'


def upload_signature(uploaded):
    data=uploaded.getvalue()
    return (uploaded.name,len(data),hashlib.sha256(data).hexdigest())


def structure_identity(atoms):
    return {'n_atoms':len(atoms),'numbers':atoms.numbers.tolist(),'positions_A':atoms.positions.tolist(),
            'cell_A':atoms.cell.array.tolist(),'pbc':atoms.pbc.tolist()}


def validate_constraint_sidecar(path, atoms):
    path=Path(path)
    sidecar=path.with_suffix('.constraints.json')
    if not sidecar.exists():
        return None
    try:
        payload=json.loads(sidecar.read_text(encoding='utf-8'))
        if (payload.get('schema')!=1 or payload.get('constraint_policy')!=POLICY
            or payload.get('source_sha256')!=hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError('missing or mismatched source fingerprint / constraint policy')
        saved=payload['structure'];current=structure_identity(atoms)
        for key in ['n_atoms','numbers','pbc']:
            if saved[key]!=current[key]:raise ValueError('atom identity/order or PBC mismatch')
        for key in ['positions_A','cell_A']:
            arr=np.asarray(saved[key],dtype=float);expected=np.asarray(current[key])
            if arr.shape!=expected.shape or not np.isfinite(arr).all() or not np.allclose(arr,expected,atol=1e-8,rtol=0):
                raise ValueError('coordinates/cell mismatch')
        indices=payload['fixed_indices']
        if not isinstance(indices,list) or len(set(indices))!=len(indices) or any(type(i)is not int or not 0<=i<len(atoms) for i in indices):
            raise ValueError('invalid fixed atom indices')
        return {'path':str(sidecar),'validated':True,'constraint_policy':POLICY,'fixed_indices_recorded':indices}
    except (ValueError,TypeError,KeyError,AttributeError) as error:
        raise ValueError('Constraint sidecar does not match this structure; preserved without applying: '+str(sidecar)+' ('+str(error)+')') from error


def read_structure_input(path):
    atoms=read(path)
    audit=validate_constraint_sidecar(path,atoms)
    if audit is not None:atoms.info['input_constraint_sidecar_audit']=audit
    return atoms


def write_calculation_input(atoms, uploads):
    """Create a distinct CIF/audit pair; never touch uploads/slab.cif or its sidecar."""
    folder=Path(uploads)/('input_'+uuid.uuid4().hex)
    folder.mkdir(parents=True,exist_ok=False)
    path=folder/'slab.cif'
    write(path,atoms,format='cif')
    persisted=read(path)
    if not np.array_equal(persisted.numbers,atoms.numbers):
        raise ValueError('CIF round trip changed atom identities/order; input retained for inspection')
    from ase.constraints import FixAtoms
    fixed=sorted({int(i)for c in atoms.constraints if isinstance(c,FixAtoms) for i in c.get_indices()})
    payload={'schema':1,'constraint_policy':POLICY,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'structure':structure_identity(persisted),'fixed_indices':fixed,
             'constraints_recorded':[c.todict()for c in atoms.constraints]}
    path.with_suffix('.constraints.json').write_text(json.dumps(payload,indent=2,default=lambda x:x.tolist()),encoding='utf-8')
    read_structure_input(path)
    return path
