"""Resumable neutral ODAC host/guest cycles using cached local UMA weights.

Ports the campaign's explicit load_predict_unit/BFGS and matched-fragment
cycle into a reusable API. No network, cell optimization or task fallback.
Every resumed state is hash-verified; a new optimizer segment retains logs.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import hashlib
import json
import os
import shutil
import time
import uuid

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write
from ase.optimize import BFGS

from .mof_geometry import (LIMITS, clean_copy, endpoint_qc, fingerprint, fixed_indices,
                           guest_at, neutral_metadata, placement_gate, validate_host)
from .uma_runtime import serialized_calculation, _supported_keywords

SCHEMA = 2


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, value):
    """Atomic replace; JSON never contains NaN or NumPy-specific scalars."""
    path = Path(path)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("x", encoding="utf-8") as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pack(atoms):
    result = {"numbers": atoms.numbers.tolist(), "positions": atoms.positions.tolist(),
            "cell": atoms.cell.tolist(), "pbc": atoms.pbc.tolist(), "fixed": fixed_indices(atoms),
            "calculation_metadata": neutral_metadata(atoms)}
    if atoms.info.get('mof_surface_scope'):
        result['geometry_scope'] = deepcopy(atoms.info['mof_surface_scope'])
    return result


def unpack(record):
    atoms = Atoms(numbers=record["numbers"], positions=record["positions"],
                  cell=record["cell"], pbc=record["pbc"])
    if record["fixed"]:
        atoms.set_constraint(FixAtoms(indices=record["fixed"]))
    info = record.get("calculation_metadata", {})
    if not isinstance(info, dict) or set(info) - {"charge", "spin"}:
        raise ValueError("Unsupported serialized calculator metadata.")
    atoms.info.update(info)
    atoms.info.update(neutral_metadata(atoms))
    if record.get('geometry_scope'):
        atoms.info['mof_surface_scope'] = deepcopy(record['geometry_scope'])
    return atoms


@dataclass(frozen=True)
class MOFSettings:
    checkpoint: str
    device: str = "cpu"
    fmax: float = .05
    steps: int = 180
    maxstep: float = .02
    wall_seconds: float = 1800.
    neutral_confirmed: bool = False
    # Same lock used by the existing bounded campaign. No lock override on CUDA.
    gpu_lock: str = "/home/junhee/sage_campaigns/.campaign_gpu.lock"

    def validate(self):
        if not self.neutral_confirmed:
            raise ValueError("Confirm a neutral host with no charge/redox/electrolyte interpretation.")
        if self.device not in {"cpu", "cuda"} or not Path(self.checkpoint).is_file():
            raise ValueError("Select cpu/cuda and an existing local checkpoint file.")
        if not (.001 <= self.fmax <= .1 and 1 <= self.steps <= 2000 and
                .001 <= self.maxstep <= .05 and 1 <= self.wall_seconds <= 7200):
            raise ValueError("Invalid bounded relaxation settings.")


@contextmanager
def file_lock(path):
    """Linux advisory lock: process death releases it; never remove another lock."""
    import fcntl
    with Path(path).open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another calculation owns this lock: " + str(path)) from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _mof_inference_mode():
    """Keep the unmerged FP32 path under its actual installed preset name.

    fairchem 2.13 calls this profile 'default'; 2.23 calls it 'batch'.
    Never substitute the newer merged/compiled default or a TF32 turbo mode.
    """
    from fairchem.core.units.mlip_unit.api.inference import NAME_TO_INFERENCE_SETTING
    expected = {"tf32": False, "activation_checkpointing": True, "merge_mole": False,
                "compile": False, "external_graph_gen": False, "internal_graph_gen_version": 2}
    for name in ("batch", "default"):
        profile = NAME_TO_INFERENCE_SETTING.get(name)
        if profile is not None and all(getattr(profile, key, None) == value for key, value in expected.items()):
            return name
    raise RuntimeError("This fairchem version has no compatible unmerged FP32 MOF inference profile.")


def create_calculator(settings, expected_sha):
    """Only the existing checkpoint is opened; no named-model download API."""
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    if sha(settings.checkpoint) != expected_sha:
        raise ValueError("Checkpoint changed since preparation.")
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no implicit CPU fallback.")
    torch.manual_seed(0)
    inference_mode = _mof_inference_mode()
    seed_options = _supported_keywords(pretrained_mlip.load_predict_unit, {"seed": 0})
    from .uma_runtime import resident_predictor_for_mof
    predictor = resident_predictor_for_mof(expected_sha, settings.device, inference_mode)
    if predictor is None:
        predictor = pretrained_mlip.load_predict_unit(
            settings.checkpoint, inference_settings=inference_mode, device=settings.device, workers=1, **seed_options)
    if "odac" not in predictor.dataset_to_tasks:
        raise ValueError("Checkpoint has no ODAC head.")
    cutoff = float(predictor.model.module.backbone.cutoff)
    if cutoff != 6.:
        raise ValueError("This validated placement contract requires cutoff 6 A.")
    calc = FAIRChemCalculator(predictor, task_name="odac")
    calc.sage_mof_identity = {"checkpoint_sha256": expected_sha, "task": "odac", "settings": inference_mode,
                              "device": settings.device, "seed": 0, "cutoff_A": cutoff,
                              "fairchem_core": metadata.version("fairchem-core"), "energy_kind": "electronic"}
    return calc


def geometry_scope(host):
    """Explicitly distinguish a verified external slab from a periodic pore."""
    prepared = host.info.get('mof_preparation', {})
    if not isinstance(prepared, dict):
        return {'geometry': 'unreviewed_mof', 'host_atom_count': len(host)}
    if prepared.get('route') == 'layered_surface':
        required = ('normal_cartesian', 'top_layer_indices', 'bottom_layer_indices',
                    'atom_layer_indices', 'layer_count', 'vacuum_A', 'chemical_cut_verified')
        if any(name not in prepared for name in required):
            return {'geometry': 'unreviewed_layered_surface', 'host_atom_count': len(host)}
        return {'geometry': 'layered_surface', 'host_atom_count': len(host),
            'normal_cartesian': list(prepared['normal_cartesian']),
            'top_layer_indices': list(prepared['top_layer_indices']),
            'bottom_layer_indices': list(prepared['bottom_layer_indices']),
            'atom_layer_indices': list(prepared['atom_layer_indices']),
            'layer_count': prepared['layer_count'], 'vacuum_A': prepared['vacuum_A'],
            'chemical_cut_verified': prepared['chemical_cut_verified'],
            'model_surface_accuracy_validated': False,
            'interpretation': 'neutral whole-sheet MOF slab exploration; no electrolyte or potential assignment'}
    return {'geometry': 'external_surface_review' if prepared.get('route') == 'external_surface'
            else 'periodic_pore', 'host_atom_count': len(host)}


def prepare_run(host, placements, output_root, settings, *, source_label="uploaded host"):
    """Each placement has species/fractional_center/rotation; up to three guests.

    source_label preserves user terminology verbatim, e.g. Ni-HAB is never
    silently relabeled as the campaign's NiHIB model.
    """
    settings.validate()
    validate_host(host)
    scope = geometry_scope(host)
    preparation = deepcopy(host.info.get('mof_preparation'))
    if not 1 <= len(placements) <= 3:
        raise ValueError("Select 1..3 explicit CO2/H2O guests.")
    host = clean_copy(host)
    complex_atoms, groups, gas_inputs, gates = host.copy(), {}, {}, {}
    for i, item in enumerate(placements):
        guest = guest_at(host, item["species"], item["fractional_center"], item.get("rotation", (0, 0, 0)))
        name = f"guest_{i}_{item['species']}"
        gate = placement_gate(complex_atoms, guest)
        if not gate["passed"]:
            raise ValueError(f"{name} insertion/image gate failed: {gate}")
        groups[name] = list(range(len(complex_atoms), len(complex_atoms) + len(guest)))
        complex_atoms.extend(guest)
        # The independent reference uses the same cell and orientation. An
        # arbitrary default rotation can put CO2 across a short periodic axis
        # even when the explicitly placed complex passes its image gate.
        gas_inputs[name] = pack(guest_at(host, item["species"], rotation=item.get("rotation", (0, 0, 0))))
        gates[name] = gate
    limits = deepcopy(LIMITS)
    if scope['geometry'] == 'layered_surface':
        limits.update(scope='neutral fixed-cell molecular CO2/H2O on a whole-sheet MOF slab',
            accessibility='exposed representative surface sites; global transport not established',
            model_surface_accuracy_validated=False)
    plan = {"schema": SCHEMA, "settings": asdict(settings), "checkpoint_sha256": sha(settings.checkpoint),
            "source_label": str(source_label), "host": pack(host), "complex": pack(complex_atoms),
            "gas_inputs": gas_inputs, "groups": groups, "placements": placements, "initial_gates": gates,
            "geometry_scope": scope, "surface_preparation": preparation,
            "limits": limits, "code_sha256": {p.name: sha(p) for p in
                       [Path(__file__), Path(__file__).with_name('mof_geometry.py'),
                        Path(__file__).with_name('mof_preparation.py'),
                        Path(__file__).with_name('mof_surface.py'),
                        Path(__file__).with_name('mof_surface_sites.py'),
                        Path(__file__).with_name('mof_site_selection.py')] if p.is_file()}}
    plan["framework_qc_policy"] = "ni_coordination_v2"
    key = digest(plan)
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    # Registry and create are one transaction: no second run races this check.
    with file_lock(output_root / ".registry.lock"):
        for p in output_root.glob("mof_*/manifest.json"):
            if load(p).get("request_hash") == key:
                return p.parent, False
        run = output_root / ("mof_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:12])
        run.mkdir(exist_ok=False)
        save(run / "manifest.json", {**plan, "request_hash": key, "UTC": now()})
        save(run / "status.json", {"phase": "prepared", "UTC": now(), "request_hash": key})
    return run, True


def verify_manifest(run):
    plan = load(run / "manifest.json")
    body = {k: v for k, v in plan.items() if k not in {"request_hash", "UTC"}}
    if digest(body) != plan["request_hash"] or plan["schema"] != SCHEMA:
        raise ValueError("Run manifest was modified or is incompatible.")
    for name, value in plan["code_sha256"].items():
        if sha(Path(__file__).with_name(name)) != value:
            raise ValueError("Run was prepared with different code; preserve it and prepare a new run.")
    return plan


def verify_files(directory, hashes):
    if not all((directory / name).is_file() and sha(directory / name) == value for name, value in hashes.items()):
        raise ValueError("Saved calculation artifact hash mismatch: " + str(directory))


def seal_file(path, request_hash):
    save(path.with_suffix(".integrity.json"), {"schema": SCHEMA, "sha256": sha(path),
                                              "request_hash": request_hash})


def verify_seal(path, request_hash):
    seal = path.with_suffix(".integrity.json")
    if not seal.is_file():
        raise ValueError("Unsealed calculation metadata preserved; cannot reuse: " + str(path))
    record = load(seal)
    if (record.get("schema") != SCHEMA or record.get("request_hash") != request_hash
            or record.get("sha256") != sha(path)):
        raise ValueError("Saved calculation metadata checksum mismatch: " + str(path))


def publication_path(path):
    return path.with_suffix(".publication.json")


def publication_payload(path, request_hash):
    """Read the atomic write-ahead envelope, never bless an orphan JSON file."""
    journal = publication_path(path)
    if not journal.is_file():
        raise ValueError("No publication envelope; metadata cannot be automatically recovered: " + str(path))
    intent = load(journal)
    payload = intent.get("payload")
    if (intent.get("schema") != SCHEMA or intent.get("request_hash") != request_hash
            or intent.get("file_name") != path.name or not isinstance(payload, dict)
            or digest(payload) != intent.get("payload_sha256")):
        raise ValueError("Publication envelope is inconsistent: " + str(path))
    if path.exists() and digest(load(path)) != intent["payload_sha256"]:
        raise ValueError("Published metadata differs from its publication envelope: " + str(path))
    return payload


def preserve_publication(path):
    """Keep exact interrupted projections and their envelope before recovery."""
    archive = path.parent / "publication_archives" / uuid.uuid4().hex
    archive.mkdir(parents=True, exist_ok=False)
    entries = []
    for source in [path, path.with_suffix(".integrity.json"), publication_path(path)]:
        if source.is_file():
            target = archive / source.name
            shutil.copy2(source, target)
            if sha(source) != sha(target):
                raise ValueError("Interrupted metadata archive verification failed.")
            entries.append({"file": source.name, "sha256": sha(target)})
    save(archive / "receipt.json", {"UTC": now(), "files": entries})


def publish_metadata(path, payload, request_hash, *, recovery=False):
    """Atomic envelope is durable before its JSON/seal projections are written.

    The envelope stays immutable. A retry reconstructs and validates its payload
    from independent sources, then rewrites only the projections. Every recovery
    preserves the old projections/envelope, including repeated write failures.
    """
    journal = publication_path(path)
    if journal.exists():
        if digest(publication_payload(path, request_hash)) != digest(payload):
            raise ValueError("Reconstructed metadata differs from the publication intent.")
    else:
        if recovery:
            raise ValueError("Recovery requires a valid publication envelope.")
        save(journal, {"schema": SCHEMA, "request_hash": request_hash, "file_name": path.name,
                       "payload_sha256": digest(payload), "payload": payload})
    if recovery:
        preserve_publication(path)
    save(path, payload)
    seal_file(path, request_hash)


def load_checkpoint(path, initial, identity, settings):
    saved = load(path)
    payload = {k: v for k, v in saved.items() if k != "payload_sha256"}
    if (digest(payload) != saved.get("payload_sha256") or saved.get("identity") != identity
            or saved.get("input_hash") != fingerprint(initial)
            or digest(saved["geometry"]) != saved.get("geometry_sha256")):
        raise ValueError("Resume checkpoint metadata/input/geometry mismatch.")
    if (type(saved.get("steps")) is not int or not 0 <= saved["steps"] <= settings.steps
            or not all(np.isfinite(saved[k]) for k in ("energy_eV", "fmax_mobile_eV_A", "fmax_raw_eV_A"))):
        raise ValueError("Invalid checkpoint energy/force/step metadata.")
    return saved


def job_specifications(plan):
    host, z = unpack(plan["host"]), unpack(plan["complex"])
    return [("host", host, len(host), {}), *[("gas_" + k, unpack(v), 0,
            {k: list(range(len(v["numbers"])))}) for k, v in plan["gas_inputs"].items()],
            ("complex", z, len(host), plan["groups"])]


def fragment_specifications(z, host_n, groups):
    return [("frozen_host", clean_copy(z[:host_n]), host_n, {}),
            *[("frozen_guest_" + name, clean_copy(z[idx]), 0, {name: list(range(len(idx)))})
              for name, idx in groups.items()]]


def _endpoint_qc_for_run(run, initial, atoms, host_n, groups):
    # Legacy manifests retain their exact historical QC, checkpoint settings
    # and publication payload. New policy participates in the request hash.
    policy = load(Path(run) / "manifest.json").get("framework_qc_policy", "strict_radius_v1")
    return endpoint_qc(initial, atoms, host_n, groups, framework_policy=policy)


def verified_result(run, name, initial, host_n, groups, settings, identity=None, *, require_seal=True):
    """Verify metadata as well as bytes before either resume or completed reuse.

    Independent seals catch partial/accidental edits. Energy, geometry, forces
    and QC are additionally cross-checked against the terminal checkpoint and
    exported artifacts. A mismatch is refused without rewriting these files.
    """
    root = run / name
    plan = load(run / "manifest.json")
    if require_seal:
        verify_seal(root / "result.json", plan["request_hash"])
    record = publication_payload(root / "result.json", plan["request_hash"])
    required = {"geometry.json", "geometry.extxyz", "geometry.cif", "geometry.sidecar.json",
                "forces_eV_A.npy", "checkpoint.json"}
    if set(record["artifacts"]) != required:
        raise ValueError("Incomplete/unexpected artifact manifest: " + name)
    verify_files(root, record["artifacts"])
    model = record["identity"]
    if (record.get("schema") != SCHEMA or record.get("request_hash") != plan["request_hash"]
            or record["input_hash"] != fingerprint(initial) or (identity is not None and model != identity)
            or model.get("task") != "odac" or model.get("energy_kind") != "electronic"
            or model.get("checkpoint_sha256") != plan["checkpoint_sha256"]
            or model.get("device") != settings.device or record["energy_kind"] != "electronic"):
        raise ValueError("Saved result model/input/energy metadata mismatch: " + name)
    geometry = load(root / "geometry.json")
    checkpoint = load_checkpoint(root / "checkpoint.json", initial, model, settings)
    if (record["geometry"] != geometry or checkpoint["geometry"] != geometry
            or checkpoint["energy_eV"] != record["energy_eV"] or checkpoint["steps"] != record["steps"]
            or checkpoint["fmax_mobile_eV_A"] != record["fmax_mobile_eV_A"]
            or checkpoint["fmax_raw_eV_A"] != record["fmax_raw_eV_A"]):
        raise ValueError("Saved result does not match terminal energy/geometry checkpoint: " + name)
    atoms = unpack(geometry)
    qc = _endpoint_qc_for_run(run, initial, atoms, host_n, groups)
    forces = np.load(root / "forces_eV_A.npy", allow_pickle=False)
    if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
        raise ValueError("Saved forces are invalid: " + name)
    mobile = forces.copy()
    mobile[fixed_indices(atoms)] = 0
    if (not np.isfinite(record["energy_eV"]) or digest(qc) != digest(record["qc"])
            or not np.isclose(float(np.linalg.norm(forces, axis=1).max()), record["fmax_raw_eV_A"], atol=1e-7, rtol=0)
            or not np.isclose(float(np.linalg.norm(mobile, axis=1).max()), record["fmax_mobile_eV_A"], atol=1e-7, rtol=0)):
        raise ValueError("Saved energy/force/QC metadata is inconsistent: " + name)
    single_point = name.startswith("frozen_")
    role = "frozen_fragment_SP" if single_point else "independent_relaxation"
    if (record["role"] != role or record["qualified"] != bool(record["converged"] and qc["qualified"])
            or (record["converged"] and not single_point and record["fmax_mobile_eV_A"] > settings.fmax)):
        raise ValueError("Saved convergence/role/qualification is inconsistent: " + name)
    return atoms, record


def verified_completed_records(run, plan, settings, identity):
    records, z = {}, None
    for name, initial, host_n, groups in job_specifications(plan):
        atoms, records[name] = verified_result(run, name, initial, host_n, groups, settings, identity)
        if name == "complex":
            z = atoms
    for name, initial, host_n, groups in fragment_specifications(z, len(plan["host"]["numbers"]), plan["groups"]):
        _, records[name] = verified_result(run, name, initial, host_n, groups, settings, identity)
    return records


def build_summary(run, plan, identity, records, timestamp=None):
    hashes = {name + "/result.json": sha(run / name / "result.json") for name in records}
    return {"schema": SCHEMA, "UTC": timestamp or now(), "request_hash": plan["request_hash"],
            "identity": identity, "cycle": energy_cycle(records), "limits": plan.get('limits', LIMITS),
            "geometry_scope": plan.get('geometry_scope', {'geometry': 'periodic_pore'}),
            "records": list(records), "result_hashes": hashes}


def verified_completed_summary(run, plan, settings):
    path = run / "summary.json"
    sealed = path.with_suffix(".integrity.json").exists()
    if sealed:
        verify_seal(path, plan["request_hash"])
    intended = publication_payload(path, plan["request_hash"])
    identity = load(run / "actual_model_identity.json")
    records = verified_completed_records(run, plan, settings, identity)
    rebuilt = build_summary(run, plan, identity, records, intended.get("UTC"))
    if digest(intended) != digest(rebuilt):
        raise ValueError("Completed summary is inconsistent with verified calculation records.")
    if not sealed:
        # Do not seal an orphan: reconstruct solely from sealed stage records.
        publish_metadata(path, rebuilt, plan["request_hash"], recovery=True)
    return rebuilt


def export_state(atoms, directory):
    """Exact JSON is authoritative; CIF/extxyz are accompanied by a sidecar."""
    plain = clean_copy(atoms)
    save(directory / "geometry.json", pack(plain))
    write(directory / "geometry.extxyz", plain, format="extxyz")
    write(directory / "geometry.cif", plain, format="cif")
    save(directory / "geometry.sidecar.json", {"exact_geometry": "geometry.json", "fixed": fixed_indices(plain),
         "atom_ids": list(range(len(plain))), "pbc": plain.pbc.tolist(), "cell": plain.cell.tolist(),
         "exact_geometry_sha256": sha(directory / "geometry.json")})
    return {name: sha(directory / name) for name in
            ["geometry.json", "geometry.extxyz", "geometry.cif", "geometry.sidecar.json"]}


def identity_of(calc, checkpoint_sha):
    identity = dict(getattr(calc, "sage_mof_identity", {}))
    if (identity.get("task") != "odac" or identity.get("energy_kind") != "electronic"
            or identity.get("checkpoint_sha256") != checkpoint_sha):
        raise ValueError("Calculator does not satisfy explicit same-head electronic ODAC identity.")
    return identity


class Paused(Exception):
    pass


def request_stop(run):
    """Cooperative stop at an optimizer-step boundary; never kills a process."""
    run = Path(run).resolve()
    verify_manifest(run)
    with (run / "STOP").open("a", encoding="utf-8") as f:
        f.write(now() + "\n")


def build_terminal_record(run, name, initial, host_n, groups, identity, settings, timestamp=None):
    """Reconstruct terminal metadata from the checkpoint and exported artifacts."""
    root = run / name
    checkpoint = load_checkpoint(root / "checkpoint.json", initial, identity, settings)
    atoms = unpack(checkpoint["geometry"])
    qc = _endpoint_qc_for_run(run, initial, atoms, host_n, groups)
    single_point = name.startswith("frozen_")
    converged = bool(single_point or checkpoint["fmax_mobile_eV_A"] < settings.fmax)
    stop_reason = ("single_point" if single_point else "geometry_review_required" if not qc["qualified"]
                   else "converged" if converged else "step_limit")
    names = ["geometry.json", "geometry.extxyz", "geometry.cif", "geometry.sidecar.json",
             "forces_eV_A.npy", "checkpoint.json"]
    record = {"schema": SCHEMA, "request_hash": load(run / "manifest.json")["request_hash"],
              "identity": identity, "input_hash": fingerprint(initial), "energy_eV": checkpoint["energy_eV"],
              "geometry": checkpoint["geometry"], "energy_kind": "electronic", "converged": converged,
              "qualified": bool(converged and qc["qualified"]),
              "role": "frozen_fragment_SP" if single_point else "independent_relaxation",
              "steps": checkpoint["steps"], "stop_reason": stop_reason,
              "fmax_mobile_eV_A": checkpoint["fmax_mobile_eV_A"], "fmax_raw_eV_A": checkpoint["fmax_raw_eV_A"],
              "qc": qc, "artifacts": {n: sha(root / n) for n in names}, "UTC": timestamp or now()}
    return atoms, record


def recover_terminal_result(run, name, initial, host_n, groups, calc, identity, settings):
    """Validate an interrupted publication with fresh inference before repair.

    The unsealed JSON is checked against its atomic intent and checkpoint, never
    used as an energy reference. Reconstruction retains the validated checkpoint
    values (within the declared inference tolerance) for deterministic replay.
    """
    atoms, intended = verified_result(run, name, initial, host_n, groups, settings, identity, require_seal=False)
    if identity_of(calc, identity["checkpoint_sha256"]) != identity:
        raise ValueError("Recovery calculator identity changed.")
    atoms.calc = calc
    calc.reset()  # Require a new calculator evaluation, not its last ASE cache.
    energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces(apply_constraint=False)
    stored_forces = np.load(run / name / "forces_eV_A.npy", allow_pickle=False)
    if (not np.isfinite(energy) or not np.isfinite(forces).all()
            or not np.isclose(energy, intended["energy_eV"], atol=1e-5, rtol=0)
            or not np.allclose(forces, stored_forces, atol=1e-4, rtol=0)):
        raise ValueError("Unsealed stage disagrees with fresh inference; prior files preserved.")
    atoms, rebuilt = build_terminal_record(run, name, initial, host_n, groups, identity, settings, intended["UTC"])
    if digest(rebuilt) != digest(intended):
        raise ValueError("Unsealed stage disagrees with reconstructed checkpoint metadata.")
    publish_metadata(run / name / "result.json", rebuilt, rebuilt["request_hash"], recovery=True)
    return atoms, rebuilt


def _job(run, name, initial, host_n, groups, calc, identity, settings, single_point=False):
    root = run / name
    root.mkdir(exist_ok=True)
    result_path = root / "result.json"
    if result_path.exists() or publication_path(result_path).exists():
        if result_path.with_suffix(".integrity.json").exists():
            atoms, record = verified_result(run, name, initial, host_n, groups, settings, identity)
        else:
            atoms, record = recover_terminal_result(run, name, initial, host_n, groups, calc, identity, settings)
        if record["qualified"]:
            return atoms, record
        raise RuntimeError("Prior unqualified endpoint preserved; prepare a new run to change settings.")
    if (run / "STOP").exists():
        raise Paused("Stop requested before " + name)
    attempt = root / ("attempt_" + uuid.uuid4().hex[:12])
    attempt.mkdir(exist_ok=False)
    atoms = clean_copy(initial)
    checkpoint = root / "checkpoint.json"
    consumed_steps = 0
    resume_sample = None
    if checkpoint.exists() and not single_point:
        saved = load_checkpoint(checkpoint, initial, identity, settings)
        atoms = unpack(saved["geometry"])
        consumed_steps = int(saved["steps"])
        _endpoint_qc_for_run(run, initial, atoms, host_n, groups)  # validates atom/cell/constraint contract
        resume_sample = saved
    atoms.calc = calc
    begin, cv, steps = time.monotonic(), single_point, consumed_steps
    stop_reason = "single_point" if single_point else "step_limit"

    def sample(step):
        nonlocal resume_sample
        if identity_of(calc, identity["checkpoint_sha256"]) != identity:
            raise ValueError("Model identity changed during calculation.")
        energy = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        raw_forces = atoms.get_forces(apply_constraint=False)
        if not np.isfinite(energy) or not np.isfinite(forces).all() or not np.isfinite(raw_forces).all():
            raise ValueError("Nonfinite energy/forces.")
        qc = _endpoint_qc_for_run(run, initial, atoms, host_n, groups)
        geometry = pack(atoms)
        mobile_fmax = float(np.linalg.norm(forces, axis=1).max())
        raw_fmax = float(np.linalg.norm(raw_forces, axis=1).max())
        if resume_sample is not None:
            # Re-evaluate the exact saved geometry before replacing its checkpoint.
            # This also detects a rehashed but inconsistent energy edit.
            if (not np.isclose(energy, resume_sample["energy_eV"], atol=1e-5, rtol=0)
                    or not np.isclose(raw_fmax, resume_sample["fmax_raw_eV_A"], atol=1e-4, rtol=0)):
                raise ValueError("Resume checkpoint energy/forces disagree with fresh inference; prior checkpoint preserved.")
            resume_sample = None
        saved = {"geometry": geometry, "geometry_sha256": digest(geometry), "identity": identity,
                 "input_hash": fingerprint(initial), "steps": step, "energy_eV": energy,
                 "fmax_mobile_eV_A": mobile_fmax, "fmax_raw_eV_A": raw_fmax, "UTC": now()}
        save(checkpoint, {**saved, "payload_sha256": digest(saved)})
        with (attempt / "progress.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "energy_eV": energy,
                               "fmax_mobile_eV_A": float(np.linalg.norm(forces, axis=1).max()), "UTC": now()}) + "\n")
        save(run / "status.json", {"phase": "running", "job": name, "step": step, "UTC": now(), "PID": os.getpid()})
        return energy, forces, raw_forces, qc

    if single_point:
        energy, forces, raw_forces, qc = sample(0)
    else:
        with BFGS(atoms, logfile=str(attempt / "BFGS.log"), trajectory=str(attempt / "BFGS.traj"),
                  maxstep=settings.maxstep) as optimizer:
            for cv in optimizer.irun(fmax=settings.fmax, steps=max(0, settings.steps - consumed_steps)):
                steps = consumed_steps + optimizer.nsteps
                energy, forces, raw_forces, qc = sample(steps)
                if not qc["qualified"]:
                    stop_reason = "geometry_review_required"
                    break
                if cv:
                    stop_reason = "converged"
                    break
                if (run / "STOP").exists():
                    raise Paused("Stop requested after durable checkpoint: " + name)
                if time.monotonic() - begin >= settings.wall_seconds:
                    raise Paused("Wall budget reached; durable checkpoint saved: " + name)
    export_state(atoms, root)
    np.save(root / "forces_eV_A.npy", raw_forces)
    final, record = build_terminal_record(run, name, initial, host_n, groups, identity, settings)
    publish_metadata(result_path, record, record["request_hash"])
    return final, record


def energy_cycle(records):
    """Only persisted, independently relaxed matched references form DeltaE."""
    identities = [r["identity"] for r in records.values()]
    if not identities or any(i != identities[0] for i in identities):
        raise ValueError("Mixed model/head/settings references are forbidden.")
    if not all(r["qualified"] and r["energy_kind"] == "electronic" and np.isfinite(r["energy_eV"]) for r in records.values()):
        raise ValueError("Unqualified or non-electronic state; energy cycle held.")
    if records["host"]["role"] != "independent_relaxation" or records["complex"]["role"] != "independent_relaxation" or any(
            r["role"] != "independent_relaxation" for k, r in records.items() if k.startswith("gas_")):
        raise ValueError("Frozen deletion states cannot substitute for independent references.")
    gas_names = [k for k in records if k.startswith("gas_")]
    expected = {"host", "complex", "frozen_host", *gas_names,
                *("frozen_guest_" + k[4:] for k in gas_names)}
    if not gas_names or set(records) != expected:
        raise ValueError("Incomplete or additional unmatched molecule references.")
    geometries = {k: unpack(r["geometry"]) for k, r in records.items()}
    z = geometries["complex"]
    if any(not np.array_equal(a.cell, z.cell) or not np.array_equal(a.pbc, z.pbc) for a in geometries.values()):
        raise ValueError("All independent/frozen references must use the same cell and PBC.")
    host, frozen_host = geometries["host"], geometries["frozen_host"]
    n = len(host)
    if (not np.array_equal(host.numbers, frozen_host.numbers) or
            fixed_indices(host) != fixed_indices(frozen_host) or fixed_indices(z) != fixed_indices(host)):
        raise ValueError("Host atom/constraint policy mismatch.")
    fragments = [frozen_host]
    for k in gas_names:
        gas, fragment = geometries[k], geometries["frozen_guest_" + k[4:]]
        if not np.array_equal(gas.numbers, fragment.numbers) or fixed_indices(gas) or fixed_indices(fragment):
            raise ValueError("Guest atom/constraint policy mismatch.")
        fragments.append(fragment)
    if (not np.array_equal(np.concatenate([a.numbers for a in fragments]), z.numbers) or
            not np.array_equal(np.concatenate([a.positions for a in fragments]), z.positions)):
        raise ValueError("Frozen fragments are not exact ordered deletions of the complex.")
    e = lambda k: records[k]["energy_eV"]
    gas = sum(e(k) for k in records if k.startswith("gas_"))
    fragments = sum(e(k) for k in records if k.startswith("frozen_guest_"))
    independent = e("complex") - e("host") - gas
    interaction = e("complex") - e("frozen_host") - fragments
    host_deformation = e("frozen_host") - e("host")
    guest_deformation = fragments - gas
    per_guest_deformation = {k[4:]: e("frozen_guest_" + k[4:]) - e(k) for k in gas_names}
    lower_reference_states = (["host"] if host_deformation < -1e-5 else []) + [
        name for name, value in per_guest_deformation.items() if value < -1e-5]
    closure = independent - interaction - host_deformation - guest_deformation
    if abs(closure) > 1e-8:
        raise ValueError("Energy cycle closure failed.")
    return {"DeltaE_independent_eV": independent, "frozen_interaction_eV": interaction,
            "host_deformation_eV": host_deformation, "guest_deformation_eV": guest_deformation,
            "guest_deformation_by_molecule_eV": per_guest_deformation,
            "lower_reference_states": lower_reference_states,
            "closure_error_eV": closure, "reference_basin_warning": bool(lower_reference_states),
            "interpretation": "0 K electronic energy cycle; not thermodynamic DeltaG or uptake/selectivity"}


@serialized_calculation
def run_prepared(run, *, calculator_factory=None):
    """Synchronous API; CLI recommended for long jobs and cooperative stopping."""
    run = Path(run).resolve()
    with file_lock(run / ".run.lock"):
        plan = verify_manifest(run)
        settings = MOFSettings(**plan["settings"])
        settings.validate()
        if sha(settings.checkpoint) != plan["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash changed.")
        if (run / "summary.json").exists() or publication_path(run / "summary.json").exists():
            summary = verified_completed_summary(run, plan, settings)  # never loads weights
            save(run / "status.json", {"phase": "completed", "UTC": now()})
            return summary
        if (run / "STOP").exists():
            raise Paused("STOP marker exists; remove only this run's STOP marker to resume.")
        # Refuse inconsistent completed stages before loading the model.
        prior_identity = load(run / "actual_model_identity.json") if (run / "actual_model_identity.json").is_file() else None
        saved_complex = None
        for name, initial, host_n, groups in job_specifications(plan):
            path = run / name / "result.json"
            if path.exists() or publication_path(path).exists():
                atoms, record = verified_result(run, name, initial, host_n, groups, settings, prior_identity,
                                                require_seal=path.with_suffix(".integrity.json").exists())
                if name == "complex":
                    saved_complex = atoms
        if saved_complex is not None:
            for name, initial, host_n, groups in fragment_specifications(saved_complex, len(plan["host"]["numbers"]), plan["groups"]):
                path = run / name / "result.json"
                if path.exists() or publication_path(path).exists():
                    verified_result(run, name, initial, host_n, groups, settings, prior_identity,
                                    require_seal=path.with_suffix(".integrity.json").exists())
        lock_path = Path(settings.gpu_lock) if settings.device == "cuda" else run / ".cpu.lock"
        with file_lock(lock_path):
            try:
                calc = (calculator_factory or create_calculator)(settings, plan["checkpoint_sha256"])
                identity = identity_of(calc, plan["checkpoint_sha256"])
                if prior_identity is not None and identity != prior_identity:
                    raise ValueError("Actual model identity changed; prior metadata preserved.")
                if prior_identity is None:
                    save(run / "actual_model_identity.json", identity)
                host, complex_atoms = unpack(plan["host"]), unpack(plan["complex"])
                n = len(host)
                jobs = job_specifications(plan)
                records, geometries = {}, {}
                for name, atoms, host_n, groups in jobs:
                    geometries[name], records[name] = _job(run, name, atoms, host_n, groups, calc, identity, settings)
                    if not records[name]["qualified"]:
                        raise RuntimeError("Unqualified endpoint preserved: " + name)
                z = geometries["complex"]
                fragments = fragment_specifications(z, n, plan["groups"])
                for name, atoms, host_n, groups in fragments:
                    _, records[name] = _job(run, name, atoms, host_n, groups, calc, identity, settings, single_point=True)
                summary = build_summary(run, plan, identity, records)
                publish_metadata(run / "summary.json", summary, plan["request_hash"])
                save(run / "status.json", {"phase": "completed", "UTC": now()})
                return summary
            except Exception as error:
                phase = "paused" if isinstance(error, Paused) else "failed"
                issue = {"phase": phase, "type": type(error).__name__, "reason": str(error), "UTC": now()}
                save(run / "status.json", issue)
                save(run / ("issue_" + uuid.uuid4().hex + ".json"), issue)
                raise


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    if args.stop:
        request_stop(args.run)
    else:
        print(json.dumps(run_prepared(args.run), indent=2))


if __name__ == "__main__":
    main()
