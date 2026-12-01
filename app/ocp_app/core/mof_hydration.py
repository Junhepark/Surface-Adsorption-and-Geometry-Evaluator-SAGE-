"""Bounded paired CO2/water MOF substudy using the existing ODAC ledger.

No RH, KOH concentration, solution-ion charge, or potential is assigned by an
explicit molecule count. Native framework atoms, OH groups and constraints are
preserved. This adapter never bypasses the engine's endpoint/reference checks.
"""
from pathlib import Path

import numpy as np

from . import mof_odac as engine
from .capture_registry import CaptureCandidate, CaptureReaction
from .capture_thermo import evaluate_reactions, validate_reaction
from .mof_geometry import (MOF_PLACEMENT_RECIPE, MOF_POSE_METADATA_KEYS, clean_copy, fingerprint, framework_contact,
                           guest_at, placement_gate, pore_candidates, adsorption_sites)
from .mof_surface_sites import is_layered_surface

SCHEMA = 2
SCOPE = "bounded neutral molecular hydration; no RH, bulk liquid, KOH, potential or capacity assignment"


def _placement(pose, species):
    item = {"species": species, "fractional_center": list(pose["fractional_center"]),
            "rotation": list(pose.get("rotation_deg", pose.get("rotation", (0., 0., 0.))))}
    for key in MOF_POSE_METADATA_KEYS:
        if key in pose:
            item[key] = pose[key]
    return item


def _co2_row(bundle):
    row = next((r for r in bundle["states"] if r["species"] == "CO2"
                and r["status"] == "supported_neutral_calculation"), None)
    if row is None:
        raise ValueError("Generate a supported, reviewed molecular CO2 placement first.")
    return row


def _host(bundle):
    c = _co2_row(bundle)["candidate"]
    raw_host = c.atoms[:c.metadata["molecular_fragment_indices"][0]]
    from .mof_geometry import validate_host
    validate_host(raw_host)
    # Preserve scope only for slab sampling; the native pore path retains its original clean-copy contract.
    return raw_host.copy() if is_layered_surface(raw_host) else clean_copy(raw_host)


def _complex(host, placements, *, host_sites=None):
    atoms = host.copy()
    for item in placements:
        guest = guest_at(host, item["species"], item["fractional_center"], item["rotation"])
        if not placement_gate(atoms, guest, sites=host_sites)["passed"] or not framework_contact(host, guest, sites=host_sites)["contact_valid"]:
            raise ValueError("Matched molecular configuration failed its insertion/image gate.")
        atoms.extend(guest)
    return atoms


def configure_hydration(bundle, *, water_counts=(0, 1, 2), variants=1, seed=0):
    """Build reviewable water-only/CO2+water pairs from the same initial water.

    The existing engine's three-guest bound is respected: at most two waters
    and one CO2. Different arrangements are separate observations, not scores.
    """
    if bundle["plan"]["context"]["material"] != "mof":
        raise ValueError("Hydration pairs require a MOF evaluation.")
    counts = tuple(water_counts)
    if (not counts or any(type(n) is not int or n not in (0, 1, 2) for n in counts)
            or len(set(counts)) != len(counts) or not any(counts)):
        raise ValueError("Choose distinct water counts from 0, 1, 2 with at least one wet case.")
    if type(variants) is not int or not 1 <= variants <= 3:
        raise ValueError("Use one to three independent water arrangements.")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 4:
        raise ValueError("Use a nonnegative 32-bit water arrangement seed.")
    states = [r for r in bundle["states"] if r["status"] != "hydration_pair_review"]
    result = {**bundle, "states": states}
    host = _host(result)
    host_sites = adsorption_sites(host) if is_layered_surface(host) else None
    co2 = _placement(_co2_row(result)["candidate"].metadata["placement"], "CO2")
    co2_guest = guest_at(host, "CO2", co2["fractional_center"], co2["rotation"])
    if not framework_contact(host, co2_guest, sites=host_sites)["contact_valid"]:
        raise ValueError("Regenerate a framework-contact CO2 placement before hydration pairing.")
    grid = bundle.get("mof_grid", 3)
    # Water backgrounds may occupy several equivalent pore-wall anchors.
    # Keep dry selection representative, but do not exhaust the wet search at
    # the two representative seeds when CO2 already occupies one of them.
    choices = pore_candidates(host, "H2O", grid=grid, maximum=3 * grid**3,
                              include_equivalent_members=not is_layered_surface(host))
    preferred = next((r["candidate"].metadata["placement"] for r in states
                      if r["species"] == "H2O" and r["status"] == "supported_neutral_calculation"), None)
    if preferred and not framework_contact(host, guest_at(host, "H2O", preferred["fractional_center"],
                                                       preferred.get("rotation_deg", (0., 0., 0.))), sites=host_sites)["contact_valid"]:
        preferred = None
    if preferred:
        choices = [preferred] + [p for p in choices if p != preferred]
    pairs, pending, review = [], [], []
    for variant in range(variants):
        indices = np.arange(len(choices))
        if variant or seed:
            rng = np.random.default_rng(seed + variant)
            indices = (np.concatenate(([0], rng.permutation(indices[1:])))
                       if preferred and variant == 0 else rng.permutation(indices))
        context, waters = host + co2_guest, []
        for index in indices:
            item = _placement(choices[int(index)], "H2O")
            guest = guest_at(host, "H2O", item["fractional_center"], item["rotation"])
            if placement_gate(context, guest, sites=host_sites)["passed"] and framework_contact(host, guest, sites=host_sites)["contact_valid"]:
                context.extend(guest)
                waters.append(item)
            if len(waters) >= max(counts):
                break
        for count in sorted(counts):
            if count == 0 and variant:
                continue
            if len(waters) < count:
                pending.append({"species": "CO2", "status": "hydration_placement_unavailable",
                    "water_count": count, "water_variant": variant, "hydration_pair": True,
                    "geometry_generated": False,
                    "reason": "No nonoverlapping matched placement in the bounded pore grid."})
                continue
            pair = {"water_count": count, "water_variant": variant,
                    "water_placements": waters[:count], "co2_placement": co2,
                    "host_fingerprint": fingerprint(host), "placement_recipe": MOF_PLACEMENT_RECIPE}
            pair["pair_id"] = engine.digest(pair)[:20]
            pairs.append(pair)
            for role, placements in [("reference", waters[:count]),
                                     ("capture", waters[:count] + [co2])]:
                atoms = _complex(host, placements, host_sites=host_sites)
                candidate = CaptureCandidate("hydration." + pair["pair_id"] + "." + role,
                    atoms, "mof_hydration_" + role, pair["pair_id"],
                    metadata={"hydration_pair": True, "pair_id": pair["pair_id"],
                              "role": role, "water_count": count, "water_variant": variant,
                              "scope": SCOPE})
                review.append({"candidate": candidate, "species": "CO2" if role == "capture" else "H2O",
                               "status": "hydration_pair_review",
                               "source": "matched existing pore placements"})
    if not any(p["water_count"] for p in pairs):
        raise ValueError("No wet pair fits this host and selected CO2 pose; review placement or cell.")
    result["states"] = states + review
    result["pending"] = [r for r in bundle["pending"] if not r.get("hydration_pair")] + pending
    result["mof_hydration"] = {"schema": SCHEMA, "water_counts": list(counts),
        "variants": variants, "seed": seed, "pairs": pairs,
        "host_fingerprint": fingerprint(host), "scope": SCOPE, "placement_recipe": MOF_PLACEMENT_RECIPE,
        "shared_reference_policy": "exact_sealed_reference_reuse_v1"}
    return result


def _records(run, settings, summary):
    manifest = engine.verify_manifest(Path(run))
    # Re-check completed publications, input/artifact hashes and fresh endpoint
    # QC rather than trusting a displayed summary or caller-supplied energy.
    verified = engine.verified_completed_summary(Path(run), manifest, settings)
    if verified != summary:
        raise ValueError("Hydration summary differs from verified persisted calculation.")
    records = engine.verified_completed_records(Path(run), manifest, settings, summary["identity"])
    if any(not r["qualified"] for r in records.values()):
        raise ValueError("Unqualified hydration reference or capture state.")
    return manifest, records


def water_reaction(run, summary, settings, count):
    manifest, records = _records(run, settings, summary)
    if len(manifest["placements"]) != count or any(p["species"] != "H2O" for p in manifest["placements"]):
        raise ValueError("Water reference contains unexpected molecules.")
    host = CaptureCandidate("host", engine.unpack(records["host"]["geometry"]), "base", "host")
    water = CaptureCandidate("water_reference", engine.unpack(records["complex"]["geometry"]),
                             "mof_water_background", "host")
    candidates = [host, water]
    shared = {name: {**record, "geometry_valid": record["qc"]["qualified"]}
              for name, record in [("host", records["host"]), ("water_reference", records["complex"])]}
    stoichiometry = {"water_reference": 1., "host": -1.}
    for i in range(count):
        name = f"gas_water_{i}"
        record = records[f"gas_guest_{i}_H2O"]
        candidates.append(CaptureCandidate(name, engine.unpack(record["geometry"]), "H2O", "host"))
        shared[name] = {**record, "geometry_valid": record["qc"]["qualified"]}
        stoichiometry[name] = -1.
    reaction = CaptureReaction("hydration:" + manifest["request_hash"][:20], stoichiometry,
        "surface_state_formation", "water_reference",
        f"Collective formation of the explicit {count}-water configuration")
    validate_reaction(reaction, candidates)
    row = evaluate_reactions([reaction], shared, {})[0]
    if not row["available"] or not np.isclose(row["delta_E_proxy_eV"], summary["cycle"]["DeltaE_independent_eV"],
                                             atol=1e-8, rtol=0):
        raise ValueError("Collective water reaction disagrees with the verified ODAC energy cycle.")
    return row


def hydration_reaction(reference_run, reference_summary, capture_run, capture_summary, settings):
    """Evaluate CO2 uptake from the SAME explicitly prepared water background."""
    ref_manifest, reference = _records(reference_run, settings, reference_summary)
    cap_manifest, capture = _records(capture_run, settings, capture_summary)
    waters = ref_manifest["placements"]
    count = len(waters)
    if (not 1 <= count <= 2 or any(p["species"] != "H2O" for p in waters)
            or cap_manifest["placements"][:-1] != waters
            or cap_manifest["placements"][-1]["species"] != "CO2"
            or ref_manifest["host"] != cap_manifest["host"]
            or reference_summary["identity"] != capture_summary["identity"]
            or ref_manifest["settings"] != cap_manifest["settings"]):
        raise ValueError("Water and CO2 runs are not a matched host/placement/model/settings pair.")
    # Prefix equality proves the two prepared water backgrounds are exact
    # counterfactuals, not independently selected lowest-energy water poses.
    prefix = {k: cap_manifest["complex"][k][:len(ref_manifest["complex"][k])]
              for k in ("numbers", "positions")}
    if any(prefix[k] != ref_manifest["complex"][k] for k in prefix):
        raise ValueError("The initial water background differs between paired runs.")
    for i in range(count):
        name = f"guest_{i}_H2O"
        if ref_manifest["gas_inputs"][name] != cap_manifest["gas_inputs"][name]:
            raise ValueError("Water gas reference input differs between paired runs.")
        if not np.isclose(reference["gas_" + name]["energy_eV"],
                          capture["gas_" + name]["energy_eV"], atol=1e-8, rtol=0):
            raise ValueError("Shared water reference energy is inconsistent.")
    # A fixed-cell FP32 relaxation may repeat within micro-eV, not bit-for-bit.
    # Keep both an energy bound and a much tighter-than-physical position bound.
    from ase.geometry import find_mic
    host_reference_offset = capture["host"]["energy_eV"] - reference["host"]["energy_eV"]
    _, reference_distances = find_mic(
        np.asarray(capture["host"]["geometry"]["positions"]) - np.asarray(reference["host"]["geometry"]["positions"]),
        ref_manifest["host"]["cell"], pbc=ref_manifest["host"]["pbc"])
    host_reference_position_max = float(max(reference_distances))
    if abs(host_reference_offset) > 1e-4 or host_reference_position_max > 1e-4:
        raise ValueError("Shared independently relaxed host reference is inconsistent.")
    wet = CaptureCandidate("water_reference", engine.unpack(reference["complex"]["geometry"]),
                           "mof_water_background", "host")
    bound = CaptureCandidate("hydrated_capture", engine.unpack(capture["complex"]["geometry"]),
                             "CO2", "host")
    reaction = CaptureReaction("hydrated_capture:" + cap_manifest["request_hash"][:20],
        {"hydrated_capture": 1., "water_reference": -1., "CO2": -1.},
        "capture", "hydrated_capture", f"CO2 uptake from the same explicit {count}-water initial background")
    validate_reaction(reaction, [wet, bound])
    shared = {name: {**record, "geometry_valid": record["qc"]["qualified"]}
              for name, record in [("water_reference", reference["complex"]),
                                   ("hydrated_capture", capture["complex"])]}
    row = evaluate_reactions([reaction], shared,
        {"CO2": capture[f"gas_guest_{count}_CO2"]["energy_eV"]})[0]
    raw_cycle_difference = capture_summary["cycle"]["DeltaE_independent_eV"] - reference_summary["cycle"]["DeltaE_independent_eV"]
    water_reference_offsets = {
        f"guest_{i}_H2O": capture[f"gas_guest_{i}_H2O"]["energy_eV"] - reference[f"gas_guest_{i}_H2O"]["energy_eV"]
        for i in range(count)}
    # The direct balanced reaction is unchanged. Account explicitly for the
    # tiny independently repeated reference offsets before checking closure.
    difference = raw_cycle_difference + host_reference_offset + sum(water_reference_offsets.values())
    if not row["available"] or not np.isclose(row["delta_E_proxy_eV"], difference, atol=1e-8, rtol=0):
        raise ValueError("Incremental CO2 reaction disagrees with matched verified energy cycles.")
    row.update(water_count=count, water_reference_run=str(reference_run), capture_run=str(capture_run),
               matched_cycle_difference_eV=difference,
               raw_independent_cycle_difference_eV=raw_cycle_difference,
               repeated_host_reference_offset_eV=host_reference_offset,
               repeated_water_reference_offsets_eV=water_reference_offsets,
               repeated_host_reference_position_max_A=host_reference_position_max,
               repeated_host_reference_energy_atol_eV=1e-4,
               repeated_host_reference_position_atol_A=1e-4,
               reference_input_fingerprint=engine.fingerprint(engine.unpack(ref_manifest["complex"])),
               capture_input_fingerprint=engine.fingerprint(engine.unpack(cap_manifest["complex"])))
    return row


def _observations(run):
    observations = []
    for path in sorted(Path(run).glob("*/result.json")):
        record = engine.load(path)
        observations.append({"state": path.parent.name, "qualified": record["qualified"],
            "converged": record["converged"], "QC": record["qc"],
            "fmax_raw_eV_A": record["fmax_raw_eV_A"]})
    return observations


def _reuse_exact_matched_reference_jobs(reference_run, capture_run, settings):
    """Copy only sealed independent host/H2O references, never relaxed guests/complexes."""
    from copy import deepcopy
    import shutil
    reference_run, capture_run = Path(reference_run).resolve(), Path(capture_run).resolve()
    if reference_run == capture_run or reference_run.parent != capture_run.parent:
        raise ValueError("Matched references must be different sibling runs.")
    reference, capture = engine.verify_manifest(reference_run), engine.verify_manifest(capture_run)
    waters = reference["placements"]
    if (not waters or any(p["species"] != "H2O" for p in waters)
            or capture["placements"] != waters + [capture["placements"][-1]]
            or capture["placements"][-1]["species"] != "CO2"
            or reference["host"] != capture["host"]
            or reference["settings"] != capture["settings"]
            or reference["checkpoint_sha256"] != capture["checkpoint_sha256"]
            or reference["framework_qc_policy"] != capture["framework_qc_policy"]):
        raise ValueError("Reference reuse requires an exact matched host/water/model/settings pair.")
    prefix = {k: capture["complex"][k][:len(reference["complex"][k])] for k in ("numbers", "positions")}
    if prefix != {k: reference["complex"][k] for k in prefix}:
        raise ValueError("Reference reuse water-prefix mismatch.")
    summary = engine.verified_completed_summary(reference_run, reference, settings)
    identity = summary["identity"]
    source_jobs = {name:(initial, n, groups) for name, initial, n, groups in engine.job_specifications(reference)}
    target_jobs = {name:(initial, n, groups) for name, initial, n, groups in engine.job_specifications(capture)}
    names = ["host"] + ["gas_guest_" + str(i) + "_H2O" for i in range(len(waters))]
    reused = []
    with engine.file_lock(capture_run / ".run.lock"):
        for name in names:
            initial, n, groups = target_jobs[name]
            src_initial, src_n, src_groups = source_jobs[name]
            if (engine.fingerprint(initial) != engine.fingerprint(src_initial)
                    or n != src_n or groups != src_groups):
                raise ValueError("Reference reuse exact input/group mismatch: " + name)
            _, record = engine.verified_result(reference_run, name, src_initial, src_n, src_groups, settings, identity)
            if not record["qualified"] or record["role"] != "independent_relaxation":
                raise ValueError("Unqualified/frozen reference cannot be reused.")
            provenance = {"policy":"exact_sealed_reference_reuse_v1", "source_run":reference_run.name,
                "source_job":name, "source_manifest_sha256":engine.sha(reference_run / "manifest.json"),
                "source_result_sha256":engine.sha(reference_run / name / "result.json"),
                "source_request_hash":reference["request_hash"], "source_input_hash":record["input_hash"],
                "producer_sha256":engine.sha(Path(__file__))}
            destination = capture_run / name; destination.mkdir(exist_ok=True)
            result_path = destination / "result.json"
            if result_path.exists() or engine.publication_path(result_path).exists():
                _, existing = engine.verified_result(capture_run, name, initial, n, groups, settings, identity)
                previous = existing.get("reused_reference", {})
                if any(previous.get(k) != provenance[k] for k in provenance if k != "producer_sha256"):
                    raise ValueError("Existing independent/conflicting target reference preserved: " + name)
            else:
                for filename, digest in record["artifacts"].items():
                    target = destination / filename
                    if target.exists():
                        if engine.sha(target) != digest:
                            raise ValueError("Partial target reference conflicts; preserved: " + name)
                    else:
                        shutil.copy2(reference_run / name / filename, target)
                copied = deepcopy(record)
                copied.update(request_hash=capture["request_hash"], UTC=engine.now(),
                    execution_kind="verified_reference_reuse", reused_reference=provenance)
                engine.publish_metadata(result_path, copied, capture["request_hash"])
                engine.verified_result(capture_run, name, initial, n, groups, settings, identity)
            reused.append(provenance)
    return reused


def run_hydration(bundle, settings, output_root, *, calculator_factory=None, progress=None):
    """Run bounded pairs through existing lock/checkpoint/QC/publication paths."""
    config = bundle["mof_hydration"]
    rebuilt = configure_hydration(bundle, water_counts=config["water_counts"],
                                  variants=config["variants"], seed=config["seed"])
    if rebuilt["mof_hydration"] != config:
        raise ValueError("Hydration placements changed after review; regenerate the reviewed pairs.")
    host = _host(bundle)
    from .capture_evaluation import mof_capture_reaction, mof_endpoint_report
    outcomes, identities = [], []
    for pair in config["pairs"]:
        common = {"water_count": pair["water_count"], "water_variant": pair["water_variant"],
                  "pair_id": pair["pair_id"], "hydration_scope": SCOPE,
                  "target_KOH_condition_established": False}
        capture_run = reference_run = None
        try:
            if pair["water_count"]:
                reference_run, _ = engine.prepare_run(host, pair["water_placements"], output_root, settings,
                    source_label="SAGE hydration reference " + bundle["plan"]["evaluation_id"] + " " + pair["pair_id"])
                if progress:
                    progress(f"H2O background {pair['water_count']} / {pair['water_variant']}", reference_run)
                reference_summary = engine.run_prepared(reference_run, calculator_factory=calculator_factory)
                water_row = water_reaction(reference_run, reference_summary, settings, pair["water_count"])
                water_row.update(**common)
                identities.append(reference_summary["identity"])
                outcomes.append({**common, **mof_endpoint_report(reference_run, reference_summary, settings, "H2O"),
                    "species": "H2O", "status": "computed_neutral_substudy",
                    "run": str(reference_run), "d_E": water_row["delta_E_proxy_eV"], "reaction": water_row,
                    "calculation_identity": reference_summary["identity"],
                    "cycle": reference_summary["cycle"],
                    "geometry_observations": _observations(reference_run)})
            capture_run, _ = engine.prepare_run(host, pair["water_placements"] + [pair["co2_placement"]],
                output_root, settings,
                source_label="SAGE hydrated CO2 exact_shared_refs_v1 " + bundle["plan"]["evaluation_id"] + " " + pair["pair_id"])
            if reference_run:
                common["reused_reference_jobs"] = _reuse_exact_matched_reference_jobs(reference_run, capture_run, settings)
            if progress:
                progress(f"CO2 + {pair['water_count']} H2O / {pair['water_variant']}", capture_run)
            capture_summary = engine.run_prepared(capture_run, calculator_factory=calculator_factory)
            identities.append(capture_summary["identity"])
            reaction = (hydration_reaction(reference_run, reference_summary, capture_run, capture_summary, settings)
                        if reference_run else mof_capture_reaction(capture_run, capture_summary, settings, "CO2"))
            reaction.update(**common)
            outcomes.append({**common, **mof_endpoint_report(capture_run, capture_summary, settings, "CO2"),
                "species": "CO2", "status": "computed_neutral_substudy",
                "run": str(capture_run), "water_reference_run": str(reference_run) if reference_run else None,
                "d_E": reaction["delta_E_proxy_eV"], "reaction": reaction,
                "calculation_identity": capture_summary["identity"],
                "capture_cycle": capture_summary["cycle"],
                "water_reference_cycle": reference_summary["cycle"] if reference_run else None,
                "geometry_observations": _observations(capture_run)})
        except RuntimeError as error:
            run = capture_run or reference_run
            outcomes.append({**common, "species": "CO2", "status": "unqualified_or_failed_substudy",
                "run": str(run) if run else None, "d_E": None, "reason": str(error),
                "geometry_observations": _observations(run) if run else []})
            if reference_run and capture_run is None:
                outcomes.append({**common, "species": "H2O", "status": "unqualified_or_failed_substudy",
                    "run": str(reference_run), "d_E": None, "reason": str(error),
                    "geometry_observations": _observations(reference_run)})
    if identities and any(i != identities[0] for i in identities):
        raise ValueError("Mixed calculation identities in hydration comparison.")
    return outcomes
