from __future__ import annotations

from dataclasses import asdict, is_dataclass
import importlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

from ..adapters.base import CandidatePlanner, JobContext, JobExecutor
from ..enums import SourceKind, StructureKind
from ..schemas import BatchRequest, CandidatePlan
from ..visualization import render_comparison, render_structure_views
from .cell import choose_xy_repeat
from .facet import final_facet_record
from .thermodynamics import run_her_che


class SageCoreImportError(RuntimeError):
    pass


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _module(name: str):
    """Import one existing SAGE module through this single integration boundary."""
    try:
        return importlib.import_module(name)
    except Exception as exc:
        raise SageCoreImportError(
            "The existing ocp_app package could not be imported. Install this repository "
            "with `python -m pip install -e .` inside ocp-env."
        ) from exc


def _ref_gas_dir() -> Path:
    configured = os.getenv("SAGE_REF_GAS_DIR")
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend(
        [
            Path.cwd() / "ref_gas",
            Path(__file__).resolve().parents[3] / "ref_gas",
        ]
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        "SAGE ref_gas directory was not found. Run from the repository root or set "
        "SAGE_REF_GAS_DIR."
    )


def _planned_adsorption_preview(
    atoms: Any,
    *,
    request: BatchRequest,
    candidate_dir: Path,
    cifgen: Any,
) -> dict[str, Any]:
    """Persist cheap, unrelaxed adsorption-site previews for user confirmation.

    These structures are visual aids only. The calculation stage regenerates the
    same deterministic SAGE site set and performs the real relaxation there.
    Preview generation must never make an otherwise valid candidate fail.
    """
    screening = request.screening.model_dump(mode="json")
    reaction = str(screening.get("reaction", "HER"))
    adsorbates = [str(value) for value in screening.get("adsorbates", [])]
    plan: dict[str, Any] = {
        "status": "not_requested",
        "reaction": reaction,
        "adsorbates": adsorbates,
        "site_generation": "sage_surface_registry",
        "pre_screening": "CHGNet" if bool(screening.get("enabled", False)) else None,
        "thermodynamics": (
            "SAGE CHE / UMA"
            if reaction.upper() == "HER" and bool(screening.get("her_che_enabled", True))
            else None
        ),
        "top_k": int(screening.get("top_k", 6)),
        "sites": [],
    }
    if not bool(screening.get("enabled", False)):
        return plan

    try:
        ads_sites = _module("ocp_app.core.ads_sites")
        material = _module("ocp_app.core.structure_engineering.material")
        ase_module = _module("ase")
        material_class = str(material.infer_structure_material_class(atoms))
        generated = list(
            ads_sites.generate_candidate_sites(
                atoms,
                mtype=material_class,
                geom_per_kind=int(screening.get("geometry_sites_per_kind", 2)),
                n_random=int(screening.get("random_sites", 0)),
                rng_seed=0,
                reaction_mode=reaction,
            )
        )
        plan["material_class"] = material_class
        plan["status"] = "ready" if generated else "no_sites"
        plan_dir = candidate_dir / "planned_adsorption"
        plan_dir.mkdir(parents=True, exist_ok=True)
        supports_h_preview = any(
            value.replace("*", "").strip().upper() == "H" for value in adsorbates
        )
        max_z = max(float(position[2]) for position in atoms.get_positions())
        site_map_atoms = atoms.copy()
        site_map_atom_indices: list[int] = []

        for index, site in enumerate(generated, start=1):
            kind = str(getattr(site, "kind", "site"))
            raw_position_value = getattr(site, "position", None)
            raw_position = [] if raw_position_value is None else list(raw_position_value)
            position = [float(value) for value in raw_position[:3]]
            surface_indices_value = getattr(site, "surface_indices", None)
            surface_indices = (
                [] if surface_indices_value is None else list(surface_indices_value)
            )
            label = f"pre_{index:02d}_{kind}"
            record: dict[str, Any] = {
                "label": label,
                "kind": kind,
                "position_A": position,
                "surface_indices": [int(value) for value in surface_indices],
                "structure_path": None,
                "adsorbate_atom_index": None,
            }
            if supports_h_preview and len(position) == 3:
                preview_position = [
                    position[0],
                    position[1],
                    max(position[2], max_z + 1.0),
                ]
                preview_atoms = atoms.copy()
                preview_atoms.append(ase_module.Atom("H", position=preview_position))
                site_map_atoms.append(ase_module.Atom("H", position=preview_position))
                site_map_atom_indices.append(int(len(site_map_atoms) - 1))
                safe_kind = "".join(
                    character if character.isalnum() else "_" for character in kind
                ).strip("_") or "site"
                preview_path = plan_dir / f"{index:02d}_{safe_kind}_H_initial.cif"
                cifgen.save_atoms_to_cif(preview_atoms, preview_path)
                record["position_A"] = preview_position
                record["structure_path"] = str(preview_path.resolve())
                record["adsorbate_atom_index"] = int(len(preview_atoms) - 1)
            plan["sites"].append(record)
        if site_map_atom_indices:
            site_map_path = plan_dir / "00_all_H_site_markers.cif"
            cifgen.save_atoms_to_cif(site_map_atoms, site_map_path)
            plan["site_map_path"] = str(site_map_path.resolve())
            plan["site_map_atom_indices"] = site_map_atom_indices
            plan["site_map_marker_only"] = True
    except Exception as exc:
        plan["status"] = "preview_unavailable"
        plan["warning"] = f"{type(exc).__name__}: {exc}"
    return plan


class SageCandidatePlanner(CandidatePlanner):
    def plan(
        self,
        request: BatchRequest,
        *,
        batch_id: str,
        batch_dir: Path,
    ) -> Sequence[CandidatePlan]:
        ase_io = _module("ase.io")
        cifgen = _module("ocp_app.core.cifgen")
        doping = _module("ocp_app.core.structure_engineering.doping")
        slabify = _module("ocp_app.core.slabify")
        structure_ops = _module("ocp_app.core.structure_ops")

        source_atoms = self._load_source(request, ase_io=ase_io, cifgen=cifgen)
        slab_variants = self._surface_variants(
            source_atoms,
            request=request,
            slabify=slabify,
        )
        plans: list[CandidatePlan] = []
        rejected: list[dict[str, Any]] = []
        surface_errors: list[str] = []

        for surface_index, (surface_atoms, source_facet, slab_meta) in enumerate(
            slab_variants,
            start=1,
        ):
            try:
                conditioned, conditioning_meta = self._condition_surface(
                    surface_atoms,
                    atom_limit=request.limits.atom_limit,
                    structure_ops=structure_ops,
                )
                expanded, xy_decision = choose_xy_repeat(
                    conditioned,
                    atom_limit=request.limits.atom_limit,
                )
            except Exception as exc:
                surface_errors.append(
                    f"surface_{surface_index}_{source_facet}: {type(exc).__name__}: {exc}"
                )
                continue

            facet_text = (
                "unknown" if source_facet is None else "".join(str(v) for v in source_facet)
            )
            surface_key = f"facet_{facet_text}_surface_{surface_index:02d}"
            surface_dir = batch_dir / "structures" / "surfaces" / surface_key
            surface_visual_dir = batch_dir / "visuals" / "surfaces" / surface_key
            prepared_path = surface_dir / "03_conditioned_xy.cif"
            cifgen.save_atoms_to_cif(expanded, prepared_path)
            surface_previews = render_structure_views(
                expanded,
                surface_visual_dir,
                prefix="03_conditioned_xy",
                title=f"facet {source_facet} · {len(expanded)} atoms",
            )
            full_slab_meta = {
                **_jsonable(slab_meta),
                "conditioning": conditioning_meta,
                "xy_repeat": xy_decision.as_dict(),
                "source_facet": source_facet,
                "n_atoms": int(len(expanded)),
            }

            for spec in request.substitutions:
                for dopant in spec.dopants:
                    if spec.target_index is not None:
                        candidates = [
                            doping.build_substitution_candidate_at_index(
                                expanded,
                                host=spec.host,
                                dopant=dopant,
                                target_index=spec.target_index,
                                depth=spec.depth,
                                apply_local_adjustment=spec.apply_local_adjustment,
                            )
                        ]
                    else:
                        candidates = doping.enumerate_substitution_candidates(
                            expanded,
                            host=spec.host,
                            dopant=dopant,
                            depth=spec.depth,
                            max_candidates=spec.max_candidates_per_dopant,
                            apply_local_adjustment=spec.apply_local_adjustment,
                        )

                    for candidate in candidates:
                        recipe = _jsonable(candidate.recipe.as_dict())
                        validation = _jsonable(candidate.validation)
                        effective_fraction = (recipe.get("parameters") or {}).get(
                            "effective_fraction"
                        )
                        concentration_warning = None
                        if spec.target_fraction is not None and effective_fraction is not None:
                            tolerance = max(0.005, float(spec.target_fraction) * 0.05)
                            if (
                                abs(float(effective_fraction) - float(spec.target_fraction))
                                > tolerance
                            ):
                                concentration_warning = (
                                    f"requested_fraction={spec.target_fraction:.6f}, "
                                    f"effective_fraction={float(effective_fraction):.6f}"
                                )

                        public_candidate_id = f"{surface_key}_{candidate.candidate_id}"
                        summary = {
                            **_jsonable(candidate.summary_record()),
                            "source_facet": source_facet,
                            "xy_repeat": [xy_decision.nx, xy_decision.ny],
                            "surface_atom_count": int(len(expanded)),
                        }
                        record = {
                            "candidate_id": public_candidate_id,
                            "sage_candidate_id": candidate.candidate_id,
                            "label": candidate.label,
                            "recipe": recipe,
                            "validation": validation,
                            "summary": summary,
                            "concentration_warning": concentration_warning,
                        }
                        if validation.get("status") == "reject":
                            rejected.append(record)
                            continue

                        candidate_dir = batch_dir / "candidates" / public_candidate_id
                        candidate_path = candidate_dir / "04_substituted.cif"
                        cifgen.save_atoms_to_cif(candidate.atoms, candidate_path)
                        candidate_visual_dir = candidate_dir / "visuals"
                        candidate_previews = render_structure_views(
                            candidate.atoms,
                            candidate_visual_dir,
                            prefix="04_substituted",
                            title=candidate.label,
                        )
                        comparison = render_comparison(
                            expanded,
                            candidate.atoms,
                            candidate_visual_dir / "03_04_before_after_substitution.jpg",
                            before_title="Conditioned slab",
                            after_title="After substitution",
                        )
                        adsorption_plan = _planned_adsorption_preview(
                            candidate.atoms,
                            request=request,
                            candidate_dir=candidate_dir,
                            cifgen=cifgen,
                        )
                        payload = {
                            **record,
                            "candidate_path": str(candidate_path.resolve()),
                            "prepared_slab_path": str(prepared_path.resolve()),
                            "source_facet": source_facet,
                            "slab_metadata": full_slab_meta,
                            "screening": request.screening.model_dump(mode="json"),
                            "adsorption_plan": adsorption_plan,
                            "atom_limit": request.limits.atom_limit,
                            "preview_paths": {
                                "surface": surface_previews,
                                "substituted": candidate_previews,
                                "comparison": comparison,
                            },
                        }
                        plans.append(
                            CandidatePlan(
                                candidate_id=public_candidate_id,
                                label=(
                                    f"facet {source_facet} · {candidate.label} · "
                                    f"{len(candidate.atoms)} atoms"
                                ),
                                payload=payload,
                            )
                        )
                        if len(plans) >= request.limits.max_jobs:
                            break
                    if len(plans) >= request.limits.max_jobs:
                        break
                if len(plans) >= request.limits.max_jobs:
                    break
            if len(plans) >= request.limits.max_jobs:
                break

        if rejected:
            (batch_dir / "rejected_candidates.json").write_text(
                json.dumps(rejected, ensure_ascii=False, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
        if not plans:
            detail = "; ".join(surface_errors) or "all candidates were rejected by validation"
            raise ValueError(f"SAGE generated no executable substitution candidates: {detail}")
        return plans

    @staticmethod
    def _surface_variants(source_atoms, *, request: BatchRequest, slabify):
        if request.source.structure_kind != StructureKind.BULK:
            source_facet = list(request.facet.miller) if request.facet is not None else None
            return [(source_atoms, source_facet, {"source_kind": "slab"})]

        if request.facet is not None:
            facets = [tuple(request.facet.miller)]
            min_slab = request.facet.min_slab_size
            min_vacuum = request.facet.min_vacuum_size
            selected_termination = request.facet.candidate_index
        else:
            facets = list(slabify._recommended_step2_facets(source_atoms))[:3]
            if not facets:
                facets = [(1, 1, 1), (1, 0, 0), (1, 1, 0)]
            min_slab = 12.0
            min_vacuum = 30.0
            selected_termination = None

        variants = []
        for facet in facets:
            slabs, metadata = slabify.slabify_from_bulk(
                source_atoms,
                miller=facet,
                min_slab_size=min_slab,
                min_vacuum_size=min_vacuum,
                max_candidates=(selected_termination + 1 if selected_termination is not None else 2),
            )
            if selected_termination is not None:
                if selected_termination >= len(slabs):
                    continue
                chosen = [(slabs[selected_termination], metadata[selected_termination])]
            else:
                chosen = list(zip(slabs[:2], metadata[:2]))
            for atoms, meta in chosen:
                variants.append((atoms, list(facet), _jsonable(meta)))
        return variants

    @staticmethod
    def _condition_surface(atoms, *, atom_limit: int, structure_ops):
        current = atoms.copy()
        crop_meta: dict[str, Any] = {"cropped": False, "reason": "not_needed"}
        thickness = float(structure_ops.slab_thickness_z(current))
        if len(current) > int(atom_limit) or thickness > 16.0:
            suggestion = structure_ops.suggest_active_region_crop(current)
            current, crop_meta = structure_ops.crop_top_slab_window(
                current,
                keep_top_window_A=float(suggestion["suggested_window_A"]),
                target_vacuum_z=30.0,
                min_layers=4,
                min_atoms=16,
            )
        if len(current) > int(atom_limit):
            raise ValueError(
                f"Z-conditioned slab has {len(current)} atoms, above the limit {atom_limit}."
            )
        return current, {
            "z_processing": _jsonable(crop_meta),
            "slab_thickness_A": float(structure_ops.slab_thickness_z(current)),
            "n_atoms_after_z_processing": int(len(current)),
        }

    @staticmethod
    def _load_source(request: BatchRequest, *, ase_io, cifgen):
        source = request.source
        if source.kind == SourceKind.MATERIALS_PROJECT:
            raise ValueError(
                "Materials Project sources must be resolved by the queued resolve_source stage."
            )
        if source.kind in {SourceKind.CIF_PATH, SourceKind.SAGE_ARTIFACT}:
            path = source.local_path
            if path is None:
                raise ValueError("A local source path is required.")
            return ase_io.read(str(path))
        raise ValueError(f"Unsupported source kind: {source.kind}")


class SageCandidateExecutor(JobExecutor):
    def execute(self, payload: dict[str, Any], context: JobContext) -> dict[str, Any]:
        validation = dict(payload.get("validation") or {})
        summary = dict(payload.get("summary") or {})
        slab_metadata = dict(payload.get("slab_metadata") or {})
        xy_repeat = dict(slab_metadata.get("xy_repeat") or {})
        source_metadata = dict(payload.get("source_metadata") or {})
        base_result: dict[str, Any] = {
            "candidate_id": payload["candidate_id"],
            "valid": validation.get("status") != "reject",
            "validation_status": validation.get("status", "unknown"),
            "validation": validation,
            "recipe": payload.get("recipe", {}),
            "source_facet": payload.get("source_facet"),
            "final_facet": final_facet_record(
                payload.get("source_facet"),
                relaxed=bool((payload.get("screening") or {}).get("enabled", False)),
            ),
            "concentration_warning": payload.get("concentration_warning"),
            "integration": "ocp_app_core_gateway",
            "preview_paths": payload.get("preview_paths", {}),
            "structure_metrics": {
                "source_atom_count": source_metadata.get("n_atoms"),
                "conditioned_slab_atom_count": summary.get("surface_atom_count")
                or slab_metadata.get("n_atoms"),
                "candidate_atom_count": summary.get("surface_atom_count")
                or slab_metadata.get("n_atoms"),
                "atom_limit": payload.get("atom_limit"),
                "xy_repeat": [xy_repeat.get("nx"), xy_repeat.get("ny")],
                "surface_length_a_A": xy_repeat.get("length_a_A"),
                "surface_length_b_A": xy_repeat.get("length_b_A"),
                "surface_area_A2": xy_repeat.get("area_A2"),
                "slab_thickness_A": slab_metadata.get("slab_thickness_A"),
            },
        }
        screening = dict(payload.get("screening") or {})
        if not bool(screening.get("enabled", False)):
            context.report_progress(1, 1, "candidate validation stored")
            base_result["mode"] = "structure_validation_only"
            return base_result

        ase_io = _module("ase.io")
        ads_sites = _module("ocp_app.core.ads_sites")
        material = _module("ocp_app.core.structure_engineering.material")
        screening_module = _module("ocp_app.core.adsorbml_lite_screening")

        atoms = ase_io.read(str(payload["candidate_path"]))
        base_result["structure_metrics"]["candidate_atom_count"] = int(len(atoms))
        if len(atoms) > int(payload.get("atom_limit", 200)):
            raise ValueError("Candidate exceeds the configured atom limit.")
        material_class = material.infer_structure_material_class(atoms)
        reaction = str(screening.get("reaction", "HER"))
        sites = ads_sites.generate_candidate_sites(
            atoms,
            mtype=material_class,
            geom_per_kind=int(screening.get("geometry_sites_per_kind", 2)),
            n_random=int(screening.get("random_sites", 0)),
            rng_seed=0,
            reaction_mode=reaction,
        )
        if not sites:
            raise ValueError("SAGE generated no adsorption sites for this candidate.")

        result_visual_dir = context.job_dir / "visuals"
        before_adsorption = render_structure_views(
            atoms,
            result_visual_dir,
            prefix="05_before_adsorption",
            title="Before adsorption",
        )

        def progress(current: int, total: int, message: str) -> None:
            # Cancellation is intentionally graceful: a claimed candidate is
            # allowed to finish, while queued candidates are cancelled.
            context.report_progress(current, total, message)

        ref_dir = str(_ref_gas_dir())
        top, raw, stats = screening_module.screen_sites_adsorbml_lite(
            atoms,
            sites,
            reaction=reaction,
            mtype=material_class,
            adsorbates=list(screening.get("adsorbates") or []),
            top_k=int(screening.get("top_k", 6)),
            ref_dir=ref_dir,
            progress_cb=progress,
            device=str(screening.get("device", "auto")),
            return_raw=True,
        )

        normalized_top: dict[str, list[dict[str, Any]]] = {}
        relaxed_dir = context.job_dir / "relaxed"
        relaxed_dir.mkdir(parents=True, exist_ok=True)
        for adsorbate, items in top.items():
            normalized_top[adsorbate] = []
            for index, item in enumerate(items):
                item_record = self._screen_record(item)
                relaxed = getattr(item, "atoms_relaxed", None)
                if relaxed is not None:
                    output_path = relaxed_dir / f"{adsorbate.replace('*', '')}_{index}.cif"
                    ase_io.write(str(output_path), relaxed)
                    item_record["relaxed_cif"] = str(output_path.resolve())
                    safe_adsorbate = adsorbate.replace("*", "") or "adsorbate"
                    relaxed_previews = render_structure_views(
                        relaxed,
                        result_visual_dir,
                        prefix=f"06_{safe_adsorbate}_{index}_relaxed",
                        title=f"{adsorbate} after relaxation",
                    )
                    comparison = render_comparison(
                        atoms,
                        relaxed,
                        result_visual_dir
                        / f"05_06_{safe_adsorbate}_{index}_before_after.jpg",
                        before_title="Before adsorption",
                        after_title=f"{adsorbate} relaxed",
                    )
                    item_record["visuals"] = {
                        "before_adsorption": before_adsorption,
                        "after_relaxation": relaxed_previews,
                        "comparison": comparison,
                    }
                normalized_top[adsorbate].append(item_record)

        base_result.update(
            {
                "mode": "sage_screening",
                "material_class": material_class,
                "valid": any(normalized_top.values()),
                "n_seed_sites": len(sites),
                "top_results": normalized_top,
                "screening_stats": _jsonable(stats),
                "raw_outcome_counts": {
                    adsorbate: len(items) for adsorbate, items in raw.items()
                },
            }
        )

        if reaction.upper() == "HER" and bool(screening.get("her_che_enabled", True)):
            her_items = [
                item
                for adsorbate, items in top.items()
                if str(adsorbate).replace("*", "").strip().upper() == "H"
                for item in items
                if bool(getattr(item, "valid", False))
            ]
            ranked_sites = [getattr(item, "site", None) for item in her_items]
            ranked_sites = [site for site in ranked_sites if site is not None]
            if not ranked_sites:
                raise RuntimeError(
                    "HER pre-screening produced no valid H* site, so ΔG_H was not "
                    "calculated and this candidate cannot be marked completed."
                )

            context.report_progress(
                1,
                2,
                "UMA CHE: relaxing clean slab, H2, and slab+H",
            )
            thermodynamics = run_her_che(
                candidate_path=payload["candidate_path"],
                atoms=atoms,
                material_class=material_class,
                ranked_sites=ranked_sites,
                output_dir=context.job_dir / "che",
                max_sites=int(screening.get("che_max_sites", 6)),
                relax_mode=str(screening.get("che_relax_mode", "Fast")),
                use_net_correction=bool(
                    screening.get("che_use_net_correction", True)
                ),
                thermo_mode=str(
                    screening.get(
                        "che_thermo_mode",
                        "CHE correction (fast screening)",
                    )
                ),
            )
            best = dict(thermodynamics["best"])
            base_result.update(
                {
                    "mode": "sage_screening_plus_che",
                    "valid": True,
                    "thermodynamics": thermodynamics,
                    "delta_g_h_eV": best["delta_g_h_eV"],
                    "abs_delta_g_h_eV": best["abs_delta_g_h_eV"],
                    "calculation_engine": {
                        "pre_screening": "CHGNet",
                        "thermodynamics": thermodynamics["method"],
                        "model": thermodynamics["model"],
                        "device": thermodynamics["device"],
                    },
                }
            )
            base_result["structure_metrics"].update(
                {
                    "che_slab_atom_count": thermodynamics.get("slab_atom_count"),
                    "che_slab_h_atom_count": thermodynamics.get("slab_h_atom_count"),
                    "layer_count": thermodynamics.get("layers"),
                    "vacuum_z_A": thermodynamics.get("vacuum_z_A"),
                }
            )
            context.report_progress(
                2,
                2,
                (
                    f"ΔG_H={float(best['delta_g_h_eV']):+.3f} eV · "
                    f"{thermodynamics['model']} · {thermodynamics['device']}"
                ),
            )
        return base_result

    @staticmethod
    def _screen_record(item: Any) -> dict[str, Any]:
        return {
            "label": item.label,
            "kind": item.kind,
            "adsorbate": item.adsorbate,
            "energy_eV": float(item.energy),
            "energy_per_atom_eV": float(item.e_per_atom),
            "valid": bool(item.valid),
            "reason": item.reason,
            "converged": bool(item.converged),
            "minimum_distance_A": float(item.dmin),
            "lateral_displacement_A": float(item.lateral_disp),
            "initial_site_kind": item.initial_site_kind,
            "final_site_kind": item.final_site_kind,
            "migrated": bool(item.migrated),
            "qc_flags": item.qc_flags,
        }
