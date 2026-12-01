from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from ..adapters.base import JobContext, JobExecutor
from ..enums import JobStatus, SourceKind, StructureKind
from ..schemas import BatchRequest, CandidatePlan
from ..visualization import render_structure_views
from .gateway import SageCandidateExecutor, SageCandidatePlanner, _jsonable, _module


_MP_ID = re.compile(r"^(?:mp|mvc)-\d+$", re.IGNORECASE)


def _spawn(
    plans: list[CandidatePlan],
    *,
    status: JobStatus,
    selection_group: str | None = None,
) -> dict[str, Any]:
    return {
        "status": status.value,
        "selection_group": selection_group,
        "plans": [plan.model_dump(mode="json") for plan in plans],
    }


class SageWorkflowExecutor(JobExecutor):
    """Execute source resolution, structure preparation, and candidate calculation."""

    def execute(self, payload: dict[str, Any], context: JobContext) -> dict[str, Any]:
        job_type = str(payload.get("job_type", ""))
        if job_type == "resolve_source":
            return self._resolve_source(payload, context)
        if job_type == "prepare_structure":
            return self._prepare_structure(payload, context)
        if job_type == "calculate_candidate":
            return SageCandidateExecutor().execute(payload, context)
        raise ValueError(f"Unsupported workflow job type: {job_type!r}")

    def _resolve_source(self, payload: dict[str, Any], context: JobContext) -> dict[str, Any]:
        request = BatchRequest.model_validate(payload["request"])
        source = request.source
        context.report_progress(1, 3, "resolving structure source")
        if source.kind in {SourceKind.CIF_PATH, SourceKind.SAGE_ARTIFACT}:
            resolved = [self._resolve_local_source(request, context)]
            requires_selection = False
        elif source.kind == SourceKind.MATERIALS_PROJECT:
            resolved = self._resolve_materials_project(request, context)
            requires_selection = len(resolved) > 1
        else:
            raise ValueError(f"Unsupported structure source: {source.kind}")

        plans: list[CandidatePlan] = []
        for index, item in enumerate(resolved, start=1):
            identity = str(item["source_id"]).replace("/", "_").replace(" ", "_")
            candidate_id = f"source_{identity}_{index}"
            plans.append(
                CandidatePlan(
                    candidate_id=candidate_id,
                    label=str(item.get("label") or identity),
                    payload={
                        "job_type": "prepare_structure",
                        "selection_group": "source",
                        "request": request.model_dump(mode="json"),
                        "resolved_source_path": item["structure_path"],
                        "resolved_structure_kind": item["structure_kind"],
                        "source_metadata": item["metadata"],
                        "preview_paths": item.get("preview_paths", {}),
                    },
                )
            )

        context.report_progress(3, 3, "source choices stored")
        return {
            "job_type": "resolve_source",
            "valid": bool(plans),
            "source_choice_count": len(plans),
            "requires_user_selection": requires_selection,
            "_spawn": _spawn(
                plans,
                status=(
                    JobStatus.AWAITING_SELECTION
                    if requires_selection
                    else JobStatus.QUEUED
                ),
                selection_group="source" if requires_selection else None,
            ),
        }

    def _resolve_local_source(
        self,
        request: BatchRequest,
        context: JobContext,
    ) -> dict[str, Any]:
        ase_io = _module("ase.io")
        cifgen = _module("ocp_app.core.cifgen")
        path = request.source.local_path
        if path is None or not path.is_file():
            raise FileNotFoundError(f"CIF source not found: {path}")
        atoms = ase_io.read(str(path))
        structure_kind = self._infer_structure_kind(atoms, request.source.structure_kind)
        session_source = dict(request.metadata.get("source_metadata") or {})
        allowed_metadata = {
            key: session_source[key]
            for key in (
                "source",
                "material_id",
                "formula",
                "energy_above_hull_eV_per_atom",
                "symmetry",
                "n_atoms",
            )
            if key in session_source
        }
        label = (
            f"{allowed_metadata.get('formula')} · {allowed_metadata.get('material_id')}"
            if allowed_metadata.get("formula") and allowed_metadata.get("material_id")
            else path.name
        )
        return self._store_resolved_structure(
            atoms,
            context,
            cifgen=cifgen,
            source_id=path.stem,
            label=label,
            structure_kind=structure_kind,
            metadata={
                "source": (
                    "sage_artifact"
                    if request.source.kind == SourceKind.SAGE_ARTIFACT
                    else "uploaded_cif"
                ),
                "original_path": str(path.resolve()),
                **allowed_metadata,
            },
        )

    def _resolve_materials_project(
        self,
        request: BatchRequest,
        context: JobContext,
    ) -> list[dict[str, Any]]:
        query = request.source.value.strip()
        api_key = os.getenv("MP_API_KEY")
        if not api_key:
            raise RuntimeError(
                "MP_API_KEY is not configured in the worker environment. "
                "The key must not be entered in the SAGE_AI page."
            )
        try:
            from mp_api.client import MPRester
            from pymatgen.io.ase import AseAtomsAdaptor
        except Exception as exc:
            raise RuntimeError(
                "The current mp-api client is unavailable in ocp-env. "
                "Install a compatible mp-api version; legacy pymatgen MPRester is not used."
            ) from exc

        cifgen = _module("ocp_app.core.cifgen")
        try:
            with MPRester(api_key) as mpr:
                if _MP_ID.fullmatch(query):
                    structure = mpr.get_structure_by_material_id(query)
                    documents = [
                        {
                            "material_id": query,
                            "formula_pretty": structure.composition.reduced_formula,
                            "structure": structure,
                            "energy_above_hull": None,
                            "symmetry": None,
                        }
                    ]
                else:
                    search_kwargs: dict[str, Any] = {
                        "fields": [
                            "material_id",
                            "formula_pretty",
                            "structure",
                            "energy_above_hull",
                            "symmetry",
                        ],
                        "chunk_size": 8,
                        "num_chunks": 1,
                    }
                    if "-" in query:
                        search_kwargs["chemsys"] = query
                    else:
                        search_kwargs["formula"] = query
                    raw_docs = mpr.materials.summary.search(**search_kwargs)
                    documents = []
                    for doc in raw_docs:
                        documents.append(
                            {
                                "material_id": str(doc.material_id),
                                "formula_pretty": str(doc.formula_pretty),
                                "structure": doc.structure,
                                "energy_above_hull": (
                                    None
                                    if doc.energy_above_hull is None
                                    else float(doc.energy_above_hull)
                                ),
                                "symmetry": _jsonable(doc.symmetry),
                            }
                        )
        except Exception as exc:
            raise RuntimeError(
                f"Materials Project source resolution failed for query {query!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        if not documents:
            raise ValueError(f"No Materials Project structures matched {query!r}.")
        documents.sort(
            key=lambda item: (
                float("inf")
                if item["energy_above_hull"] is None
                else float(item["energy_above_hull"]),
                item["material_id"],
            )
        )
        resolved: list[dict[str, Any]] = []
        for document in documents[:8]:
            atoms = AseAtomsAdaptor.get_atoms(document["structure"])
            resolved.append(
                self._store_resolved_structure(
                    atoms,
                    context,
                    cifgen=cifgen,
                    source_id=document["material_id"],
                    label=f"{document['formula_pretty']} · {document['material_id']}",
                    structure_kind=StructureKind.BULK.value,
                    metadata={
                        "source": "materials_project",
                        "material_id": document["material_id"],
                        "formula": document["formula_pretty"],
                        "energy_above_hull_eV_per_atom": document["energy_above_hull"],
                        "symmetry": document["symmetry"],
                    },
                )
            )
        return resolved

    def _store_resolved_structure(
        self,
        atoms,
        context: JobContext,
        *,
        cifgen,
        source_id: str,
        label: str,
        structure_kind: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        batch_dir = context.job_dir.parents[1]
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(source_id))
        structure_dir = batch_dir / "structures" / "sources" / safe_id
        visual_dir = batch_dir / "visuals" / "sources" / safe_id
        structure_path = structure_dir / "00_source.cif"
        cifgen.save_atoms_to_cif(atoms, structure_path)
        previews = render_structure_views(
            atoms,
            visual_dir,
            prefix="00_source",
            title=label,
        )
        return {
            "source_id": source_id,
            "label": label,
            "structure_path": str(structure_path.resolve()),
            "structure_kind": structure_kind,
            "metadata": {**metadata, "n_atoms": int(len(atoms))},
            "preview_paths": previews,
        }

    def _prepare_structure(self, payload: dict[str, Any], context: JobContext) -> dict[str, Any]:
        request = BatchRequest.model_validate(payload["request"])
        source_update = {
            "kind": SourceKind.SAGE_ARTIFACT.value,
            "value": payload["resolved_source_path"],
            "structure_kind": payload["resolved_structure_kind"],
        }
        resolved_request = request.model_copy(
            update={"source": request.source.model_copy(update=source_update)}
        )
        context.report_progress(1, 2, "generating surfaces and substitution candidates")
        plans = list(
            SageCandidatePlanner().plan(
                resolved_request,
                batch_id=context.batch_id,
                batch_dir=context.job_dir.parents[1],
            )
        )
        for plan in plans:
            plan.payload["job_type"] = "calculate_candidate"
            plan.payload["selection_group"] = "candidate"
            plan.payload["source_metadata"] = payload.get("source_metadata", {})
        auto_approve = bool(request.metadata.get("auto_approve_candidates", False))
        context.report_progress(2, 2, "candidate choices stored")
        return {
            "job_type": "prepare_structure",
            "valid": bool(plans),
            "candidate_choice_count": len(plans),
            "requires_user_selection": not auto_approve,
            "source_metadata": payload.get("source_metadata", {}),
            "_spawn": _spawn(
                plans,
                status=(
                    JobStatus.QUEUED
                    if auto_approve
                    else JobStatus.AWAITING_SELECTION
                ),
                selection_group=None if auto_approve else "candidate",
            ),
        }

    @staticmethod
    def _infer_structure_kind(atoms, requested: StructureKind | str) -> str:
        if str(requested) in {StructureKind.BULK.value, StructureKind.SLAB.value}:
            return str(requested)
        try:
            import numpy as np

            pbc = atoms.get_pbc()
            z = atoms.get_positions()[:, 2]
            cell_z = float(np.linalg.norm(atoms.get_cell()[2]))
            occupied = float(np.max(z) - np.min(z)) if len(z) else 0.0
            vacuum = max(0.0, cell_z - occupied)
            if not bool(pbc[2]) or vacuum >= 5.0:
                return StructureKind.SLAB.value
        except Exception:
            pass
        return StructureKind.BULK.value
