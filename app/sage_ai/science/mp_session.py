from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

from ..input_validation import normalize_materials_project_query
from ..visualization import render_structure_views


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="json"))
    return str(value)


def fetch_materials_project_choices(
    query: str,
    *,
    api_key: str,
    data_dir: str | Path,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Resolve MP structures in the UI session and return only local artifacts.

    The caller-owned API key is used for this call only. It is never included
    in the returned records or written to disk, so queued Worker jobs receive a
    local CIF path instead of a credential.
    """
    clean_query = normalize_materials_project_query(query)
    clean_key = str(api_key or "").strip()
    if not clean_key:
        raise ValueError("Set your Materials Project API key.")
    try:
        from mp_api.client import MPRester
    except Exception as exc:
        raise RuntimeError(
            "Could not import the mp-api client. For a Python 3.10 OCP environment, use "
            "`mp-api==0.45.13 emmet-core==0.85.1`. "
            f"Cause: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        from pymatgen.io.ase import AseAtomsAdaptor
    except Exception as exc:
        raise RuntimeError(
            "Could not import the pymatgen ASE adaptor. "
            f"Cause: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        from ocp_app.core.cifgen import save_atoms_to_cif
    except Exception as exc:
        raise RuntimeError(
            "Could not import ocp_app.core.cifgen from SAGE. "
            "Run `python -m streamlit run app/SAGE_AI.py` from the project root. "
            f"Cause: {type(exc).__name__}: {exc}"
        ) from exc

    fields = [
        "material_id",
        "formula_pretty",
        "structure",
        "energy_above_hull",
        "symmetry",
    ]
    search_kwargs: dict[str, Any] = {
        "fields": fields,
        "chunk_size": int(limit),
        "num_chunks": 1,
    }
    lowered = clean_query.lower()
    if lowered.startswith(("mp-", "mvc-")):
        search_kwargs["material_ids"] = [clean_query]
    elif "-" in clean_query:
        search_kwargs["chemsys"] = clean_query
    else:
        search_kwargs["formula"] = clean_query

    try:
        with MPRester(clean_key) as mpr:
            documents = list(mpr.materials.summary.search(**search_kwargs))
    except Exception as exc:
        raise RuntimeError(
            "Materials Project search failed. Check your API key, search query, and network connection. "
            f"({type(exc).__name__})"
        ) from exc
    if not documents:
        raise ValueError("No matching Materials Project structures were found.")

    documents.sort(
        key=lambda doc: (
            float("inf")
            if getattr(doc, "energy_above_hull", None) is None
            else float(doc.energy_above_hull),
            str(doc.material_id),
        )
    )
    cache_key = sha256(clean_query.encode("utf-8")).hexdigest()[:16]
    root = Path(data_dir) / "source_cache" / "materials_project" / cache_key
    choices: list[dict[str, Any]] = []
    for document in documents[: int(limit)]:
        material_id = str(document.material_id)
        formula = str(document.formula_pretty)
        structure_dir = root / material_id
        structure_path = structure_dir / "00_mp_source.cif"
        atoms = AseAtomsAdaptor.get_atoms(document.structure)
        save_atoms_to_cif(atoms, structure_path)
        previews = render_structure_views(
            atoms,
            structure_dir / "visuals",
            prefix="00_mp_source",
            title=f"{formula} · {material_id}",
        )
        choices.append(
            {
                "label": f"{formula} · {material_id}",
                "structure_path": str(structure_path.resolve()),
                "preview_paths": previews,
                "metadata": {
                    "source": "materials_project_session_bridge",
                    "material_id": material_id,
                    "formula": formula,
                    "energy_above_hull_eV_per_atom": (
                        None
                        if getattr(document, "energy_above_hull", None) is None
                        else float(document.energy_above_hull)
                    ),
                    "symmetry": _jsonable(getattr(document, "symmetry", None)),
                    "n_atoms": int(len(atoms)),
                },
            }
        )
    return choices
