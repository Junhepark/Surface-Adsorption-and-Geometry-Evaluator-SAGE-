from __future__ import annotations

from pathlib import Path
from typing import Any

from ..schemas import StructureProfile


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _infer_structure_kind(atoms) -> str:
    try:
        import numpy as np

        periodic = tuple(bool(value) for value in atoms.get_pbc())
        positions = atoms.get_positions()
        cell_z = float(np.linalg.norm(atoms.get_cell()[2]))
        occupied_z = (
            float(np.max(positions[:, 2]) - np.min(positions[:, 2]))
            if len(positions)
            else 0.0
        )
        vacuum_z = max(0.0, cell_z - occupied_z)
        if not periodic[2] or vacuum_z >= 5.0:
            return "slab"
    except Exception:
        pass
    return "bulk"


def build_structure_profile(
    structure_path: str | Path,
    *,
    source_kind: str,
    metadata: dict[str, Any] | None = None,
    structure_kind_hint: str | None = None,
) -> StructureProfile:
    """Read a selected local structure before any execution plan is produced."""

    path = Path(structure_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"The selected structure file does not exist: {path}")
    try:
        from ase.io import read
    except Exception as exc:
        raise RuntimeError(
            "ASE is required for structure analysis. Run `python -m pip install -e .` in ocp-env "
            "and restart the application."
        ) from exc

    try:
        atoms = read(str(path))
    except Exception as exc:
        raise RuntimeError(f"Could not read the selected structure: {type(exc).__name__}: {exc}") from exc
    if len(atoms) < 1:
        raise ValueError("The selected structure contains no atoms.")

    selected_metadata = dict(metadata or {})
    symbols = list(atoms.get_chemical_symbols())
    elements = list(dict.fromkeys(symbols))
    if selected_metadata.get("formula"):
        formula = str(selected_metadata["formula"])
    else:
        try:
            formula = str(atoms.get_chemical_formula(mode="metal"))
        except Exception:
            formula = str(atoms.get_chemical_formula())
    periodic_axes = tuple(bool(value) for value in atoms.get_pbc())
    lengths = tuple(float(value) for value in atoms.get_cell().lengths())
    angles = tuple(float(value) for value in atoms.get_cell().angles())
    try:
        volume_value = float(atoms.get_volume())
        volume = volume_value if volume_value >= 0.0 else None
    except Exception:
        volume = None

    hinted = str(structure_kind_hint or "").strip().lower()
    structure_kind = hinted if hinted in {"bulk", "slab"} else _infer_structure_kind(atoms)
    source_id = selected_metadata.get("material_id") or selected_metadata.get("source_id")
    return StructureProfile(
        structure_path=str(path),
        source_kind=source_kind,
        source_id=str(source_id) if source_id else None,
        formula=formula,
        elements=elements,
        atom_count=int(len(atoms)),
        structure_kind=structure_kind,
        periodic_axes=periodic_axes,
        cell_lengths=lengths,
        cell_angles=angles,
        volume=volume,
        metadata=_jsonable(selected_metadata),
    )
