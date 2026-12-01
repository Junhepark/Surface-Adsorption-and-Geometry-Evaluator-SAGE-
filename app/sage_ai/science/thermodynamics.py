from __future__ import annotations

import csv
import importlib
import math
from pathlib import Path
import re
from types import ModuleType
from typing import Any, Iterable, Mapping


class HerCheError(RuntimeError):
    """Raised when SAGE cannot produce a scientifically usable HER result."""


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a"}:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _bool_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _estimate_surface_geometry(atoms: Any) -> tuple[float, int]:
    """Return a conservative vacuum target and an approximate z-layer count."""
    try:
        positions = atoms.get_positions()
        z_values = sorted(float(row[2]) for row in positions)
        cell = atoms.get_cell()
        cell_z = math.sqrt(sum(float(value) ** 2 for value in cell[2]))
        occupied_z = max(z_values) - min(z_values) if z_values else 0.0
        vacuum_z = max(0.0, cell_z - occupied_z)
    except Exception:
        return 20.0, 4

    layers: list[float] = []
    for z_value in z_values:
        if not layers or abs(z_value - layers[-1]) > 0.65:
            layers.append(z_value)
        else:
            layers[-1] = 0.5 * (layers[-1] + z_value)
    return max(20.0, vacuum_z), max(1, len(layers))


def _safe_site_label(index: int, site: Any) -> str:
    kind = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(getattr(site, "kind", "site")))
    return f"pre_{index:02d}_{kind or 'site'}"


def _existing_structure_path(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text).expanduser()
    return str(path.resolve()) if path.is_file() else None


def _initial_structure_path(source: Mapping[str, Any]) -> str | None:
    """Locate the pre-relaxation structure produced by the SAGE CHE core."""
    for key in ("initial_structure_cif", "raw_structure_cif"):
        found = _existing_structure_path(source.get(key))
        if found:
            return found
    relaxed = _existing_structure_path(source.get("structure_cif"))
    if relaxed:
        relaxed_path = Path(relaxed)
        inferred = relaxed_path.with_name(f"{relaxed_path.stem}_initial{relaxed_path.suffix}")
        if inferred.is_file():
            return str(inferred.resolve())
    return None


def _read_rows(path: Path, *, e_h2: float | None) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    normalized: list[dict[str, Any]] = []
    for source in rows:
        delta_g = _finite_float(source.get("ΔG_H (eV)"))
        delta_g_che = _finite_float(source.get("ΔG_H_CHE (eV)"))
        if delta_g is None:
            delta_g = delta_g_che
        delta_e = _finite_float(source.get("ΔE_H_user (eV)"))
        if delta_e is None:
            delta_e = _finite_float(source.get("ΔE_H (eV)"))
        e_slab = _finite_float(source.get("E_slab_user (eV)"))
        if e_slab is None:
            e_slab = _finite_float(source.get("E_slab (eV)"))

        relaxed_structure = _existing_structure_path(
            source.get("relaxed_structure_cif") or source.get("structure_cif")
        )
        record = {
            "site": source.get("site") or "unknown",
            "site_label": source.get("site_label") or source.get("site") or "unknown",
            "delta_g_h_eV": delta_g,
            "abs_delta_g_h_eV": abs(delta_g) if delta_g is not None else None,
            "delta_g_h_che_eV": delta_g_che,
            "delta_g_h_local_eV": _finite_float(source.get("ΔG_H_local (eV)")),
            "delta_e_h_eV": delta_e,
            "e_slab_eV": e_slab,
            "e_slab_h_eV": _finite_float(source.get("E_slab+H_user (eV)")),
            "e_h2_eV": e_h2,
            "n_slab_atoms": int(float(source["n_slab_atoms"]))
            if _finite_float(source.get("n_slab_atoms")) is not None
            else None,
            "n_slab_h_atoms": int(float(source["n_slab_atoms"])) + 1
            if _finite_float(source.get("n_slab_atoms")) is not None
            else None,
            "layers": int(float(source["layers"]))
            if _finite_float(source.get("layers")) is not None
            else None,
            "vacuum_z_A": _finite_float(source.get("vac_z(Å)")),
            "thermo_mode": source.get("thermo_mode") or "CHE correction (fast screening)",
            "model": source.get("MODEL") or None,
            "device": source.get("DEVICE") or None,
            # Keep structure_cif for compatibility, but expose the scientific
            # stages explicitly so the UI never needs to infer meaning from a
            # nested result key or filename.
            "structure_cif": relaxed_structure,
            "initial_structure_cif": _initial_structure_path(source),
            "relaxed_structure_cif": relaxed_structure,
            "initial_site_kind": source.get("initial_site_kind") or None,
            "final_site_kind": source.get("final_site_kind") or None,
            "migrated": _bool_value(source.get("migrated")),
            "duplicate_final_site": _bool_value(source.get("is_duplicate")),
            "slab_relax_drop_warning": _bool_value(source.get("slab_relax_drop")),
            "converged": "unconverged" not in str(source.get("qc_flags", "")).lower(),
            "qc_flags": source.get("qc_flags") or "",
            "minimum_vacuum_warning": _bool_value(source.get("vac_warning")),
            "raw": dict(source),
        }
        normalized.append(record)
    return normalized


def run_her_che(
    *,
    candidate_path: str | Path,
    atoms: Any,
    material_class: str,
    ranked_sites: Iterable[Any],
    output_dir: str | Path,
    max_sites: int = 6,
    relax_mode: str = "Fast",
    use_net_correction: bool = True,
    thermo_mode: str = "CHE correction (fast screening)",
    che_module: ModuleType | Any | None = None,
) -> dict[str, Any]:
    """Run SAGE's UMA-backed HER CHE workflow and normalize its CSV output.

    CHGNet ranking is used only to choose promising coordinates. The returned
    adsorption free energy comes from SAGE's clean-slab, H2, and slab+H UMA
    energy path; a CHGNet total energy is never relabelled as delta G_H.
    """
    material_type = str(material_class).strip().lower()
    if material_type not in {"metal", "oxide"}:
        raise HerCheError(
            f"HER CHE currently supports SAGE material classes 'metal' and 'oxide', "
            f"not {material_class!r}."
        )

    selected_sites = list(ranked_sites)[: max(1, int(max_sites))]
    if not selected_sites:
        raise HerCheError("No valid H* adsorption site survived pre-screening.")

    module = che_module
    if module is None:
        try:
            module = importlib.import_module("ocp_app.core.anchors.CHE_mode")
        except Exception as exc:
            raise HerCheError(
                "SAGE HER CHE could not start. Check the FairChem/UMA installation "
                "and model access in the worker environment."
            ) from exc
    runner = getattr(module, "_run_her_che", None)
    if not callable(runner):
        raise HerCheError(
            "This SAGE core does not expose the expected HER CHE integration point "
            "ocp_app.core.anchors.CHE_mode._run_her_che."
        )

    candidate = Path(candidate_path).expanduser().resolve()
    if not candidate.is_file():
        raise HerCheError(f"Substituted candidate CIF was not found: {candidate}")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    vacuum_z, layers = _estimate_surface_geometry(atoms)
    site_map: Mapping[str, Any] = {
        _safe_site_label(index, site): site
        for index, site in enumerate(selected_sites, start=1)
    }

    try:
        csv_value, meta_value = runner(
            mtype=material_type,
            user_slab_cif=str(candidate),
            out_root=output,
            sites=[],
            vac_z=float(vacuum_z),
            layers=int(layers),
            export_absolute=True,
            use_net_corr=bool(use_net_correction),
            gas="H2",
            relax_mode=str(relax_mode),
            user_ads_sites=site_map,
            thermo_mode=str(thermo_mode),
        )
    except Exception as exc:
        raise HerCheError(f"SAGE HER CHE/UMA calculation failed: {type(exc).__name__}: {exc}") from exc

    csv_path = Path(str(csv_value)).expanduser().resolve()
    if not csv_path.is_file():
        raise HerCheError(f"SAGE HER CHE did not create its result CSV: {csv_path}")
    meta = dict(meta_value or {})
    e_h2 = _finite_float(meta.get("E_H2"))
    rows = _read_rows(csv_path, e_h2=e_h2)
    valid_rows = [row for row in rows if row["delta_g_h_eV"] is not None]
    if not valid_rows:
        raise HerCheError(
            "SAGE HER CHE finished without a finite ΔG_H value; the job is not "
            "marked completed. Inspect the CHE CSV and worker error record."
        )
    valid_rows.sort(key=lambda row: float(row["abs_delta_g_h_eV"]))

    best = valid_rows[0]
    model = meta.get("Model") or best.get("model") or "unknown"
    device = meta.get("Device") or best.get("device") or "unknown"
    correction = _finite_float((meta.get("thermo") or {}).get("NET_CORR"))
    clean_relaxed_path = _existing_structure_path(output / "slab" / "user_slab_relaxed.cif")
    return {
        "status": "completed",
        "reaction": "HER",
        "method": "SAGE CHE / UMA",
        "model": str(model),
        "device": str(device),
        "csv_path": str(csv_path),
        "input_slab_cif": str(candidate),
        "relaxed_clean_slab_cif": clean_relaxed_path,
        "meta": meta,
        "thermo_mode": str(thermo_mode),
        "che_correction_eV": correction,
        "evaluated_site_count": len(rows),
        "valid_result_count": len(valid_rows),
        "slab_atom_count": best.get("n_slab_atoms"),
        "slab_h_atom_count": best.get("n_slab_h_atoms"),
        "layers": best.get("layers") or int(layers),
        "vacuum_z_A": best.get("vacuum_z_A") or float(vacuum_z),
        "results": valid_rows,
        "best": best,
        "formula": "ΔG_H = E(slab+H) - E(slab) - 1/2 E(H2) + ΔG_correction",
    }
