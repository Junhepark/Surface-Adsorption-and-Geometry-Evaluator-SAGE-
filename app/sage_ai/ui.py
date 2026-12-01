from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
from typing import Any

from .agents.base import BaseAgent
from .agents.null import NullAgent
from .agents.ollama import OllamaAgent, OllamaAgentConfig
from .agents.openai_agent import OpenAIAgent, OpenAIAgentConfig
from .agents.prompts import AGENT_CONTRACT_VERSION
from .config import Settings
from .embedded_worker import EmbeddedWorkerController, get_embedded_worker
from .enums import BatchStatus, JobStatus, TERMINAL_BATCH_STATUSES
from .input_validation import (
    InvalidMaterialsProjectQuery,
    normalize_materials_project_query,
)
from .orchestrator import Orchestrator, RequestRejected
from .pet import pet_for_batch_status
from .plan_guard import reconcile_structure_plan
from .schemas import BatchRequest, ParsedIntent, StructureAwarePlan, StructureProfile
from .science.mp_session import fetch_materials_project_choices
from .science.profile import build_structure_profile
from .visualization import StructureViewerError, render_structure_viewer


ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn"
).split()

ADSORBATE_REGISTRY = {
    "Structure preparation only": [],
    "HER": ["H*"],
    "CO2RR": ["COOH*", "CO*", "CHO*", "CH2O*", "CH3O*"],
    "OER": ["OH*", "O*", "OOH*"],
}

LLM_PROVIDERS = ["Disabled", "Local Ollama", "OpenAI API"]


def _save_upload(uploaded_file, data_dir: Path) -> Path:
    content = uploaded_file.getvalue()
    digest = sha256(content).hexdigest()[:16]
    suffix = Path(uploaded_file.name).suffix.lower() or ".cif"
    path = data_dir / "uploads" / f"{digest}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)
    return path.resolve()


def _jpg_paths(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for item in value.values():
            found.extend(_jpg_paths(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_jpg_paths(item))
    elif isinstance(value, str) and value.lower().endswith((".jpg", ".jpeg")):
        if Path(value).is_file() and value not in found:
            found.append(value)
    return found


def _structure_paths(value: Any, *, prefix: str = "") -> list[tuple[str, str]]:
    """Collect persisted structures from nested queue payloads and results."""
    found: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            label = f"{prefix} · {key}" if prefix else str(key)
            found.extend(_structure_paths(item, prefix=label))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            label = f"{prefix} · {index + 1}" if prefix else str(index + 1)
            found.extend(_structure_paths(item, prefix=label))
    elif isinstance(value, str):
        suffix = Path(value).suffix.lower()
        if suffix in {".cif", ".mcif", ".xyz", ".pdb", ".sdf", ".mol2", ".vasp"}:
            path = Path(value)
            if path.is_file():
                found.append((prefix or path.name, str(path.resolve())))

    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, path in found:
        if path not in seen:
            seen.add(path)
            unique.append((label, path))
    return unique


def _her_summary_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    thermodynamics = dict(result.get("thermodynamics") or {})
    rows: list[dict[str, Any]] = []
    for item in thermodynamics.get("results") or []:
        rows.append(
            {
                "Adsorption site": item.get("site_label") or item.get("site") or "unknown",
                "Final site": item.get("final_site_kind") or item.get("site") or "unknown",
                "ΔG_H (eV)": item.get("delta_g_h_eV"),
                "|ΔG_H| (eV)": item.get("abs_delta_g_h_eV"),
                "ΔE_H (eV)": item.get("delta_e_h_eV"),
                "E(slab) (eV)": item.get("e_slab_eV"),
                "E(slab+H) (eV)": item.get("e_slab_h_eV"),
                "E(H2) (eV)": item.get("e_h2_eV"),
                "Slab atom count": item.get("n_slab_atoms"),
                "Slab+H atom count": item.get("n_slab_h_atoms"),
                "Layer count": item.get("layers"),
                "Vacuum (Å)": item.get("vacuum_z_A"),
                "Migrated": item.get("migrated"),
                "QA/QC": item.get("qc_flags") or "Passed",
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            float("inf") if row["|ΔG_H| (eV)"] is None else float(row["|ΔG_H| (eV)"])
        ),
    )


def _batch_her_rows(jobs: list[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for job_index, job in enumerate(jobs, start=1):
        result = dict(job.result or {})
        thermodynamics = dict(result.get("thermodynamics") or {})
        facet = dict(result.get("final_facet") or {})
        miller = facet.get("miller") or result.get("source_facet")
        for item in thermodynamics.get("results") or []:
            rows.append(
                {
                    "Candidate": f"Candidate {job_index}",
                    "Facet": str(tuple(miller)) if miller else "unknown",
                    "Adsorption site": item.get("site_label") or item.get("site") or "unknown",
                    "Final site": item.get("final_site_kind") or item.get("site") or "unknown",
                    "ΔG_H (eV)": item.get("delta_g_h_eV"),
                    "|ΔG_H| (eV)": item.get("abs_delta_g_h_eV"),
                    "Slab atoms": item.get("n_slab_atoms"),
                    "Slab+H atoms": item.get("n_slab_h_atoms"),
                    "Vacuum (Å)": item.get("vacuum_z_A"),
                    "Model": thermodynamics.get("model") or item.get("model"),
                    "Device": thermodynamics.get("device") or item.get("device"),
                    "QA/QC": item.get("qc_flags") or "Passed",
                }
            )
    return sorted(
        rows,
        key=lambda row: (
            float("inf") if row["|ΔG_H| (eV)"] is None else float(row["|ΔG_H| (eV)"])
        ),
    )


def _organized_result_rows(
    payload: dict[str, Any],
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(category: str, name: str, value: Any, unit: str = "") -> None:
        if value is None or value == "" or value == [None, None]:
            return
        rows.append({"Category": category, "Item": name, "Value": value, "Unit / description": unit})

    structure = dict(result.get("structure_metrics") or {})
    thermo = dict(result.get("thermodynamics") or {})
    best = dict(thermo.get("best") or {})
    final_facet = dict(result.get("final_facet") or {})
    xy_repeat = structure.get("xy_repeat")
    xy_text = None
    if isinstance(xy_repeat, (list, tuple)) and len(xy_repeat) >= 2:
        if xy_repeat[0] is not None and xy_repeat[1] is not None:
            xy_text = f"{xy_repeat[0]} × {xy_repeat[1]} × 1"

    add("Job", "Candidate ID", result.get("candidate_id") or payload.get("candidate_id"))
    add("Job", "Calculation mode", result.get("mode"))
    add("Structure", "Material class", result.get("material_class"))
    add("Structure", "Final facet", final_facet.get("miller") or result.get("source_facet"))
    add("Structure", "Facet assignment status", final_facet.get("status"))
    add("Structure", "Source atom count", structure.get("source_atom_count"), "atoms")
    add("Structure", "Conditioned slab atom count", structure.get("conditioned_slab_atom_count"), "atoms")
    add("Structure", "Substitution candidate atom count", structure.get("candidate_atom_count"), "atoms")
    add("Structure", "CHE clean slab atom count", structure.get("che_slab_atom_count"), "atoms")
    add("Structure", "CHE slab+H atom count", structure.get("che_slab_h_atom_count"), "atoms")
    add("Structure", "Atom limit", structure.get("atom_limit"), "atoms")
    add("Structure", "XY repeats", xy_text)
    add("Structure", "Surface length a", structure.get("surface_length_a_A"), "Å")
    add("Structure", "Surface length b", structure.get("surface_length_b_A"), "Å")
    add("Structure", "Surface area", structure.get("surface_area_A2"), "Å²")
    add("Structure", "Slab thickness", structure.get("slab_thickness_A"), "Å")
    add("Structure", "Layer count", structure.get("layer_count") or thermo.get("layers"), "layers")
    add("Structure", "Applied vacuum", structure.get("vacuum_z_A") or thermo.get("vacuum_z_A"), "Å")
    add("Screening", "Initial adsorption site count", result.get("n_seed_sites"), "sites")
    add("Thermodynamics", "Sites evaluated with CHE", thermo.get("evaluated_site_count"), "sites")
    add("Thermodynamics", "Sites with valid ΔG_H", thermo.get("valid_result_count"), "sites")
    add("Thermodynamics", "Best site", best.get("site_label") or best.get("site"))
    add("Thermodynamics", "Best ΔG_H", best.get("delta_g_h_eV"), "eV")
    add("Thermodynamics", "Best |ΔG_H|", best.get("abs_delta_g_h_eV"), "eV")
    add("Thermodynamics", "ΔE_H", best.get("delta_e_h_eV"), "eV")
    add("Thermodynamics", "E(clean slab)", best.get("e_slab_eV"), "eV")
    add("Thermodynamics", "E(slab+H)", best.get("e_slab_h_eV"), "eV")
    add("Thermodynamics", "E(H₂)", best.get("e_h2_eV"), "eV")
    add("Thermodynamics", "CHE correction", thermo.get("che_correction_eV"), "eV")
    add("Calculation", "Thermodynamic model", thermo.get("model"))
    add("Calculation", "Calculation device", thermo.get("device"))
    add("Calculation", "Thermodynamic mode", thermo.get("thermo_mode"))
    add("QA/QC", "Structure validation", result.get("validation_status"))
    add("QA/QC", "Adsorption site migration", best.get("migrated"))
    add("QA/QC", "Flags", best.get("qc_flags") or "Passed")
    return rows


def _render_her_result(st, result: dict[str, Any]) -> None:
    thermodynamics = dict(result.get("thermodynamics") or {})
    if not thermodynamics:
        return
    if thermodynamics.get("reaction") != "HER":
        return

    st.markdown("### HER thermodynamic results")
    best = dict(thermodynamics.get("best") or {})
    delta_g = best.get("delta_g_h_eV")
    abs_delta_g = best.get("abs_delta_g_h_eV")
    columns = st.columns(4)
    columns[0].metric(
        "Best ΔG_H",
        "Calculation failed" if delta_g is None else f"{float(delta_g):+.3f} eV",
    )
    columns[1].metric(
        "|ΔG_H|",
        "-" if abs_delta_g is None else f"{float(abs_delta_g):.3f} eV",
        help="Values closer to 0 eV indicate adsorption strengths closer to the HER optimum.",
    )
    columns[2].metric(
        "Best adsorption site",
        str(best.get("site_label") or best.get("site") or "unknown"),
    )
    columns[3].metric(
        "Calculation device",
        str(thermodynamics.get("device") or "unknown"),
        help=str(thermodynamics.get("model") or "SAGE CHE / UMA"),
    )
    st.caption(
        "CHGNet selects promising adsorption sites. The displayed ΔG_H is calculated by SAGE CHE "
        "using UMA energies for the clean slab, H₂, and slab+H. "
        f"Sites evaluated: {thermodynamics.get('valid_result_count', 0)} · "
        f"Correction: {thermodynamics.get('che_correction_eV')} eV."
    )
    rows = _her_summary_rows(result)
    if rows:
        st.markdown("#### ΔG_H by site")
        st.dataframe(rows, use_container_width=True, hide_index=True)
    if best.get("qc_flags"):
        st.warning(f"Best structure QA/QC flags: {best['qc_flags']}")


def _nested_values_for_keys(value: Any, keys: set[str]) -> list[Any]:
    found: list[Any] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in keys:
                found.append(item)
            found.extend(_nested_values_for_keys(item, keys))
    elif isinstance(value, list):
        for item in value:
            found.extend(_nested_values_for_keys(item, keys))
    return found


def _candidate_highlight_elements(payload: dict[str, Any]) -> list[str]:
    values = _nested_values_for_keys(
        payload,
        {"dopant", "dopants", "to_element", "new_element", "replacement_element"},
    )
    elements: list[str] = []
    for value in values:
        candidates = value if isinstance(value, list) else [value]
        for candidate in candidates:
            normalized = str(candidate).strip().capitalize()
            if normalized in ELEMENTS and normalized not in elements:
                elements.append(normalized)
    return elements


def _candidate_highlight_indices(payload: dict[str, Any]) -> list[int]:
    values = _nested_values_for_keys(
        payload,
        {"target_index", "atom_index", "site_index", "substitution_index"},
    )
    indices: list[int] = []
    for value in values:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue
        if index >= 0 and index not in indices:
            indices.append(index)
    return indices


def _render_structure_panel(
    st,
    path: str | Path,
    *,
    title: str,
    key: str,
    highlight_elements: list[str] | None = None,
    highlight_atom_indices: list[int] | None = None,
    preview_paths: Any = None,
    height: int = 500,
) -> None:
    structure_path = Path(path)
    try:
        render_structure_viewer(
            structure_path,
            title=title,
            height=height,
        highlight_elements=highlight_elements or [],
        highlight_atom_indices=highlight_atom_indices or [],
        show_unit_cell=False,
        )
        st.caption(
            "Drag to rotate and scroll to zoom. Click an atom to display its element and ASE/3Dmol index."
        )
    except (OSError, StructureViewerError, ValueError) as exc:
        st.warning(f"Interactive 3D display failed: {exc}")

    controls = st.columns([1, 3])
    with controls[0]:
        try:
            st.download_button(
                "Download structure file",
                data=structure_path.read_bytes(),
                file_name=structure_path.name,
                mime="chemical/x-cif",
                key=f"download-structure-{key}",
            )
        except OSError:
            pass
    with controls[1]:
        st.caption(str(structure_path))

    images = _jpg_paths(preview_paths)
    if images:
        with st.expander("Static view images", expanded=False):
            st.image(images[:3], width=320)


def _default_index(options: list[str], value: str | None, fallback: str) -> int:
    selected = value if value in options else fallback
    return options.index(selected)


def _integration_sidebar(st, settings: Settings) -> dict[str, str]:
    defaults = {
        "sage_ai_mp_api_key": os.getenv("MP_API_KEY", ""),
        "sage_ai_openai_api_key": os.getenv("OPENAI_API_KEY", ""),
        "sage_ai_llm_provider": "Local Ollama",
        "sage_ai_ollama_model": settings.ollama_model,
        "sage_ai_openai_model": "gpt-4o-mini",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    legacy_providers = {"사용 안 함": "Disabled", "로컬 Ollama": "Local Ollama"}
    previous_provider = st.session_state["sage_ai_llm_provider"]
    provider = legacy_providers.get(previous_provider, previous_provider)
    if provider not in LLM_PROVIDERS:
        provider = "Local Ollama"
    if provider != previous_provider:
        st.session_state["sage_ai_llm_provider"] = provider

    with st.sidebar:
        with st.expander("Connections · Credentials & LLM", expanded=False):
            st.text_input(
                "Materials Project API key",
                type="password",
                key="sage_ai_mp_api_key",
            )
            provider = st.selectbox(
                "Language model",
                LLM_PROVIDERS,
                index=LLM_PROVIDERS.index(st.session_state["sage_ai_llm_provider"]),
                key="sage_ai_llm_provider",
            )
            if provider == "Local Ollama":
                st.text_input("Ollama model", key="sage_ai_ollama_model")
                st.caption(f"Endpoint: {settings.ollama_endpoint}")
            elif provider == "OpenAI API":
                st.text_input(
                    "OpenAI API key",
                    type="password",
                    key="sage_ai_openai_api_key",
                )
                st.text_input("OpenAI model", key="sage_ai_openai_model")
            st.caption(
                "As in the main SAGE application, keys are used only in the current Streamlit session state. "
                "They are not stored in the job database, request.json, or result files."
            )
            mp_ready = bool(str(st.session_state["sage_ai_mp_api_key"]).strip())
            st.write(f"Materials Project: {'Available' if mp_ready else 'Personal API key required'}")
            st.write(f"LLM: {provider}")

    return {
        "mp_api_key": str(st.session_state["sage_ai_mp_api_key"]),
        "llm_provider": str(st.session_state["sage_ai_llm_provider"]),
        "ollama_model": str(st.session_state["sage_ai_ollama_model"]),
        "openai_api_key": str(st.session_state["sage_ai_openai_api_key"]),
        "openai_model": str(st.session_state["sage_ai_openai_model"]),
    }


def _search_mp_into_session(st, *, query: str, api_key: str, data_dir: Path) -> int:
    clean_query = normalize_materials_project_query(query)
    with st.spinner(f"Searching Materials Project for {clean_query} candidates..."):
        choices = fetch_materials_project_choices(
            clean_query,
            api_key=api_key,
            data_dir=data_dir,
        )
    st.session_state["sage_ai_mp_choices"] = choices
    st.session_state["sage_ai_mp_choices_query"] = clean_query
    return len(choices)


def _agent_for_integrations(
    integrations: dict[str, str],
    settings: Settings,
) -> BaseAgent:
    if integrations["llm_provider"] == "Local Ollama":
        return OllamaAgent(
            OllamaAgentConfig(
                model=integrations["ollama_model"],
                endpoint=settings.ollama_endpoint,
            )
        )
    if integrations["llm_provider"] == "OpenAI API":
        return OpenAIAgent(
            OpenAIAgentConfig(
                api_key=integrations["openai_api_key"],
                model=integrations["openai_model"],
            )
        )
    return NullAgent()


def _clear_agent_derived_state(session_state, *, clear_query: bool) -> None:
    session_state.pop("parsed_intent", None)
    session_state.pop("sage_ai_structure_profile", None)
    session_state.pop("sage_ai_structure_plan", None)
    session_state.pop("sage_ai_planned_source_path", None)
    session_state.pop("sage_ai_effective_prompt", None)
    session_state.pop("sage_ai_additional_instruction", None)
    if clear_query:
        for key in (
            "sage_ai_mp_query",
            "sage_ai_mp_query_origin",
            "sage_ai_mp_choices",
            "sage_ai_mp_choices_query",
        ):
            session_state.pop(key, None)


def _agent_interpretation_rows(intent) -> list[dict[str, str]]:
    facet = getattr(intent, "facet", None)
    facet_policy = str(getattr(intent, "facet_policy", "sage_recommended"))
    if facet is not None:
        facet_value = f"({facet[0]},{facet[1]},{facet[2]}) · User specified"
    elif facet_policy == "preserve_input_slab":
        facet_value = "Preserve input slab"
    else:
        facet_value = "Automatically generate SAGE recommended facets"

    count = int(getattr(intent, "substitution_count", None) or 1)
    count_policy = str(
        getattr(intent, "substitution_count_policy", "enumerate_single_sites")
    )
    count_value = (
        f"{count} atom(s) · User specified"
        if count_policy == "explicit"
        else "One atom per candidate · Automatically enumerate symmetry-distinct sites"
    )
    source_kind = str(getattr(intent, "source_kind", "") or "Unspecified")
    source_value = str(getattr(intent, "source_value", "") or "Unspecified")
    host = str(getattr(intent, "host", "") or "Unspecified")
    dopants = ", ".join(getattr(intent, "dopants", []) or []) or "Unspecified"
    depth = str(getattr(intent, "depth", "") or "Unspecified")
    reaction = str(getattr(intent, "reaction", "") or "Structure preparation only")
    return [
        {"Item": "Status", "Interpretation": str(getattr(intent, "status", "unknown"))},
        {"Item": "Job", "Interpretation": str(getattr(intent, "intent", "unknown"))},
        {"Item": "Structure source", "Interpretation": f"{source_kind} · {source_value}"},
        {"Item": "Atomic substitution", "Interpretation": f"{host} → {dopants}"},
        {"Item": "Substitution depth", "Interpretation": depth},
        {"Item": "Substitution count", "Interpretation": count_value},
        {"Item": "Facet", "Interpretation": facet_value},
        {"Item": "Calculation", "Interpretation": reaction},
    ]


def _structure_profile_rows(profile: StructureProfile) -> list[dict[str, str]]:
    return [
        {"Item": "Structure ID", "Value": profile.source_id or "Uploaded CIF"},
        {"Item": "Composition", "Value": profile.formula},
        {"Item": "Elements present", "Value": ", ".join(profile.elements)},
        {"Item": "Input atom count", "Value": str(profile.atom_count)},
        {"Item": "Structure type", "Value": str(profile.structure_kind)},
        {
            "Item": "Cell lengths (Å)",
            "Value": ", ".join(f"{value:.3f}" for value in profile.cell_lengths),
        },
        {
            "Item": "Cell angles (°)",
            "Value": ", ".join(f"{value:.2f}" for value in profile.cell_angles),
        },
    ]


def _structure_plan_rows(plan: StructureAwarePlan) -> list[dict[str, str]]:
    return [
        {"Item": "Plan status", "Assessment": plan.status},
        {
            "Item": "Structure compatibility",
            "Assessment": "Passed" if plan.structure_compatible else "Cannot execute",
        },
        {"Item": "Selected structure", "Assessment": plan.source_summary},
        {"Item": "Planned operation", "Assessment": plan.operation_summary},
        {
            "Item": "Host element present",
            "Assessment": "Confirmed" if plan.host_present else "Requires confirmation",
        },
    ]


def _mp_choice_summary(choice: dict[str, Any]) -> dict[str, str]:
    metadata = dict(choice.get("metadata") or {})
    symmetry = metadata.get("symmetry") or {}
    if not isinstance(symmetry, dict):
        symmetry = {}
    hull = metadata.get("energy_above_hull_eV_per_atom")
    try:
        hull_text = f"{float(hull):.4f} eV/atom" if hull is not None else "Not available"
    except (TypeError, ValueError):
        hull_text = str(hull or "Not available")
    symmetry_parts = [
        str(symmetry.get(key))
        for key in ("crystal_system", "symbol", "number")
        if symmetry.get(key) not in (None, "")
    ]
    return {
        "formula": str(metadata.get("formula") or "-"),
        "material_id": str(metadata.get("material_id") or "-"),
        "n_atoms": str(metadata.get("n_atoms") or "-"),
        "energy_above_hull": hull_text,
        "symmetry": " · ".join(symmetry_parts) or "Not available",
    }


def _adsorption_plan_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    plan = dict(payload.get("adsorption_plan") or {})
    rows: list[dict[str, Any]] = []
    for site in plan.get("sites") or []:
        position = list(site.get("position_A") or [])
        rows.append(
            {
                "Initial pose": str(site.get("label") or "site"),
                "Site type": str(site.get("kind") or "unknown"),
                "x (Å)": round(float(position[0]), 3) if len(position) > 0 else None,
                "y (Å)": round(float(position[1]), 3) if len(position) > 1 else None,
                "z (Å)": round(float(position[2]), 3) if len(position) > 2 else None,
            }
        )
    return rows


def _render_adsorption_plan(st, payload: dict[str, Any]) -> None:
    plan = dict(payload.get("adsorption_plan") or {})
    screening = dict(payload.get("screening") or {})
    if not plan and not bool(screening.get("enabled", False)):
        st.caption("This candidate will undergo structure preparation only.")
        return
    reaction = str(plan.get("reaction") or screening.get("reaction") or "-")
    adsorbates = list(plan.get("adsorbates") or screening.get("adsorbates") or [])
    site_rows = _adsorption_plan_rows(payload)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Reaction", reaction)
    metric_columns[1].metric("Adsorbates", ", ".join(str(value) for value in adsorbates) or "-")
    metric_columns[2].metric("Initial site candidates", len(site_rows))
    metric_columns[3].metric(
        "Sites for detailed calculation",
        int(plan.get("top_k") or screening.get("top_k") or 0),
    )
    if site_rows:
        st.dataframe(site_rows, use_container_width=True, hide_index=True)
        st.caption(
            "The H atoms in the full adsorption-site map are markers showing candidate sites in one view. "
            "They are not adsorbed simultaneously; each calculation places one H at one site and relaxes it independently."
        )
    elif plan.get("status") == "preview_unavailable":
        st.warning(f"Could not generate the 3D adsorption-site preview: {plan.get('warning', 'unknown')}")
    elif bool(screening.get("enabled", False)):
        st.caption("Adsorption sites are generated automatically at the start of the calculation using SAGE surface-site rules.")


def _request_page(
    st,
    orchestrator: Orchestrator,
    settings: Settings,
    integrations: dict[str, str],
    worker_controller: EmbeddedWorkerController | None,
) -> None:
    st.subheader("What would you like to build and calculate?")
    prompt = st.text_area(
        "Research request",
        value=st.session_state.get("research_prompt", ""),
        placeholder=(
            "Example: Replace a surface Ni atom on Ni(111) with Fe and "
            "run HER screening with no more than 200 atoms."
        ),
        height=130,
    )
    st.session_state["research_prompt"] = prompt
    previous_prompt = st.session_state.get("sage_ai_interpreted_prompt")
    if previous_prompt is not None and previous_prompt != prompt:
        _clear_agent_derived_state(
            st.session_state,
            clear_query=st.session_state.get("sage_ai_mp_query_origin") == "agent",
        )
        st.session_state.pop("sage_ai_interpreted_prompt", None)

    st.caption(
        "The first agent extracts structure-search criteria. After a structure is retrieved, the second agent and "
        "SAGE build an execution plan based on that structure."
    )

    st.markdown("### 1. Import structure · Automatic analysis and execution plan")
    source_options = ["Upload CIF", "Automatic Materials Project search"]
    legacy_sources = {"CIF 업로드": "Upload CIF",
                      "Materials Project 자동 검색": "Automatic Materials Project search"}
    previous_source = st.session_state.get("sage_ai_source_mode")
    source_mode = legacy_sources.get(previous_source, previous_source)
    if source_mode not in source_options:
        source_mode = "Automatic Materials Project search"
    if source_mode != previous_source:
        st.session_state["sage_ai_source_mode"] = source_mode
    source_mode = st.radio(
        "Structure source",
        source_options,
        horizontal=True,
        key="sage_ai_source_mode",
    )
    uploaded_path: Path | None = None
    selected_mp_choice: dict[str, Any] | None = None
    selected_source_path: Path | None = None
    selected_source_metadata: dict[str, Any] = {}
    selected_source_kind = "cif_upload"
    selected_structure_hint: str | None = None

    if source_mode == "Upload CIF":
        uploaded = st.file_uploader("Bulk or slab CIF", type=["cif"])
        if uploaded is not None:
            uploaded_path = _save_upload(uploaded, settings.data_dir)
            selected_source_path = uploaded_path
            st.success(f"Uploaded: {uploaded.name}")
        if st.button(
            "Extract job conditions from the request",
            disabled=not bool(prompt.strip()) or integrations["llm_provider"] == "Disabled",
        ):
            _clear_agent_derived_state(st.session_state, clear_query=False)
            try:
                interpreted = _agent_for_integrations(integrations, settings).interpret_request(prompt)
                st.session_state["parsed_intent"] = interpreted
                st.session_state["sage_ai_interpreted_prompt"] = prompt
                st.success("Request conditions were extracted before the search. Analyze the selected structure next.")
            except Exception as exc:
                st.error(f"Request interpretation failed: {type(exc).__name__}: {exc}")
    else:
        mp_query = str(st.session_state.get("sage_ai_mp_query", "") or "").strip()

        if st.button(
            "Analyze the request and retrieve a structure",
            type="primary",
            disabled=not bool(prompt.strip()) or integrations["llm_provider"] == "Disabled",
        ):
            _clear_agent_derived_state(st.session_state, clear_query=True)
            interpreted: ParsedIntent | None = None
            try:
                interpreted = _agent_for_integrations(integrations, settings).interpret_request(prompt)
                st.session_state["parsed_intent"] = interpreted
                st.session_state["sage_ai_interpreted_prompt"] = prompt
            except Exception as exc:
                if "Could not connect to Ollama" in str(exc):
                    st.error("Could not connect to the first agent. Check the Ollama server and model.")
                    st.code(
                        f"ollama serve\nollama pull {integrations['ollama_model']}",
                        language="bash",
                    )
                else:
                    st.error(f"First-stage request interpretation failed: {type(exc).__name__}: {exc}")

            if interpreted is not None:
                suggested_query = str(interpreted.source_value or "").strip()
                if str(interpreted.source_kind or "") == "materials_project" and suggested_query:
                    clean_query = normalize_materials_project_query(suggested_query)
                    st.session_state["sage_ai_mp_query"] = clean_query
                    st.session_state["sage_ai_mp_query_origin"] = "agent"
                    mp_query = clean_query
                    if integrations["mp_api_key"].strip():
                        try:
                            found = _search_mp_into_session(
                                st,
                                query=clean_query,
                                api_key=integrations["mp_api_key"],
                                data_dir=settings.data_dir,
                            )
                            st.success(f"Found {found} structure candidates for {clean_query}.")
                        except Exception as exc:
                            st.error(
                                "Materials Project structure search failed: "
                                f"{type(exc).__name__}: {exc}"
                            )
                            if "mp-api client" in str(exc):
                                st.code(
                                    'python -m pip install --force-reinstall '
                                    '"mp-api==0.45.13" "emmet-core==0.85.1"',
                                    language="bash",
                                )
                    else:
                        st.info("Search query identified. A personal Materials Project API key is required to search for structures.")
                else:
                    st.warning("Could not identify a Materials Project structure query in the request.")

        mp_query = str(st.session_state.get("sage_ai_mp_query", mp_query) or "").strip()
        if mp_query:
            st.info(f"Materials Project structure query: `{mp_query}`")
        else:
            st.info("Extract a search query from the request first, or enter one below.")

        with st.expander("Advanced: enter a Materials Project query", expanded=not bool(mp_query)):
            mp_query = st.text_input(
                "Chemical formula, chemical system, or explicit Materials Project ID",
                placeholder="Example: Ni, Ni-O, Fe2O3, or mp-1234",
                key="sage_ai_mp_query",
            ).strip()
            st.caption("Manual entry is needed only when the LLM is disabled or you want to change the search scope.")
            if mp_query:
                try:
                    normalize_materials_project_query(mp_query)
                except InvalidMaterialsProjectQuery as exc:
                    st.error(str(exc))

        st.caption(
            "Your personal key is used only for this search. Selected structures are saved as local CIF files; "
            "the API key is not passed to the worker."
        )
        if not integrations["mp_api_key"].strip():
            st.info("To search for Materials Project candidates, enter your personal API key in the sidebar connection settings.")
        if st.button(
            "Search for structure candidates with this query",
            disabled=not bool(mp_query and integrations["mp_api_key"].strip()),
        ):
            try:
                found = _search_mp_into_session(
                    st,
                    query=mp_query,
                    api_key=integrations["mp_api_key"],
                    data_dir=settings.data_dir,
                )
                st.success(f"Found {found} structure candidates.")
            except Exception as exc:
                st.error(f"Materials Project structure search failed: {type(exc).__name__}: {exc}")
                if "mp-api client" in str(exc):
                    st.code(
                        'python -m pip install --force-reinstall '
                        '"mp-api==0.45.13" "emmet-core==0.85.1"',
                        language="bash",
                    )

        stored_query = st.session_state.get("sage_ai_mp_choices_query")
        choices = (
            list(st.session_state.get("sage_ai_mp_choices") or [])
            if stored_query == mp_query
            else []
        )
        if choices:
            # MP candidates are already ordered by energy above hull and then
            # material ID. The guided flow therefore reports the deterministic
            # first choice instead of asking a non-expert to choose a database ID.
            selected_mp_choice = choices[0]
            selected_source_path = Path(selected_mp_choice["structure_path"])
            selected_source_metadata = dict(selected_mp_choice.get("metadata", {}))
            selected_source_kind = "materials_project"
            selected_structure_hint = "bulk"
            auto_summary = _mp_choice_summary(selected_mp_choice)
            explicit_mp_id = mp_query.lower().startswith(("mp-", "mvc-"))
            chosen_text = auto_summary["formula"]
            if explicit_mp_id:
                chosen_text = f"{chosen_text} ({auto_summary['material_id']})"
            st.success(
                f"Using the {chosen_text} structure. "
                "The most stable candidate among the retrieved structures is selected automatically."
            )

    if selected_source_path is not None:
        with st.container(border=True):
            if selected_mp_choice is not None:
                st.markdown("#### Automatically retrieved source structure")
                summary = _mp_choice_summary(selected_mp_choice)
                columns = st.columns(3)
                columns[0].metric("Composition", summary["formula"])
                columns[1].metric("Primitive cell atom count", summary["n_atoms"])
                columns[2].metric("Energy above hull", summary["energy_above_hull"])
                st.caption(
                    f"Symmetry: {summary['symmetry']} · This bulk structure is used only as the source for surface generation. "
                    "The calculation candidates are shown in 3D after slab generation and substitution."
                )
                with st.expander("Source data provenance", expanded=False):
                    st.write(f"Materials Project ID: {summary['material_id']}")
                    st.caption(
                        "IDs are saved for reproducibility and provenance; they are available in these details."
                    )
            else:
                st.markdown("#### Uploaded structure selection")
                st.write(selected_source_path.name)
                st.caption("The uploaded CIF is used as the source for SAGE surface preparation and substitution.")
                with st.expander("View uploaded source structure in 3D", expanded=False):
                    _render_structure_panel(
                        st,
                        selected_source_path,
                        title=selected_source_path.name,
                        key=f"source-{sha256(str(selected_source_path).encode()).hexdigest()[:12]}",
                        height=420,
                    )

    intent = st.session_state.get("parsed_intent")
    if intent is not None:
        with st.expander("First-stage interpretation · Structure-search criteria", expanded=False):
            st.dataframe(
                _agent_interpretation_rows(intent),
                use_container_width=True,
                hide_index=True,
            )
            if intent.decisions:
                st.dataframe(
                    [decision.model_dump(mode="json") for decision in intent.decisions],
                    use_container_width=True,
                    hide_index=True,
                )

    st.markdown("#### Automatic analysis of the selected source")
    if selected_source_path is None:
        st.info("Upload a CIF or select a Materials Project structure candidate first.")
        return

    current_source_path = str(selected_source_path.resolve())
    planned_source_path = st.session_state.get("sage_ai_planned_source_path")
    if planned_source_path is not None and planned_source_path != current_source_path:
        for key in (
            "sage_ai_structure_profile",
            "sage_ai_structure_plan",
            "sage_ai_planned_source_path",
        ):
            st.session_state.pop(key, None)

    needs_automatic_plan = (
        st.session_state.get("sage_ai_planned_source_path") != current_source_path
        or st.session_state.get("sage_ai_structure_profile") is None
        or st.session_state.get("sage_ai_structure_plan") is None
    )
    if needs_automatic_plan:
        if not prompt.strip():
            st.error("Enter a research request first.")
            return
        profile: StructureProfile | None = None
        with st.spinner("Analyzing the imported structure and building an execution plan..."):
            try:
                profile = build_structure_profile(
                    selected_source_path,
                    source_kind=selected_source_kind,
                    metadata=selected_source_metadata,
                    structure_kind_hint=selected_structure_hint,
                )
                st.session_state["sage_ai_structure_profile"] = profile
                st.session_state["sage_ai_planned_source_path"] = current_source_path
            except Exception as exc:
                st.error(f"Selected structure analysis failed: {type(exc).__name__}: {exc}")

            if profile is not None:
                current_intent = st.session_state.get("parsed_intent")
                if current_intent is None and integrations["llm_provider"] != "Disabled":
                    try:
                        current_intent = _agent_for_integrations(
                            integrations, settings
                        ).interpret_request(prompt)
                        st.session_state["parsed_intent"] = current_intent
                        st.session_state["sage_ai_interpreted_prompt"] = prompt
                    except Exception as exc:
                        st.error(f"First-stage request interpretation failed: {type(exc).__name__}: {exc}")

                if current_intent is None:
                    current_intent = ParsedIntent(
                        status="waiting_for_user",
                        intent="substitution_screening",
                        source_kind=(
                            "cif_path"
                            if selected_source_kind == "cif_upload"
                            else "sage_artifact"
                        ),
                        source_value=current_source_path,
                        structure_kind=profile.structure_kind,
                        missing_fields=["host", "dopants", "depth"],
                        questions=["Describe the substitution conditions in the additional instructions."],
                    )
                    st.session_state["parsed_intent"] = current_intent

                try:
                    if integrations["llm_provider"] == "Disabled":
                        structure_plan = reconcile_structure_plan(current_intent, profile)
                    else:
                        structure_plan = _agent_for_integrations(
                            integrations, settings
                        ).plan_from_structure(current_intent, profile)
                    st.session_state["sage_ai_structure_plan"] = structure_plan
                    st.success("An execution plan was generated automatically from the imported structure.")
                except Exception as exc:
                    fallback_plan = reconcile_structure_plan(current_intent, profile)
                    st.session_state["sage_ai_structure_plan"] = fallback_plan
                    st.warning(
                        "The second agent could not generate a plan. Showing a conservative plan based on the actual structure "
                        f"and SAGE rules. ({type(exc).__name__}: {exc})"
                    )

    profile = st.session_state.get("sage_ai_structure_profile")
    structure_plan = st.session_state.get("sage_ai_structure_plan")
    if profile is None or st.session_state.get("sage_ai_planned_source_path") != current_source_path:
        st.info("Analyzing the imported structure.")
        return

    with st.container(border=True):
        st.markdown("#### Source structure inspection")
        columns = st.columns(4)
        columns[0].metric("Composition", profile.formula)
        columns[1].metric("Atom count", profile.atom_count)
        columns[2].metric("Input type", str(profile.structure_kind))
        columns[3].metric("Elements available for substitution", ", ".join(profile.elements))
        st.caption(
            "This structure is shown for input validation. Once the conditions below are confirmed, SAGE generates the surface, "
            "adjusts the XY dimensions, thickness, and vacuum, and displays the substituted structure separately."
        )
        with st.expander("Source structure numerical details", expanded=False):
            st.dataframe(
                _structure_profile_rows(profile),
                use_container_width=True,
                hide_index=True,
            )

    if structure_plan is None:
        st.info("No structure-based execution plan is available yet.")
        return

    intent = st.session_state.get("parsed_intent")

    st.markdown("#### Revise the plan")
    if "sage_ai_additional_instruction" not in st.session_state:
        st.session_state["sage_ai_additional_instruction"] = ""
    additional_instruction = st.text_area(
        "Additional instructions",
        placeholder=(
            "Example: Change the facet to (100), replace a surface Ni atom with Fe, and calculate HER only."
        ),
        key="sage_ai_additional_instruction",
        height=90,
    )
    st.caption(
        "Leave this empty if no changes are needed. To change the source material, edit the research request at the top "
        "and repeat the structure search."
    )
    if st.button(
        "Rebuild the plan with additional instructions",
        disabled=(
            not bool(additional_instruction.strip())
            or integrations["llm_provider"] == "Disabled"
        ),
    ):
        effective_prompt = (
            f"{prompt.strip()}\n\nAdditional user instructions:\n{additional_instruction.strip()}"
        )
        try:
            revised_intent = _agent_for_integrations(
                integrations, settings
            ).interpret_request(effective_prompt)
            revised_plan = _agent_for_integrations(
                integrations, settings
            ).plan_from_structure(revised_intent, profile)
            st.session_state["parsed_intent"] = revised_intent
            st.session_state["sage_ai_structure_plan"] = revised_plan
            st.session_state["sage_ai_effective_prompt"] = effective_prompt
            st.session_state["sage_ai_interpreted_prompt"] = prompt
            st.success("The additional instructions were incorporated into the execution plan.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not apply the additional instructions: {type(exc).__name__}: {exc}")

    with st.container(border=True):
        st.markdown("#### AI/SAGE preparation plan")
        st.write(structure_plan.operation_summary)
        st.caption(
            "Retrieve source → generate slab/facet → adjust XY dimensions and vacuum → substitute surface atoms → "
            "generate adsorption sites → screen candidates"
        )
        with st.expander("Plan rationale and detailed steps", expanded=False):
            st.dataframe(
                _structure_plan_rows(structure_plan),
                use_container_width=True,
                hide_index=True,
            )
            for index, step in enumerate(structure_plan.plan_steps, start=1):
                st.write(f"{index}. {step}")
        for warning in structure_plan.warnings:
            st.warning(warning)
        for question in structure_plan.questions:
            st.info(question)

    st.markdown("### 2. Automatic execution settings")
    intent_host = getattr(intent, "host", None)
    host = structure_plan.requested_host or intent_host
    dopants = list(structure_plan.dopants or getattr(intent, "dopants", []) or [])
    depth = str(getattr(intent, "depth", "surface") or "surface")
    substitution_count = int(getattr(intent, "substitution_count", None) or 1)
    facet_value = structure_plan.facet or getattr(intent, "facet", None)
    calculation_mode = str(
        structure_plan.reaction or getattr(intent, "reaction", "") or "Structure preparation only"
    )
    screening_enabled = calculation_mode != "Structure preparation only"
    adsorbates = list(structure_plan.adsorbates or getattr(intent, "adsorbates", []) or [])
    if screening_enabled and not adsorbates:
        adsorbates = list(ADSORBATE_REGISTRY.get(calculation_mode, []))
    if facet_value is not None:
        facet_report = str(tuple(int(value) for value in facet_value))
        facet_policy = "explicit"
    elif profile.structure_kind == "slab":
        facet_report = "Preserve input slab"
        facet_policy = "preserve_input_slab"
    else:
        facet_report = "Automatically generate SAGE recommended facets"
        facet_policy = "sage_recommended"

    condition_rows = [
        {"Item": "Input structure", "Automatically applied setting": profile.formula},
        {
            "Item": "Substitution",
            "Automatically applied setting": f"{host or 'Unspecified'} → {', '.join(dopants) or 'Unspecified'}",
        },
        {"Item": "Substitution depth", "Automatically applied setting": depth},
        {
            "Item": "Substitution candidates",
            "Automatically applied setting": (
                f"{substitution_count} atom(s) per candidate · Automatically enumerate symmetry-distinct sites"
            ),
        },
        {"Item": "Facet", "Automatically applied setting": facet_report},
        {
            "Item": "Surface preparation",
            "Automatically applied setting": "Automatically select XY repeats, slab thickness, vacuum, and terminations using SAGE rules",
        },
        {"Item": "Maximum atom count", "Automatically applied setting": "200 atoms"},
        {"Item": "Calculation", "Automatically applied setting": calculation_mode},
        {
            "Item": "Adsorbates",
            "Automatically applied setting": ", ".join(str(value) for value in adsorbates) or "None",
        },
        {
            "Item": "Queue",
            "Automatically applied setting": "Queue all generated calculation candidates and run them sequentially",
        },
    ]
    st.dataframe(condition_rows, use_container_width=True, hide_index=True)
    st.caption(
        "This table shows the settings that will be applied. To change them, describe the changes under "
        "Additional instructions above and rebuild the plan."
    )
    if calculation_mode == "HER":
        st.info(
            "For HER, CHGNet screens sites, then SAGE CHE/UMA calculates the clean slab, H₂, "
            "and slab+H to determine ΔG_H."
        )

    execution_issues: list[str] = []
    if structure_plan.status != "ready":
        execution_issues.append(f"The plan status is {structure_plan.status}.")
    if not host or host not in profile.elements:
        execution_issues.append("The host element to replace in the selected structure has not been confirmed.")
    if not dopants:
        execution_issues.append("The dopant has not been confirmed.")
    if substitution_count != 1:
        execution_issues.append("Prototype v1 supports one atomic substitution per candidate.")
    if screening_enabled and calculation_mode not in ADSORBATE_REGISTRY:
        execution_issues.append(f"Unsupported calculation mode: {calculation_mode}")
    for issue in execution_issues:
        st.warning(issue)

    if st.button(
        "Start automatic calculations with this plan",
        type="primary",
        disabled=bool(execution_issues),
    ):
        try:
            effective_prompt = str(
                st.session_state.get("sage_ai_effective_prompt") or prompt
            ).strip()
            if not effective_prompt:
                raise ValueError("The research request is empty.")
            if not dopants:
                raise ValueError("The dopant has not been confirmed.")
            if host not in profile.elements:
                raise ValueError(
                    f"The automatically selected structure does not contain the host element {host}: {profile.elements}"
                )
            if structure_plan.status != "ready":
                raise ValueError(
                    "The structure and request are not ready for execution. Update the additional instructions."
                )
            if selected_source_kind == "cif_upload":
                source = {
                    "kind": "cif_path",
                    "value": current_source_path,
                    "structure_kind": profile.structure_kind,
                }
            else:
                source = {
                    "kind": "sage_artifact",
                    "value": current_source_path,
                    "structure_kind": profile.structure_kind,
                }

            facet = (
                {"miller": [int(value) for value in facet_value]}
                if facet_value is not None
                else None
            )
            request = BatchRequest.model_validate(
                {
                    "name": effective_prompt[:120],
                    "source": source,
                    "substitutions": [
                        {
                            "host": host,
                            "dopants": dopants,
                            "depth": depth,
                            "target_count": substitution_count,
                            "max_candidates_per_dopant": 20,
                        }
                    ],
                    "facet": facet,
                    "screening": {
                        "enabled": screening_enabled,
                        "reaction": calculation_mode if screening_enabled else "HER",
                        "adsorbates": adsorbates if screening_enabled else ["H*"],
                    },
                    "limits": {"atom_limit": 200, "max_jobs": 100},
                    "metadata": {
                        "natural_language_request": effective_prompt,
                        "additional_instruction": additional_instruction.strip(),
                        "ui": "guided_v2_auto",
                        "auto_approve_candidates": True,
                        "agent_contract_version": AGENT_CONTRACT_VERSION,
                        "facet_policy": facet_policy,
                        "substitution_count_policy": str(
                            getattr(intent, "substitution_count_policy", "")
                        ),
                        "agent_interpretation": (
                            intent.model_dump(mode="json") if intent is not None else None
                        ),
                        "structure_profile": profile.model_dump(mode="json"),
                        "structure_aware_plan": structure_plan.model_dump(mode="json"),
                        "source_metadata": selected_source_metadata,
                    },
                }
            )
            batch = orchestrator.submit_request(request)
            st.session_state["sage_ai_active_preparation_batch_id"] = batch.id
            if worker_controller is not None:
                worker_controller.wake()
            st.success(f"Automatic calculation batch queued: {batch.id}")
            st.info(
                "The embedded worker generates slabs, adjusts XY dimensions, substitutes atoms, and generates adsorption sites, "
                "then calculates the generated candidates one at a time without a separate slab selection."
            )
        except RequestRejected as exc:
            st.warning("\n".join(issue.message for issue in exc.report.issues) or str(exc))
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")

    active_preparation_batch_id = st.session_state.get(
        "sage_ai_active_preparation_batch_id"
    )
    if active_preparation_batch_id:
        _render_ai_preparation_status(
            st,
            orchestrator,
            str(active_preparation_batch_id),
            worker_controller,
        )


def _job_structure_entries(job) -> list[tuple[str, str]]:
    payload = dict(job.payload or {})
    entries: list[tuple[str, str]] = []
    adsorption_plan = dict(payload.get("adsorption_plan") or {})
    site_map_path = adsorption_plan.get("site_map_path")
    if site_map_path and Path(str(site_map_path)).is_file():
        entries.append(
            (
                "Final substituted slab + full adsorption-site map",
                str(Path(str(site_map_path)).resolve()),
            )
        )
    preferred = (
        ("After substitution · Calculation candidate", payload.get("candidate_path")),
    )
    for label, value in preferred:
        if value and Path(str(value)).is_file():
            entries.append((label, str(Path(str(value)).resolve())))
    for site in adsorption_plan.get("sites") or []:
        value = site.get("structure_path")
        if value and Path(str(value)).is_file():
            entries.append(
                (
                    f"Adsorption pose preview · {site.get('label', site.get('kind', 'site'))}",
                    str(Path(str(value)).resolve()),
                )
            )
    prepared_path = payload.get("prepared_slab_path")
    if prepared_path and Path(str(prepared_path)).is_file():
        entries.append(("Before substitution · Prepared slab", str(Path(str(prepared_path)).resolve())))
    entries.extend(_structure_paths(job.result or {}, prefix="Adsorption and relaxation results"))

    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, path in entries:
        if path not in seen:
            seen.add(path)
            unique.append((label, path))
    return unique


STRUCTURE_STAGE_NAMES = (
    "Calculation slab",
    "slab before relaxation",
    "slab after relaxation",
)


def _existing_structure(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text).expanduser()
    return str(path.resolve()) if path.is_file() else None


def _site_structure_label(item: dict[str, Any]) -> str:
    site = str(item.get("site_label") or item.get("site") or "Adsorption site")
    delta_g = item.get("delta_g_h_eV")
    try:
        return f"{site} · ΔG_H {float(delta_g):+.3f} eV"
    except (TypeError, ValueError):
        return site


def _inferred_initial_structure(value: Any) -> str | None:
    relaxed = _existing_structure(value)
    if not relaxed:
        return None
    path = Path(relaxed)
    initial = path.with_name(f"{path.stem}_initial{path.suffix}")
    return str(initial.resolve()) if initial.is_file() else None


def _job_structure_stage_groups(job) -> dict[str, list[tuple[str, str]]]:
    """Return only the three scientific structure stages shown to users."""
    payload = dict(job.payload or {})
    result = dict(job.result or {})
    thermodynamics = dict(result.get("thermodynamics") or {})
    groups: dict[str, list[tuple[str, str]]] = {
        name: [] for name in STRUCTURE_STAGE_NAMES
    }

    def add(stage: str, label: str, *values: Any) -> None:
        for value in values:
            path = _existing_structure(value)
            if path:
                groups[stage].append((label, path))
                return

    add(
        "Calculation slab",
        "Clean slab · Calculation reference structure",
        thermodynamics.get("relaxed_clean_slab_cif"),
        thermodynamics.get("input_slab_cif"),
        payload.get("candidate_path"),
    )

    for item_value in thermodynamics.get("results") or []:
        item = dict(item_value or {})
        raw = dict(item.get("raw") or {})
        label = _site_structure_label(item)
        add(
            "slab before relaxation",
            label,
            item.get("initial_structure_cif"),
            raw.get("initial_structure_cif"),
            raw.get("raw_structure_cif"),
            _inferred_initial_structure(
                item.get("relaxed_structure_cif")
                or item.get("structure_cif")
                or raw.get("structure_cif")
            ),
        )
        add(
            "slab after relaxation",
            label,
            item.get("relaxed_structure_cif"),
            item.get("structure_cif"),
            raw.get("relaxed_structure_cif"),
            raw.get("structure_cif"),
        )

    # Older SAGE_AI results did not persist explicit scientific stage names.
    # Keep them readable without bringing back the raw nested-key UI.
    if not groups["slab before relaxation"]:
        for site in dict(payload.get("adsorption_plan") or {}).get("sites") or []:
            add(
                "slab before relaxation",
                str(site.get("label") or site.get("kind") or "Adsorption site"),
                site.get("structure_path"),
            )
    if not groups["slab after relaxation"]:
        for adsorbate, items in dict(result.get("top_results") or {}).items():
            for item_value in items or []:
                item = dict(item_value or {})
                add(
                    "slab after relaxation",
                    f"{item.get('label') or item.get('kind') or 'Adsorption site'} · {adsorbate}",
                    item.get("relaxed_cif"),
                )

    for stage, entries in groups.items():
        unique: list[tuple[str, str]] = []
        seen: set[str] = set()
        for label, path in entries:
            if path not in seen:
                seen.add(path)
                unique.append((label, path))
        groups[stage] = unique
    return groups


def _planned_adsorbate_indices(payload: dict[str, Any], structure_path: str) -> list[int]:
    target = str(Path(structure_path).resolve())
    plan = dict(payload.get("adsorption_plan") or {})
    site_map_path = plan.get("site_map_path")
    if site_map_path and str(Path(str(site_map_path)).resolve()) == target:
        return [int(value) for value in plan.get("site_map_atom_indices") or []]
    for site in plan.get("sites") or []:
        value = site.get("structure_path")
        if value and str(Path(str(value)).resolve()) == target:
            index = site.get("adsorbate_atom_index")
            return [int(index)] if index is not None else []
    return []


def _selection_cards(
    st,
    orchestrator: Orchestrator,
    batch,
    jobs,
    worker_controller: EmbeddedWorkerController | None,
    *,
    key_prefix: str = "queue",
) -> None:
    groups: dict[str, list] = {}
    for job in jobs:
        if job.status != JobStatus.AWAITING_SELECTION:
            continue
        group = str(job.payload.get("selection_group", "candidate"))
        groups.setdefault(group, []).append(job)

    for group, choices in groups.items():
        title = (
            "Select Materials Project structure"
            if group == "source"
            else (
                "Select final calculation structures"
                if key_prefix == "ai"
                else "Select calculation candidates"
            )
        )
        st.markdown(f"#### {title}")
        labels = {
            f"{job.label} · {job.candidate_id[-8:]}": job
            for job in choices
        }
        label_options = list(labels)
        preview_label = st.selectbox(
            "Structure to view in 3D",
            label_options,
            key=f"{key_prefix}-preview-{batch.id}-{group}",
        )
        preview_job = labels[preview_label]

        if group == "source":
            selected = [preview_job.candidate_id]
            st.caption("The structure currently displayed in 3D will be used as the source for the next stage.")
        else:
            selected_labels = st.multiselect(
                (
                    "Substituted slabs for the final calculation"
                    if key_prefix == "ai"
                    else "Candidates to queue"
                ),
                label_options,
                key=f"{key_prefix}-selected-{batch.id}-{group}",
                help="If multiple candidates are selected, the embedded worker calculates them sequentially.",
            )
            selected = [labels[label].candidate_id for label in selected_labels]

        metadata = (
            preview_job.payload.get("source_metadata", {})
            if group == "source"
            else preview_job.payload.get("summary", {})
        )
        entries = _job_structure_entries(preview_job)
        with st.container(border=True):
            st.markdown(f"**{preview_job.label}**")
            if entries:
                entry_labels = [label for label, _ in entries]
                selected_stage = st.radio(
                    "Structure stage",
                    entry_labels,
                    horizontal=True,
                    key=f"{key_prefix}-stage-{batch.id}-{preview_job.id}",
                )
                selected_path = dict(entries)[selected_stage]
                is_modified = (
                    selected_stage != "Imported source structure"
                    and not selected_stage.startswith("Before substitution")
                )
                adsorption_indices = _planned_adsorbate_indices(
                    dict(preview_job.payload or {}), selected_path
                )
                _render_structure_panel(
                    st,
                    selected_path,
                    title=f"{preview_job.label} · {selected_stage}",
                    key=f"{key_prefix}-{batch.id}-{preview_job.id}-{sha256(selected_path.encode()).hexdigest()[:8]}",
                    highlight_elements=(
                        _candidate_highlight_elements(preview_job.payload)
                        + (["H"] if adsorption_indices else [])
                        if is_modified
                        else []
                    ),
                    highlight_atom_indices=(
                        _candidate_highlight_indices(preview_job.payload) + adsorption_indices
                        if is_modified
                        else []
                    ),
                    preview_paths=preview_job.payload.get("preview_paths", {}),
                    height=520,
                )
            else:
                st.info("No structure files are available for this job yet.")
            if group == "candidate":
                st.markdown("##### Adsorption calculation plan for this structure")
                _render_adsorption_plan(st, dict(preview_job.payload or {}))
            if metadata:
                with st.expander("Advanced structure and candidate source data", expanded=False):
                    st.json(metadata, expanded=True)

        if st.button(
            (
                "Continue with the selected structure"
                if group == "source"
                else (
                    "Start calculations with the reviewed structures"
                    if key_prefix == "ai"
                    else "Add selected candidates to the calculation queue"
                )
            ),
            key=f"{key_prefix}-approve-{batch.id}-{group}",
            type="primary",
        ):
            if group == "source" and len(selected) != 1:
                st.warning("Select only one Materials Project structure.")
            elif not selected:
                st.warning("Select at least one item.")
            else:
                orchestrator.approve_selection(
                    batch.id,
                    selection_group=group,
                    selected_candidate_ids=selected,
                )
                if worker_controller is not None:
                    worker_controller.wake()
                st.rerun()


def _render_ai_preparation_status(
    st,
    orchestrator: Orchestrator,
    batch_id: str,
    worker_controller: EmbeddedWorkerController | None,
) -> None:
    try:
        batch = orchestrator.store.get_batch(batch_id)
    except KeyError:
        st.session_state.pop("sage_ai_active_preparation_batch_id", None)
        return
    jobs = orchestrator.store.list_jobs(batch.id)
    st.markdown("### 3. Automatic calculation progress")
    if batch.status == BatchStatus.AWAITING_SELECTION:
        candidate_ids = [
            job.candidate_id
            for job in jobs
            if job.status == JobStatus.AWAITING_SELECTION
            and str(job.payload.get("selection_group", "")) == "candidate"
        ]
        if candidate_ids:
            orchestrator.approve_selection(
                batch.id,
                selection_group="candidate",
                selected_candidate_ids=candidate_ids,
            )
            if worker_controller is not None:
                worker_controller.wake()
            st.success(
                f"Automatically queued {len(candidate_ids)} generated calculation candidates for sequential execution."
            )
            st.rerun()
        else:
            st.info("Organizing automatic calculation candidates.")
    elif batch.status in {
        BatchStatus.QUEUED,
        BatchStatus.RUNNING,
        BatchStatus.CANCELLATION_REQUESTED,
    }:
        st.info(
            "SAGE is performing structure preparation and calculations sequentially. "
            "No separate final slab selection is required."
        )
        if st.button("Refresh calculation status", key=f"ai-refresh-{batch.id}"):
            st.rerun()
    elif batch.status in TERMINAL_BATCH_STATUSES:
        st.info(
            "This job has finished. View its calculations in the Results tab "
            "or submit a new request above."
        )


def _worker_status(st, worker_controller: EmbeddedWorkerController | None) -> None:
    if worker_controller is None:
        st.warning("The embedded worker is disabled. Start a separate worker to process jobs.")
        with st.expander("How to run a separate worker"):
            st.code("sage-ai work --watch", language="bash")
        return
    snapshot = worker_controller.snapshot()
    if snapshot.state == "error":
        st.error(f"Embedded worker error: {snapshot.last_error or 'Unknown error'}")
    elif snapshot.state == "external_worker":
        st.info("A separate worker is running. File locking ensures that one job is processed at a time.")
    elif snapshot.state == "working":
        st.success("The embedded worker is processing the current job.")
    elif snapshot.state in {"starting", "idle"}:
        st.success("The embedded worker is running and waiting for new jobs.")
    else:
        st.warning(f"Embedded worker status: {snapshot.state}")
    st.caption(
        f"Jobs processed on this server: {snapshot.processed_jobs}"
        + (
            f" · Interrupted jobs recovered: {snapshot.recovered_jobs}"
            if snapshot.recovered_jobs
            else ""
        )
    )


def _queue_cleanup_controls(st, orchestrator: Orchestrator, batches: list[Any]) -> None:
    terminal_batches = [
        batch for batch in batches if batch.status in TERMINAL_BATCH_STATUSES
    ]
    cancelled_statuses = {BatchStatus.CANCELLED, BatchStatus.CANCELLED_WITH_RESULTS}
    cancelled_batches = [
        batch for batch in terminal_batches if batch.status in cancelled_statuses
    ]
    with st.expander(
        f"Remove history · Cancelled batches: {len(cancelled_batches)}",
        expanded=bool(cancelled_batches),
    ):
        st.caption(
            "Select completed, failed, or cancelled records to remove them from the queue and results views. "
            "A running calculation with a cancellation request can be removed after it reaches the cancelled state."
        )
        if not terminal_batches:
            st.info("No terminal records are currently available for removal.")
            return
        scope_options = ["Cancelled records", "Completed/failed records", "All terminal records"]
        default_scope = 0 if cancelled_batches else 1
        scope = st.radio(
            "Records to display",
            scope_options,
            index=default_scope,
            horizontal=True,
            key="queue-cleanup-scope",
        )
        if scope == "Cancelled records":
            visible_batches = cancelled_batches
        elif scope == "Completed/failed records":
            visible_batches = [
                batch for batch in terminal_batches if batch.status not in cancelled_statuses
            ]
        else:
            visible_batches = terminal_batches
        if not visible_batches:
            st.info("No records in this scope are available for removal.")
            return
        status_labels = {
            BatchStatus.COMPLETED: "Completed",
            BatchStatus.COMPLETED_WITH_FAILURES: "Completed with some failures",
            BatchStatus.CANCELLED: "Cancelled",
            BatchStatus.CANCELLED_WITH_RESULTS: "Cancelled with intermediate results preserved",
            BatchStatus.FAILED_WITH_NO_RESULTS: "Failed without results",
        }
        labels = {
            (
                f"{batch.name} · {status_labels.get(batch.status, batch.status.value)} "
                f"· {batch.id[:8]}"
            ): batch
            for batch in visible_batches
        }
        scope_key = {
            "Cancelled records": "cancelled",
            "Completed/failed records": "finished",
            "All terminal records": "all",
        }[scope]
        selected_labels = st.multiselect(
            "Select records to remove",
            list(labels),
            key=f"queue-cleanup-selected-batches-{scope_key}",
        )
        confirmed = st.checkbox(
            "Remove the selected records from the queue and results views.",
            key=f"queue-cleanup-confirmed-{scope_key}",
        )
        if st.button(
            f"Remove {len(selected_labels)} selected records",
            disabled=not selected_labels or not confirmed,
            key=f"queue-cleanup-delete-{scope_key}",
        ):
            selected_ids = [labels[label].id for label in selected_labels]
            try:
                archived = orchestrator.archive_terminal_batches(selected_ids)
            except Exception as exc:
                st.error(f"Could not remove the records: {type(exc).__name__}: {exc}")
            else:
                moved_count = sum(path is not None for path in archived.values())
                st.success(
                    f"Removed {len(archived)} records. "
                    f"Moved {moved_count} result folders to "
                    f"{(orchestrator.data_dir / 'trash').resolve()} for recovery if needed."
                )
                st.rerun()


def _render_queue_batches(
    st,
    orchestrator: Orchestrator,
    worker_controller: EmbeddedWorkerController | None,
) -> None:
    _worker_status(st, worker_controller)
    all_batches = orchestrator.store.list_batches(limit=1000)
    batches = all_batches[:100]
    latest = all_batches[0].status if all_batches else None
    pet = pet_for_batch_status(latest)
    st.markdown(f"### {pet.icon} {pet.message}")
    if not all_batches:
        st.info("No jobs have been submitted.")
        return

    _queue_cleanup_controls(st, orchestrator, all_batches)
    if len(all_batches) > len(batches):
        st.caption(
            f"Only the latest {len(batches)} batches are displayed. "
            f"All {len(all_batches)} batches are available when removing terminal records."
        )

    for batch in batches:
        jobs = orchestrator.store.list_jobs(batch.id)
        counts = orchestrator.store.counts(batch.id)
        done = sum(
            counts.get(name, 0)
            for name in ("succeeded", "failed", "cancelled", "skipped")
        )
        total = max(counts["total"], 1)
        with st.expander(
            f"{batch.name} · {batch.status.value} · {done}/{counts['total']}",
            expanded=batch.status == BatchStatus.AWAITING_SELECTION,
        ):
            st.progress(done / total)
            st.caption(f"Results folder: {batch.artifact_dir}")
            _selection_cards(st, orchestrator, batch, jobs, worker_controller)
            st.dataframe(
                [
                    {
                        "Order": job.ordinal,
                        "Stage": job.payload.get("job_type", ""),
                        "Job": job.label,
                        "Status": job.status.value,
                        "Progress": job.progress_message,
                        "Error": job.error or "",
                    }
                    for job in jobs
                ],
                use_container_width=True,
                hide_index=True,
            )
            if batch.status.value in {
                "queued",
                "running",
                "awaiting_selection",
                "cancellation_requested",
            }:
                if st.button("Cancel remaining jobs after the current job", key=f"cancel-{batch.id}"):
                    orchestrator.cancel(batch.id)
                    st.rerun()


def _queue_page(
    st,
    orchestrator: Orchestrator,
    worker_controller: EmbeddedWorkerController | None,
) -> None:
    st.subheader("Selection and job queue")
    st.caption("The queue refreshes automatically every 2 seconds. Calculations always run one job at a time.")
    fragment = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
    if fragment is not None:
        @fragment(run_every=2.0)
        def live_queue() -> None:
            _render_queue_batches(st, orchestrator, worker_controller)

        live_queue()
    else:
        if st.button("Refresh status"):
            st.rerun()
        st.caption("This Streamlit version does not support automatic refresh. Use the button to refresh.")
        _render_queue_batches(st, orchestrator, worker_controller)


def _results_page(st, orchestrator: Orchestrator) -> None:
    st.subheader("Results")
    terminal = {
        "completed",
        "completed_with_failures",
        "cancelled",
        "cancelled_with_results",
        "failed_with_no_results",
    }
    batches = [
        batch
        for batch in orchestrator.store.list_batches(limit=1000)
        if batch.status.value in terminal
    ]
    if not batches:
        st.info("No completed results are available.")
        return
    labels = {f"{batch.name} · {batch.id[:8]}": batch for batch in batches}
    selected_label = st.selectbox("Completed batch", list(labels))
    batch = labels[selected_label]
    completed_jobs = [
        job
        for job in orchestrator.store.list_jobs(batch.id)
        if job.status == JobStatus.SUCCEEDED
        and job.result
        and job.payload.get("job_type") == "calculate_candidate"
    ]
    if not completed_jobs:
        st.info("No completed calculation candidate structures are available.")
        return

    ranked_rows = _batch_her_rows(completed_jobs)
    if ranked_rows:
        st.markdown("### Thermodynamic ranking across all candidates and sites")
        st.caption("Sorted by proximity of |ΔG_H| to 0 eV.")
        st.dataframe(ranked_rows, use_container_width=True, hide_index=True)

    job_labels = {
        f"Candidate {job_index}": job
        for job_index, job in enumerate(completed_jobs, start=1)
    }
    selected_job_label = st.selectbox("Calculation candidate to inspect", list(job_labels))
    job = job_labels[selected_job_label]
    result = dict(job.result or {})
    _render_her_result(st, result)

    organized_rows = _organized_result_rows(dict(job.payload or {}), result)
    with st.expander("All organized results", expanded=True):
        if organized_rows:
            st.dataframe(organized_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No numerical results are available to organize.")

    st.markdown("### 3D structure evolution")
    st.caption(
        "Structures are grouped into three scientific stages. "
        "Select a stage, then switch between candidates or adsorption sites within it."
    )
    batch_stage_entries: dict[str, list[tuple[str, str, Any]]] = {
        name: [] for name in STRUCTURE_STAGE_NAMES
    }
    for job_index, completed_job in enumerate(completed_jobs, start=1):
        for stage, entries in _job_structure_stage_groups(completed_job).items():
            for entry_label, entry_path in entries:
                batch_stage_entries[stage].append(
                    (f"Candidate {job_index} · {entry_label}", entry_path, completed_job)
                )

    available_stages = [
        stage for stage in STRUCTURE_STAGE_NAMES if batch_stage_entries[stage]
    ]
    if available_stages:
        selected_stage = st.radio(
            "Structure stage",
            available_stages,
            horizontal=True,
            key=f"result-stage-{batch.id}",
        )
        stage_entries = batch_stage_entries[selected_stage]
        option_labels = [label for label, _, _ in stage_entries]
        selected_option = st.selectbox(
            "Candidate or adsorption site",
            option_labels,
            key=f"result-structure-{batch.id}-{selected_stage}",
        )
        selected_label, selected_path, selected_structure_job = stage_entries[
            option_labels.index(selected_option)
        ]
        _render_structure_panel(
            st,
            selected_path,
            title=f"{selected_stage} · {selected_label}",
            key=(
                f"result-{batch.id}-{selected_structure_job.id}-"
                f"{sha256(selected_path.encode()).hexdigest()[:8]}"
            ),
            highlight_elements=_candidate_highlight_elements(
                selected_structure_job.payload
            ),
            highlight_atom_indices=_candidate_highlight_indices(
                selected_structure_job.payload
            ),
            preview_paths=selected_structure_job.result,
            height=560,
        )
    else:
        st.info("No calculation structures are available to display in the results.")

    images = _jpg_paths(job.result)
    if not images:
        images = _jpg_paths(job.payload.get("preview_paths", {}))
    if images:
        with st.expander("All static view images", expanded=False):
            st.image(images[:12], width=340)


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="SAGE_AI", page_icon="🧪", layout="wide")
    settings = Settings.from_env()
    orchestrator = Orchestrator(settings.data_dir)
    worker_controller = (
        get_embedded_worker(
            settings.data_dir,
            poll_seconds=settings.worker_poll_seconds,
        )
        if settings.embedded_worker
        else None
    )
    integrations = _integration_sidebar(st, settings)
    st.title("SAGE_AI")
    st.caption("Research request → automatic source and condition selection → automatic surface preparation → sequential SAGE calculations")

    request_tab, queue_tab, results_tab, advanced_tab = st.tabs(
        ["AI workflow", "Selection and queue", "Results", "Advanced SAGE"]
    )
    with request_tab:
        _request_page(st, orchestrator, settings, integrations, worker_controller)
    with queue_tab:
        _queue_page(st, orchestrator, worker_controller)
    with results_tab:
        _results_page(st, orchestrator)
    with advanced_tab:
        st.info(
            "The detailed controls of the main SAGE interface remain available. Run "
            "`streamlit run app/Home.py` in a separate terminal."
        )


if __name__ in {"__main__", "__mp_main__"}:
    main()
