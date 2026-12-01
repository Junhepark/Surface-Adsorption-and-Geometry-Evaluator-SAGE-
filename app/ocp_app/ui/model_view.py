"""One compact model selector shared by all SAGE entrypoints."""
from ocp_app.core.uma_runtime import (
    MODEL_PROFILES, MODEL_PROFILE_OPTIONS, INTERFACE_CONDITIONS, resolve_model_profile,
)


def render_model_selection(reaction, material):
    import streamlit as st

    if material == 'mof':
        # Material does not authorize every species on a calculator task.
        if reaction != 'CAPTURE':
            st.caption('No validated automatic task is available for this MOF assessment. Use the species-specific plans and follow-up methods in the capture assessment.')
            return None
        from ocp_app.core.uma_runtime import ModelProfile, DEFAULT_MODEL_NAME
        with st.expander('Calculation model',expanded=False):
            st.caption('Calculate CO₂ and water adsorption in neutral MOFs with UMA / ODAC.')
        return ModelProfile('mof_neutral_subset','MOF neutral molecular sub-study',DEFAULT_MODEL_NAME,'odac')

    scope_key = f"{reaction}_{material}"
    widget_key = f"sage_model_profile_{scope_key}"
    condition_key = f"sage_interface_condition_{scope_key}"
    saved = st.session_state.setdefault("_sage_model_profiles", {})
    saved_conditions = st.session_state.setdefault("_sage_interface_conditions", {})
    if widget_key not in st.session_state:
        value = saved.get(scope_key, "auto")
        st.session_state[widget_key] = value if value in MODEL_PROFILE_OPTIONS else "auto"
    if condition_key not in st.session_state:
        default = "dispersion" if reaction == "VOC" else "explicit_interface" if reaction == "CAPTURE" else "dry"
        value = saved_conditions.get(scope_key, default)
        st.session_state[condition_key] = value if value in INTERFACE_CONDITIONS else default
    with st.expander("Calculation model", expanded=False):
        if reaction == "CAPTURE":
            # Water/OH conditions are selected once in the capture workflow.
            condition = "explicit_interface"
            st.caption("Automatic selection uses OC25 for dry, hydrated, and OH-containing conditions.")
        else:
            condition = st.selectbox(
                "Interface conditions", INTERFACE_CONDITIONS,
                format_func=lambda key: {
                    "dry": "Dry surface · Small-molecule adsorption",
                    "explicit_interface": "Explicit water layer · Ionic interface",
                    "dispersion": "Adsorbates with significant dispersion interactions",
                }[key],
                key=condition_key,
            )
            if condition == "explicit_interface":
                st.caption("Select this when the structure explicitly contains water layers or ions. This option does not add water or ions.")
        saved_conditions[scope_key] = condition
        requested = st.selectbox(
            "Model selection", MODEL_PROFILE_OPTIONS,
            format_func=lambda key: "Automatic · Based on reaction and material" if key == "auto" else MODEL_PROFILES[key].label,
            key=widget_key,
        )
        saved[scope_key] = requested
        recommended = resolve_model_profile(reaction, material, interface_condition=condition)
        st.caption(f"Automatic selection: {recommended.model} / {recommended.task}")
        if recommended.task == "oc20":
            st.caption("Evaluate H, carbon, and oxygen intermediates on dry metal surfaces with UMA 1.2 / OC20.")
        elif recommended.task == "oc22":
            st.caption("OC22 is selected to match its training coverage of H, OH, O, and OOH on dry oxides. Quantitative accuracy requires validation.")
        else:
            st.caption("OC25 is selected for its broad surface and adsorbate coverage. Accuracy for this material and reaction requires separate validation.")
        if requested != "auto" and requested != recommended.key:
            st.caption("Manual settings are active. Distinguish these results from calculations using the automatic recommendations.")
            if material == "oxide" and MODEL_PROFILES[requested].task == "oc20":
                st.caption("OC20 does not include oxide training data. This setting is intended for comparison with earlier results.")
        st.caption("Within each calculation, original and modified surfaces, adsorbates, and gas references use the same model and task.")
    profile = resolve_model_profile(reaction, material, requested, interface_condition=condition)
    if reaction != "CAPTURE":
        st.caption(f"UMA for this calculation: {profile.model} / {profile.task}")
    return profile


def render_result_model(meta):
    """Label existing results with their recorded identity, not current inputs."""
    import streamlit as st

    if not isinstance(meta, dict):
        return
    identity = meta.get("CalculationIdentity") or {}
    model = identity.get("model") or meta.get("Model")
    task = identity.get("task") or meta.get("Task")
    if model and task:
        st.caption(f"UMA for the displayed result: {model} / {task}")
