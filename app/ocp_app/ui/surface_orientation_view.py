"""Compact orientation controls before any surface vacuum manipulation."""
import streamlit as st
from ocp_app.core.surface_orientation import (inspect_surface_orientation,
    orient_surface, orientation_fingerprint, ORIENTATION_SCHEMA)


def render_surface_orientation(prepared):
    st.markdown("### Surface orientation")
    try:
        current = orientation_fingerprint(prepared)
        base = st.session_state.get("surface_orientation_base_atoms")
        known = {st.session_state.get("surface_orientation_base_fingerprint"),
                 st.session_state.get("surface_orientation_applied_fingerprint")}
        if base is None or current not in known:
            base = prepared.copy()
            st.session_state["surface_orientation_base_atoms"] = base
            st.session_state["surface_orientation_base_fingerprint"] = current
        source = st.session_state["surface_orientation_base_fingerprint"]
        inspection = inspect_surface_orientation(base)
    except (ValueError, TypeError) as error:
        st.error(str(error))
        return None, None
    left, right = st.columns([3, 1])
    with left:
        axis = st.selectbox("Surface normal", ["auto", "a", "b", "c"],
            format_func=lambda value: {"auto": "Auto detect", "a": "Normal to b–c plane (a)",
                "b": "Normal to c–a plane (b)", "c": "Normal to a–b plane (c)"}[value],
            key="surface_orientation_axis_" + source[:12])
    with right:
        flip = st.checkbox("Flip surface", key="surface_orientation_flip_" + source[:12])
    if axis == "auto" and inspection["ambiguous"]:
        st.warning("The surface orientation is ambiguous. Select the direction perpendicular to the physical surface under Surface normal.")
        st.caption("For bulk structures, use Slabify from bulk. Vacuum is added after the orientation is confirmed.")
        return None, None
    try:
        oriented, record = orient_surface(base, axis=axis, flip=flip)
    except (ValueError, TypeError) as error:
        st.error(str(error))
        return None, None
    if not all(oriented.pbc[:2]):
        previous = oriented.pbc.tolist()
        oriented.set_pbc([True, True, bool(oriented.pbc[2])])
        record["surface_periodicity_correction"] = {"before": previous, "after": oriented.pbc.tolist(),
            "reason": "Explicitly selected surface plane is periodic in its two in-plane directions."}
        record["output_pbc"] = oriented.pbc.tolist()
        record["prepared_fingerprint"] = orientation_fingerprint(oriented)
        st.info("Periodic boundaries are enabled along the two in-plane directions of the selected surface. The original input settings are preserved in the preparation record.")
    request = (ORIENTATION_SCHEMA, source, axis, bool(flip))
    record["ui_request"] = list(request)
    oriented.info["surface_orientation"] = record
    st.session_state["surface_orientation_applied_fingerprint"] = orientation_fingerprint(oriented)
    st.caption(f"Normal: {record['selected_axis_label']} → +Z · vacuum gap {record['vacuum_gap_A']:.2f} Å · "
               + ("opposite face" if flip else "selected face"))
    return oriented, record
