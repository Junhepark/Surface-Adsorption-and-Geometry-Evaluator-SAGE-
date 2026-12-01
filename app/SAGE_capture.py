"""Optional capture-only UI: streamlit run SAGE_capture.py.

Useful for candidate generation without loading legacy SAGE UMA engines.
"""
import io
import sys
from pathlib import Path

import streamlit as st
from ase.io import read

ROOT = Path(__file__).resolve().parent
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))
from ocp_app.ui.capture_view import render_capture_workflow

st.set_page_config(page_title="SAGE CO₂ capture", layout="wide")
st.title("SAGE — CO₂ capture")
st.caption("Upload a CIF containing a prepared slab. The same capture workflow is available after Step 2 in the main SAGE application.")
uploaded = st.file_uploader("Electrode surface CIF", type=["cif"], key="capture_slab_upload")
material_type = st.radio("Electrode type", ["oxide", "metal"], horizontal=True)
slab = None
if uploaded is not None:
    try:
        slab = read(io.StringIO(uploaded.getvalue().decode("utf-8-sig")), format="cif")
    except Exception as error:
        st.error(f"Could not read the CIF: {error}")
render_capture_workflow(slab, material_type=material_type)
