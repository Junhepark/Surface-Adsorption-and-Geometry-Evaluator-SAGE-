from __future__ import annotations

from hashlib import sha256
from html import escape
import json
from pathlib import Path
from typing import Iterable


FORMAT_BY_SUFFIX = {
    ".cif": "cif",
    ".mcif": "cif",
    ".xyz": "xyz",
    ".pdb": "pdb",
    ".ent": "pdb",
    ".sdf": "sdf",
    ".mol": "sdf",
    ".mol2": "mol2",
    ".vasp": "vasp",
    ".poscar": "vasp",
    ".contcar": "vasp",
}


class StructureViewerError(RuntimeError):
    pass


def _javascript_json(value) -> str:
    """Serialize untrusted structure text without allowing script termination."""
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def read_structure_text(
    path: str | Path,
    *,
    max_bytes: int = 8 * 1024 * 1024,
) -> tuple[str, str]:
    structure_path = Path(path).expanduser()
    if not structure_path.is_file():
        raise StructureViewerError(f"Structure file not found: {structure_path}")
    size = structure_path.stat().st_size
    if size > max_bytes:
        raise StructureViewerError(
            f"The structure file is too large for the 3D viewer: {size / (1024 * 1024):.1f} MB"
        )
    structure_format = FORMAT_BY_SUFFIX.get(structure_path.suffix.lower())
    if structure_format is None:
        raise StructureViewerError(
            f"The 3D viewer does not support this structure format: {structure_path.suffix or 'no extension'}"
        )
    try:
        return structure_path.read_text(encoding="utf-8"), structure_format
    except UnicodeDecodeError:
        return structure_path.read_text(encoding="latin-1"), structure_format


def build_3dmol_html(
    structure_text: str,
    structure_format: str,
    *,
    title: str = "Structure",
    height: int = 520,
    highlight_elements: Iterable[str] = (),
    highlight_atom_indices: Iterable[int] = (),
    show_unit_cell: bool = False,
) -> str:
    """Build a self-contained viewer frame that loads the official 3Dmol.js client."""
    if structure_format not in set(FORMAT_BY_SUFFIX.values()):
        raise StructureViewerError(f"Unsupported 3Dmol format: {structure_format}")
    height = max(320, min(900, int(height)))
    highlights = list(
        dict.fromkeys(
            str(value).strip().capitalize()
            for value in highlight_elements
            if str(value).strip()
        )
    )
    atom_indices = sorted({int(value) for value in highlight_atom_indices if int(value) >= 0})
    identity = sha256(
        (
            structure_text
            + structure_format
            + json.dumps(highlights)
            + json.dumps(atom_indices)
        ).encode("utf-8")
    ).hexdigest()[:16]
    viewer_id = f"sage-3dmol-{identity}"
    status_id = f"sage-3dmol-status-{identity}"
    safe_title = escape(title, quote=True)
    structure_json = _javascript_json(structure_text)
    format_json = _javascript_json(structure_format)
    highlights_json = _javascript_json(highlights)
    indices_json = _javascript_json(atom_indices)
    unit_cell_json = "true" if show_unit_cell else "false"

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <style>
    html, body {{ margin: 0; padding: 0; background: #ffffff; font-family: sans-serif; }}
    .sage-viewer-shell {{ border: 1px solid #d9dee8; border-radius: 14px; overflow: hidden; background: #f8fafc; box-shadow: 0 8px 24px rgba(31, 41, 55, 0.08); }}
    .sage-viewer-bar {{ display: flex; align-items: center; gap: 6px; min-height: 42px; padding: 6px 10px; border-bottom: 1px solid #e6e9ef; background: #f7f8fb; }}
    .sage-viewer-title {{ flex: 1; min-width: 0; font-size: 13px; font-weight: 650; color: #202637; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .sage-viewer-bar button {{ border: 1px solid #cfd5df; border-radius: 6px; padding: 5px 9px; background: #fff; color: #30384a; cursor: pointer; font-size: 12px; }}
    .sage-viewer-bar button:hover {{ background: #eef2f8; }}
    #{viewer_id} {{ width: 100%; height: {height}px; position: relative; background: radial-gradient(circle at 50% 42%, #ffffff 0%, #f5f7fb 70%, #eef2f7 100%); }}
    #{status_id} {{ display: none; padding: 16px; color: #9c3b34; background: #fff2f0; font-size: 13px; }}
  </style>
</head>
<body>
  <div class="sage-viewer-shell">
    <div class="sage-viewer-bar">
      <div class="sage-viewer-title">{safe_title}</div>
      <button type="button" data-view="top">Top</button>
      <button type="button" data-view="side">Side</button>
      <button type="button" data-view="iso">Isometric</button>
      <button type="button" data-view="reset">Reset</button>
      <button type="button" data-view="ball">Ball and stick</button>
      <button type="button" data-view="space">Space filling</button>
      <button type="button" data-view="cell">Unit cell</button>
      <button type="button" data-view="spin">Spin</button>
    </div>
    <div id="{viewer_id}"></div>
    <div id="{status_id}"></div>
  </div>
  <script>
  (() => {{
    const structureData = {structure_json};
    const structureFormat = {format_json};
    const highlightedElements = {highlights_json};
    const highlightedAtomIndices = {indices_json};
    const status = document.getElementById('{status_id}');
    const target = document.getElementById('{viewer_id}');
    let attempts = 0;
    const fail = (message) => {{
      target.style.display = 'none';
      status.style.display = 'block';
      status.textContent = message;
    }};
    const initialize = () => {{
      if (!window.$3Dmol) {{
        attempts += 1;
        if (attempts > 100) {{
          fail('Could not load 3Dmol.js. Check the browser settings for external scripts and WebGL.');
          return;
        }}
        window.setTimeout(initialize, 100);
        return;
      }}
      try {{
        const viewer = $3Dmol.createViewer(target, {{ backgroundColor: '#f8fafc', antialias: true }});
        const model = viewer.addModel(structureData, structureFormat, {{ keepH: true }});
        let representation = 'ball';
        let cellVisible = {unit_cell_json};
        const applyRepresentation = () => {{
          if (representation === 'space') {{
            viewer.setStyle({{}}, {{ sphere: {{ scale: 0.56, colorscheme: 'Jmol' }} }});
          }} else {{
            viewer.setStyle({{}}, {{
              stick: {{ radius: 0.20, colorscheme: 'Jmol' }},
              sphere: {{ scale: 0.40, colorscheme: 'Jmol' }},
            }});
          }}
          highlightedElements.forEach((element) => {{
            viewer.setStyle({{ elem: element }}, {{
              stick: {{ radius: 0.28, color: '#ff365d' }},
              sphere: {{ scale: representation === 'space' ? 0.76 : 0.60, color: '#ff365d' }},
            }});
          }});
          highlightedAtomIndices.forEach((index) => {{
            viewer.setStyle({{ index: index }}, {{
              stick: {{ radius: 0.30, color: '#ff365d' }},
              sphere: {{ scale: representation === 'space' ? 0.82 : 0.66, color: '#ff365d' }},
            }});
          }});
          try {{ viewer.setViewStyle({{ style: 'outline', color: '#334155', width: 0.035 }}); }} catch (_) {{}}
        }};
        const applyUnitCell = () => {{
          try {{ viewer.removeAllShapes(); }} catch (_) {{}}
          if (cellVisible) {{
            try {{ viewer.addUnitCell(model, {{ box: {{ color: '#94a3b8', linewidth: 1 }} }}); }} catch (_) {{}}
          }}
        }};
        applyRepresentation();
        applyUnitCell();
        viewer.setClickable({{}}, true, (atom) => {{
          if (atom.__sageLabel) {{ viewer.removeLabel(atom.__sageLabel); atom.__sageLabel = null; viewer.render(); return; }}
          atom.__sageLabel = viewer.addLabel(`${{atom.elem}} · index ${{atom.index}}`, {{
            position: {{ x: atom.x, y: atom.y, z: atom.z }},
            backgroundColor: '#111827',
            fontColor: '#ffffff',
            fontSize: 12,
            borderThickness: 0,
            inFront: true,
          }});
          viewer.render();
        }});
        viewer.zoomTo();
        viewer.render();
        const topView = viewer.getView().slice();
        viewer.setView(topView.slice());
        viewer.rotate(90, 'x');
        const sideView = viewer.getView().slice();
        viewer.setView(topView.slice());
        viewer.rotate(55, 'x');
        viewer.rotate(35, 'y');
        const isoView = viewer.getView().slice();
        viewer.setView(isoView.slice());
        viewer.render();
        let spinning = false;
        document.querySelectorAll('#{viewer_id}, .sage-viewer-bar').forEach(() => {{}});
        document.querySelectorAll('[data-view]').forEach((button) => {{
          button.addEventListener('click', () => {{
            const action = button.dataset.view;
            if (action !== 'spin' && spinning) {{ viewer.spin(false); spinning = false; }}
            if (action === 'reset' || action === 'iso') {{ viewer.setView(isoView.slice()); }}
            if (action === 'top') {{ viewer.setView(topView.slice()); }}
            if (action === 'side') {{ viewer.setView(sideView.slice()); }}
            if (action === 'ball') {{ representation = 'ball'; applyRepresentation(); }}
            if (action === 'space') {{ representation = 'space'; applyRepresentation(); }}
            if (action === 'cell') {{ cellVisible = !cellVisible; applyUnitCell(); }}
            if (action === 'spin') {{ spinning = !spinning; viewer.spin(spinning ? 'y' : false, 0.6); }}
            viewer.render();
          }});
        }});
        window.addEventListener('resize', () => viewer.resize());
      }} catch (error) {{
        fail(`Could not display the structure in 3D: ${{error && error.message ? error.message : error}}`);
      }}
    }};
    initialize();
  }})();
  </script>
</body>
</html>"""


def structure_viewer_html(
    path: str | Path,
    *,
    title: str | None = None,
    height: int = 520,
    highlight_elements: Iterable[str] = (),
    highlight_atom_indices: Iterable[int] = (),
    show_unit_cell: bool = False,
) -> str:
    structure_text, structure_format = read_structure_text(path)
    return build_3dmol_html(
        structure_text,
        structure_format,
        title=title or Path(path).name,
        height=height,
        highlight_elements=highlight_elements,
        highlight_atom_indices=highlight_atom_indices,
        show_unit_cell=show_unit_cell,
    )


def render_structure_viewer(
    path: str | Path,
    *,
    title: str | None = None,
    height: int = 520,
    highlight_elements: Iterable[str] = (),
    highlight_atom_indices: Iterable[int] = (),
    show_unit_cell: bool = False,
) -> None:
    """Render one interactive structure in Streamlit without touching the worker."""
    import streamlit.components.v1 as components

    html = structure_viewer_html(
        path,
        title=title,
        height=height,
        highlight_elements=highlight_elements,
        highlight_atom_indices=highlight_atom_indices,
        show_unit_cell=show_unit_cell,
    )
    components.html(html, height=height + 62, scrolling=False)
