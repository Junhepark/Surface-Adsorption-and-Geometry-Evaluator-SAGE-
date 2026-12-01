import re
import uuid

import numpy as np
import pandas as pd
import py3Dmol
import streamlit as st
import streamlit.components.v1 as components

from ocp_app.core.structure_ops import atoms_to_xyz_string

CONTACT_DISPLAY_LEGEND = "Solid blue lines: coordination contacts · Dashed lines: hydrogen bonds and close contacts"

def _render_min_dist_panel(rep):
    """
    Based on validate_structure() results.
     Displays only OK/WARNING/CRITICAL levels (internal indices hidden).
    """
    ng = getattr(rep, "nearest_global", None) or {}
    nbp = getattr(rep, "nearest_by_pair", None) or []

    if (not ng) or (not nbp):
        st.info("Min interatomic distance: not available.")
        return

    g_pair = str(ng.get("pair", ""))
    g_dmin = ng.get("d_min", None)
    if g_dmin is None:
        st.info("Min interatomic distance: not available.")
        return

    g_flag = "ok"
    for p in nbp:
        if getattr(p, "pair", "") == g_pair:
            g_flag = str(getattr(p, "flag", "ok"))
            break

    level = g_flag.upper()
    line = (
        f"Min interatomic distance: **{float(g_dmin):.3f} Å** (**{g_pair}**)  \n"
        f"Level: **{level}** (source: validate_structure)"
    )

    if g_flag.lower().startswith("crit"):
        st.error(line)
    elif g_flag.lower().startswith("warn"):
        st.warning(line)
    else:
        st.success(line)

    rows = []
    for p in nbp:
        rows.append({
            "pair": getattr(p, "pair", ""),
            "d_min (Å)": float(getattr(p, "d_min", np.nan)),
            "d_mean (Å)": float(getattr(p, "d_mean", np.nan)),
            "n_bonds": int(getattr(p, "n_bonds", 0)),
            "level": str(getattr(p, "flag", "ok")).upper(),
        })
    df_pair = pd.DataFrame(rows).sort_values("d_min (Å)")

    with st.expander("Min distances by element pair (OK/WARNING/CRITICAL)", expanded=False):
        st.dataframe(df_pair, use_container_width=True)

def _periodic_host_display_geometry(atoms, contacts, host_n):
    """Show one periodic host image around the selected contact, on a copy.

    The local window contains the same atoms. Each host atom moves only by a
    periodic lattice vector, while molecular guests are left whole for the
    contact renderer below. Slab preparation never wraps across its vacuum.
    """
    from ase.geometry import find_mic
    if type(host_n) is not int or not 1 <= host_n <= len(atoms):
        raise ValueError("The periodic display requires the original host atom count.")
    display = atoms.copy()
    anchor = None
    for contact in contacts or []:
        if not contact.get("contact_valid", False):
            continue
        host = int(contact["host_atom"])
        guest = int(contact["guest_atom"])
        indices = tuple(int(i) for i in contact["guest_indices"])
        if (0 <= host < host_n and host_n <= guest < len(atoms)
                and guest in indices and all(host_n <= i < len(atoms) for i in indices)):
            anchor = host
            break
    if anchor is None:
        return display
    pbc = atoms.pbc.copy()
    preparation = atoms.info.get("mof_preparation", {})
    scope = atoms.info.get("mof_surface_scope", {})
    if ((isinstance(preparation, dict) and preparation.get("route") == "layered_surface")
            or (isinstance(scope, dict) and scope.get("geometry") == "layered_surface")):
        pbc[2] = False
    focus = atoms.positions[anchor]
    vectors, _ = find_mic(atoms.positions[:host_n] - focus, atoms.cell, pbc=pbc)
    display.positions[:host_n] = focus + vectors
    return display


def _contact_display_geometry(atoms, contacts):
    """Place whole guest fragments beside the contacted periodic host image.

    Only a rendering copy is translated by a cell vector. No coordinate,
    chemical bond or exported/calculated structure is changed.
    """
    from ase.geometry import find_mic
    display = atoms.copy()
    lines = []
    moved = set()
    for contact in contacts or []:
        if not contact.get("contact_valid", False):
            continue
        host = int(contact["host_atom"])
        guest = int(contact["guest_atom"])
        indices = tuple(int(i) for i in contact["guest_indices"])
        if (not indices or guest not in indices or host in indices
                or min((host, *indices)) < 0 or max((host, *indices)) >= len(display)):
            continue
        vector, distance = find_mic(atoms.positions[guest] - atoms.positions[host],
                                    atoms.cell, pbc=contact.get("pbc", atoms.pbc))
        if not np.isfinite(distance) or float(distance) < .5:
            continue
        interaction = contact.get("interaction_type", "proximity_control")
        limit = contact.get("contact_limit_A", contact.get("maximum_contact_distance_A"))
        if limit is None and interaction == "coordination":
            from ase.data import covalent_radii
            limit = covalent_radii[atoms.numbers[host]] + covalent_radii[atoms.numbers[guest]] + .5
        if limit is not None and float(distance) > float(limit) + 1e-8:
            continue
        if indices not in moved:
            shift = atoms.positions[host] + vector - atoms.positions[guest]
            display.positions[list(indices)] += shift
            moved.add(indices)
        start, end = display.positions[host].copy(), display.positions[guest].copy()
        if abs(np.linalg.norm(end - start) - float(distance)) > 1e-5:
            continue
        lines.append({"start": start, "end": end, "distance_A": float(distance),
                      "interaction_type": interaction,
                      "label": contact.get("label", "") + f" {atoms[host].symbol}···{atoms[guest].symbol}"})
    return display, lines


def adsorption_contact_caption(contacts):
    """Compact distance evidence for the contacts actually represented in 3D."""
    entries = []
    for contact in contacts:
        distance = float(contact["distance_A"])
        host = contact.get("support_element", contact.get("host_element", ""))
        guest = contact.get("adsorbate_element", contact.get("guest_element", ""))
        pair = f" ({host}···{guest})" if host and guest else ""
        entries.append(f"{contact['label']}{pair}: {distance:.2f} Å")
    return " · ".join(entries)


def show_atoms_3d(atoms, height=420, width=700, tag="view", wrap=True, contacts=None, surface_normal=None,
                  periodic_host_count=None):
    atoms = atoms.copy()
    if periodic_host_count is not None:
        atoms = _periodic_host_display_geometry(atoms, contacts, periodic_host_count)
    if wrap and not contacts:
        try:
            atoms.wrap()
        except Exception:
            pass
    atoms, contact_lines = _contact_display_geometry(atoms, contacts)
    xyz_str = atoms_to_xyz_string(atoms)
    view = py3Dmol.view(width="100%", height=height)
    view.addModel(xyz_str, "xyz")
    view.setStyle({"stick": {}, "sphere": {"radius": 0.3}})
    for line in contact_lines:
        start = dict(zip("xyz", map(float, line["start"])))
        end = dict(zip("xyz", map(float, line["end"])))
        if line["interaction_type"] == "coordination":
            # A display shape for the measured contact, not an inferred bond
            # order or a restraint on the exported/calculated coordinates.
            view.addCylinder({"start": start, "end": end, "radius": .10,
                              "fromCap": 1, "toCap": 1, "color": "#147daa"})
        else:
            view.addLine({"start": start, "end": end, "dashed": True,
                          "dashLength": .16, "gapLength": .12, "color": "#147daa", "linewidth": 3})
        midpoint = (line["start"] + line["end"]) / 2
        direction = line["end"] - line["start"]
        perpendicular = np.cross(direction, [0., 0., 1.])
        if np.linalg.norm(perpendicular) < 1e-8:
            perpendicular = np.cross(direction, [0., 1., 0.])
        label_position = midpoint + .85 * perpendicular / np.linalg.norm(perpendicular)
        view.addLabel(f"{line['label']} {line['distance_A']:.2f} Å", {
            "position": dict(zip("xyz", map(float, label_position))), "fontSize": 12,
            "fontColor": "#145374", "backgroundColor": "white", "backgroundOpacity": .8,
            "borderThickness": 0, "inFront": True})
    if surface_normal is not None and len(atoms):
        normal = np.asarray(surface_normal, float)
        normal /= np.linalg.norm(normal)
        projection = atoms.positions @ normal
        top = atoms.positions[projection >= float(np.max(projection)) - .5].mean(axis=0)
        start, end = top + .3 * normal, top + 3.5 * normal
        view.addArrow({"start": dict(zip("xyz", map(float, start))),
                       "end": dict(zip("xyz", map(float, end))), "radius": .08, "color": "#168ac2"})
        view.addLabel("Surface normal +Z", {"position": dict(zip("xyz", map(float, end))),
            "fontSize": 12, "fontColor": "#145374", "backgroundColor": "white", "backgroundOpacity": .8})
    if contact_lines or surface_normal is not None:
        view.rotate(40, "x")
    view.zoomTo()
    if surface_normal is not None:
        view.zoom(.70)
    elif contact_lines:
        # Leave room for terminal H/O atoms and their contact labels.
        view.zoom(.82)

    html = view._make_html()
    html = html.replace("width: 100%;", f"width: 100%; max-width: {int(width)}px;", 1)

    new_id = f"mol_{tag}_{uuid.uuid4().hex}"
    m = re.search(r'id="([^"]+)"', html)
    if m:
        old_id = m.group(1)
        html = html.replace(f'id="{old_id}"', f'id="{new_id}"', 1)
        html = html.replace(old_id, new_id)

    components.html(html, height=height)
