import pandas as pd

from ocp_app.core.voc_pathway import (
    build_voc_pathway_summary,
    select_voc_state_minima,
)


def _row(state, energy, *, route="reduction", qa="ok_normal_relax_proxy", valid=True, site="top_0"):
    return {
        "mode": "VOC",
        "target_voc": "acetaldehyde",
        "voc_route": route,
        "descriptor_state": state,
        "adsorbate": state,
        "ΔE_proxy (eV)": energy,
        "descriptor_energy_valid": valid,
        "qa": qa,
        "site_label": site,
        "initial_structure_cif": f"{site}_{state}_initial.cif",
        "structure_cif": f"{site}_{state}_relaxed.cif",
    }


def test_minimum_rule_handles_positive_and_negative_values():
    df = pd.DataFrame([
        _row("CH3CHO*", 0.42, site="a"),
        _row("CH3CHO*", 0.15, site="b"),
        _row("CH3CH2O*", -0.38, site="a"),
        _row("CH3CH2O*", -1.12, site="b"),
    ])
    out = select_voc_state_minima(df, voc_key="acetaldehyde", route_key="reduction")
    values = dict(zip(out["pathway_state_id"], out["selected_energy_eV"]))
    assert values["CH3CHO*"] == 0.15
    assert values["CH3CH2O*"] == -1.12


def test_invalid_lower_energy_is_excluded():
    df = pd.DataFrame([
        _row("CH3CH2OH*", -4.0, qa="adsorbate_fragmented", valid=False, site="bad"),
        _row("CH3CH2OH*", -0.20, site="good"),
    ])
    out = select_voc_state_minima(df, voc_key="acetaldehyde", route_key="reduction")
    assert len(out) == 1
    assert out.iloc[0]["selected_energy_eV"] == -0.20
    assert out.iloc[0]["site_label"] == "good"


def test_summary_contains_no_product_prediction_or_formation_labels():
    df = pd.DataFrame([
        _row("H*", -0.10),
        _row("CH3CHO*", -0.45),
        _row("CH3CH2O*", -0.70),
        _row("CH3CH2OH*", -0.20),
    ])
    summary = build_voc_pathway_summary(df, voc_key="acetaldehyde", route_key="reduction")
    assert summary["mode"] == "VOC_STATE_ENERGY_MAP"
    assert summary["products"] == []
    for node in summary["nodes"]:
        assert "formation_assessment" not in node
        assert "product_classification" not in node
        assert "status" not in node


def test_invalid_or_missing_state_has_no_display_energy():
    df = pd.DataFrame([
        _row("CH3CHO*", -0.45),
        _row("CH3CH2O*", -4.0, qa="adsorbate_fragmented", valid=False),
    ])
    summary = build_voc_pathway_summary(df, voc_key="acetaldehyde", route_key="reduction")
    nodes = {node["id"]: node for node in summary["nodes"]}
    assert nodes["CH3CHO*"]["selected_energy_eV"] == -0.45
    assert nodes["CH3CHO*"]["energy_available"] is True
    assert nodes["CH3CH2O*"]["selected_energy_eV"] is None
    assert nodes["CH3CH2O*"]["attempt_count"] == 1
    assert nodes["CH3CH2OH*"]["selected_energy_eV"] is None
    assert nodes["CH3CH2OH*"]["attempt_count"] == 0


def test_reduction_and_oxidation_layouts_remain_separate():
    reduction = build_voc_pathway_summary(pd.DataFrame(), voc_key="acetaldehyde", route_key="reduction")
    oxidation = build_voc_pathway_summary(pd.DataFrame(), voc_key="acetaldehyde", route_key="oxidation")
    red_ids = {node["id"] for node in reduction["nodes"]}
    ox_ids = {node["id"] for node in oxidation["nodes"]}
    assert red_ids == {"H*", "CH3CHO*", "CH3CH2O*", "CH3CH2OH*"}
    assert ox_ids == {"OH*", "CH3CHO*", "CH3CO*", "CH3COO*", "CO*", "COOH*"}


def test_oxidation_has_no_cleavage_or_co2_nodes_and_no_c1_edges():
    summary = build_voc_pathway_summary(pd.DataFrame(), voc_key="acetaldehyde", route_key="oxidation")
    ids = {node["id"] for node in summary["nodes"]}
    assert "CO2(g)" not in ids
    assert not any("cleavage" in str(node).lower() for node in summary["nodes"])
    edge_pairs = {(edge["from"], edge["to"]) for edge in summary["edges"]}
    assert ("CH3CHO*", "CH3CO*") in edge_pairs
    assert ("CH3CO*", "CH3COO*") in edge_pairs
    assert not any("CO*" in pair or "COOH*" in pair for pair in edge_pairs)


def test_energy_scale_is_fixed_blue_white_red_centered_at_zero():
    summary = build_voc_pathway_summary(pd.DataFrame(), voc_key="acetaldehyde", route_key="reduction")
    scale = summary["energy_scale"]
    assert scale["vmin_eV"] == -2.5
    assert scale["vcenter_eV"] == 0.0
    assert scale["vmax_eV"] == 2.5


def test_warning_states_numeric_only_scope():
    summary = build_voc_pathway_summary(pd.DataFrame(), voc_key="acetaldehyde", route_key="oxidation")
    warning = summary["warning"].lower()
    assert "blue" in warning and "red" in warning
    assert "does not predict products" in warning
    assert "step energies" in warning
