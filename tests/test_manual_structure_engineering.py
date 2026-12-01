from ase.build import fcc111

from ocp_app.core.structure_engineering import (
    analyze_parent_slab,
    build_adatom_candidate_at_site,
    build_substitution_candidate_at_index,
    build_vacancy_candidate_at_index,
    detect_selectable_adatom_sites,
)


def test_manual_substitution_uses_exact_index():
    slab = fcc111("Ag", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
    analysis = analyze_parent_slab(slab)
    idx = int(analysis["top_indices"][3])
    c = build_substitution_candidate_at_index(
        slab, host="Ag", dopant="Cu", target_index=idx, depth="surface"
    )
    assert c.atoms[idx].symbol == "Cu"
    assert c.recipe.target_indices == (idx,)
    assert c.recipe.parameters["selection_mode"] == "manual"


def test_manual_vacancy_uses_exact_index():
    slab = fcc111("Ag", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
    analysis = analyze_parent_slab(slab)
    idx = int(analysis["top_indices"][5])
    c = build_vacancy_candidate_at_index(
        slab, element="Ag", target_index=idx, depth="surface"
    )
    assert len(c.atoms) == len(slab) - 1
    assert c.atom_provenance["removed_parent_index"] == idx
    assert c.recipe.parameters["selection_mode"] == "manual"


def test_manual_adatom_uses_exact_site():
    slab = fcc111("Ag", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
    sites = detect_selectable_adatom_sites(slab, site_kinds=("ontop",))
    site_index = min(3, len(sites) - 1)
    site = sites[site_index]
    c = build_adatom_candidate_at_site(
        slab, adatom="Cu", site=site, site_index=site_index
    )
    assert len(c.atoms) == len(slab) + 1
    assert c.recipe.target_indices == tuple(site.surface_indices)
    assert c.recipe.parameters["selected_site_index"] == site_index
    assert c.recipe.parameters["selection_mode"] == "manual"
