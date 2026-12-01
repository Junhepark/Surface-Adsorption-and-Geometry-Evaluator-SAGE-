import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from ocp_app.core.postprocess import voc_apply_qa_policy
from ocp_app.core.voc_pathway import build_voc_pathway_summary
from ocp_app.core.voc_registry import get_voc_preset, get_voc_route


class AcetoneDescriptorTests(unittest.TestCase):
    def test_preset_lists_only_individual_fragments(self):
        route = get_voc_route("acetone", None)
        self.assertEqual(route["key"], "oxidation")
        self.assertEqual(route["states"], ["CH3CO*", "CH3*", "CO*"])
        self.assertEqual(route["edges"], [])
        self.assertEqual(
            [seed[0] for seed in get_voc_preset("acetone")["fragment_seeds"]["CH3CO*"]],
            ["carbonyl_c", "carbonyl_o"],
        )

    def test_unconverged_candidate_does_not_appear_in_the_map(self):
        candidates = pd.DataFrame([
            {
                "target_voc": "acetone", "voc_route": "oxidation",
                "descriptor_state": "CH3CO*", "adsorbate": "CH3CO*", "ΔE_proxy (eV)": -2.0,
                "qa": "not_converged", "qa_note": "fragment_force_tolerance_not_reached",
                "descriptor_energy_valid": False, "site_label": "Hg_top_0",
            },
            {
                "target_voc": "acetone", "voc_route": "oxidation",
                "descriptor_state": "CH3CO*", "adsorbate": "CH3CO*", "ΔE_proxy (eV)": -0.8,
                "qa": "ok_normal_relax_proxy", "descriptor_energy_valid": True, "site_label": "Sn_top_1",
            },
        ])
        checked = voc_apply_qa_policy(candidates)
        self.assertEqual(checked.loc[0, "qa"], "not_converged")
        self.assertEqual(checked.loc[0, "qa_note"], "fragment_force_tolerance_not_reached")
        self.assertEqual(checked.loc[0, "reliability"], "unreliable")
        summary = build_voc_pathway_summary(checked, voc_key="acetone", route_key="oxidation")
        self.assertEqual(summary["nodes"][0]["selected_energy_eV"], -0.8)
        self.assertEqual(summary["nodes"][0]["attempt_count"], 2)
        self.assertFalse(summary["nodes"][1]["energy_available"])
        self.assertIn("methane", summary["warning"])


@unittest.skipUnless(find_spec("ase") and find_spec("torch"), "requires the SAGE runtime")
class AcetoneFragmentGeometryTests(unittest.TestCase):
    def setUp(self):
        from ase import Atoms
        from ocp_app.core.anchors import voc_mode

        self.engine = voc_mode
        self.slab = Atoms(
            ["Sn", "Hg", "O", "H"],
            positions=[[0.15, 2, 5], [5, 5, 5], [0.15, 6, 5], [0.15, 6, 5.98]],
            cell=[10, 10, 25], pbc=True,
        )

    def test_methyl_boundary_and_detachment(self):
        engine = self.engine
        sites = engine.find_acetone_oxide_sites(self.slab, "fast_routed")
        self.assertEqual({record["oxide_site_elements"] for record in sites}, {"Sn", "Hg"})
        sn_site = next(record["site"] for record in sites if record["oxide_site_elements"] == "Sn")
        atoms, groups = engine.build_acetone_fragment_seed(self.slab, sn_site, "CH3*")
        self.assertEqual(atoms[len(self.slab):].get_chemical_formula(), "CH3")
        atoms.positions[len(self.slab):, 0] += 10.0
        qa = engine._qa_state(self.slab, atoms, groups, {}, initial_site_xy=sn_site.position[:2])
        self.assertEqual(qa["qa"], "ok")
        self.assertEqual(qa["contact_surface_element"], "Sn")
        atoms.positions[len(self.slab):, 2] += 4.0
        qa = engine._qa_state(self.slab, atoms, groups, {}, initial_site_xy=sn_site.position[:2])
        self.assertFalse(qa["bound_geometry_valid"])

    def test_oxide_run_uses_two_acetyl_seeds_and_balanced_references(self):
        engine = self.engine
        gas_energies = {"CH3CHO": -30.0, "CH4": -20.0, "CO": -10.0}
        state_energies = {"CH3CO": -129.0, "CH3": -119.0, "CO": -111.0}

        def relax(atoms, **kwargs):
            self.assertFalse(kwargs["anchor_xy_lock"])
            group = kwargs["ads_groups"][0]
            return atoms, state_energies[group["ads_key"]], {
                "converged": group["anchor_mode"] != "carbonyl_o", "relax_policy": "normal_relax_proxy",
            }

        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "sample" / "sites").mkdir(parents=True)
            (root / "gas").mkdir()
            slab_result = (self.slab, -100.0, -4.0, 0, 0, 0, 0, {}, root / "gas", root / "sample")
            fake_calc = SimpleNamespace(sage_cache_identity={"model": "test", "task": "oc25"})
            with (
                patch.object(engine, "calc", fake_calc),
                patch.object(engine, "_prepare_slab", return_value=slab_result),
                patch.object(engine, "_get_gas_box_energies", return_value=gas_energies) as refs,
                patch.object(engine, "_relax_state", side_effect=relax),
            ):
                csv_path, meta = engine._run_voc_proxy(
                    "oxide", str(root / "slab.cif"), root, ("ontop",), 20.0, 3, "Fast", None,
                    target_voc="acetone", ref_dir=root / "absent_refs", oxide_voc_site_policy="fast_routed",
                )
            self.assertEqual({call.args[0][0] for call in refs.call_args_list}, set(gas_energies))
            self.assertEqual(meta["reference_energies"], {"CH3CO": -28.0, "CH3": -18.0, "CO": -10.0})
            self.assertEqual(meta["voc_route"], "oxidation")
            rows = pd.read_csv(csv_path)
            self.assertEqual(len(rows), 8)
            self.assertEqual(rows["initial_structure_cif"].nunique(), 8)
            self.assertTrue(all(Path(value).is_file() for value in rows["initial_structure_cif"]))
            unconverged = rows["anchor_mode"].eq("carbonyl_o")
            self.assertEqual(unconverged.sum(), 2)
            self.assertTrue(rows.loc[unconverged, "qa"].eq("not_converged").all())
            self.assertTrue(rows.loc[unconverged, "ΔE_proxy (eV)"].isna().all())
            np.testing.assert_allclose(rows.loc[~unconverged, "ΔE_proxy (eV)"], -1.0)
