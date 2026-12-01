"""Definitions for surface CO2 capture screening (not a kinetic model)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from .uma_runtime import DEFAULT_MODEL_NAME, DEFAULT_TASK_NAME

SCHEMA_VERSION = 7
CAPTURE_BINDING_MODES = {
    "C_bound": {"species": "CO2", "label": "CO₂ C–metal", "interaction": "coordination"},
    "O_bound": {"species": "CO2", "label": "CO₂ O–metal", "interaction": "coordination"},
    "side_on_CO": {"species": "CO2", "label": "CO₂ C/O side-on", "interaction": "coordination"},
    "flat_control": {"species": "CO2", "label": "CO₂ parallel control", "interaction": "proximity_control"},
    "water_O_bound": {"species": "H2O", "label": "H₂O O–metal", "interaction": "coordination"},
    "water_H_donor": {"species": "H2O", "label": "H₂O H→surface O", "interaction": "hydrogen_bond"},
    "water_H_acceptor": {"species": "H2O", "label": "Surface OH H→H₂O O", "interaction": "hydrogen_bond"},
}
MATERIAL_PRESETS = {
    "current": "Current experimental electrode",
    "mno2": "δ-MnO₂ / surface-mineralization reference",
    "nickel": "Ni(OH)₂–NiOOH / hydroxide redox comparison",
    "cobalt": "Co₃O₄–CoOOH / oxide redox comparison",
    "iron": "Fe₂O₃ family / hydroxylation comparison",
}


@dataclass(frozen=True)
class CaptureSettings:
    coverages: tuple[float, ...] = (0.0, 0.25)
    max_sites: int = 2
    max_backgrounds: int = 1
    azimuths: tuple[float, ...] = (0.0, 120.0, 240.0)
    surface_depth_A: float = 3.0
    free_depth_A: float = 3.0
    include_water: bool = True
    include_adsorbed_oh: bool = True
    include_adsorbed_oxygen: bool = False  # explicit metal O* parent; water/H2 balanced reservoir
    include_proton_transfer: bool = True
    include_hydrogen: bool = True  # legacy default; common evaluation makes HER competition explicit
    # Reuse neutral, atom-tracked parents for extra capture/release endpoints.
    # This does not authorize aqueous ions, a new charge state, or a pathway.
    include_extended_intermediates: bool = False
    max_candidates: int = 800
    max_regeneration_candidates: int = 16
    steps: int = 300
    fmax: float = 0.05
    model_name: str = DEFAULT_MODEL_NAME
    task: str = DEFAULT_TASK_NAME
    # Opt-in, atom-tracked surface environments. The legacy single-water and
    # lattice-protonation workflow remains unchanged when this is False.
    interface_comparison: bool = False
    water_counts: tuple[int, ...] = (4,)
    water_variants: int = 2
    water_seed: int = 0
    water_height_A: float = 2.4
    water_depth_A: float = 3.0
    # On oxygen-free metals this is OH adsorption per exposed metal atom.
    # Oxides retain the existing ``coverages`` lattice-O protonation semantics.
    surface_oh_coverages: tuple[float, ...] = (0.0, 0.25)
    # Initial-placement preset provenance. Effective toggles remain explicit so
    # diagnostic overrides are reproducible; this does not assign pH or charge.
    environment_regime: str | None = None
    # Exploratory initial poses, not fixed bonding constraints or predictions
    # of which mode is stable on an arbitrary catalyst.
    co2_binding_modes: tuple[str, ...] = ("C_bound", "O_bound", "side_on_CO", "flat_control")
    co2_bend_angles_deg: tuple[float, ...] = (135.0, 150.0)
    co2_o_approach_tilts_deg: tuple[float, ...] = (0.0, 20.0)
    water_binding_modes: tuple[str, ...] = ("water_O_bound", "water_H_donor", "water_H_acceptor")
    # Angle between the H-O-H molecular plane and the local tangent plane.
    # This is deliberately not the dipole/bisector-to-normal angle.
    water_plane_tilts_deg: tuple[float, ...] = (0.0, 15.0, 30.0)

    def validate(self):
        import math
        if self.environment_regime not in (None, 'acid', 'neutral', 'basic'):
            raise ValueError("Environment regime must be acid, neutral, basic or None.")
        for species, modes in (("CO2", self.co2_binding_modes), ("H2O", self.water_binding_modes)):
            if not modes or len(set(modes)) != len(modes) or any(
                    mode not in CAPTURE_BINDING_MODES or CAPTURE_BINDING_MODES[mode]["species"] != species
                    for mode in modes):
                raise ValueError(f"Choose distinct registered {species} binding modes.")
        if (not self.water_plane_tilts_deg or len(self.water_plane_tilts_deg) > 3
                or len(set(self.water_plane_tilts_deg)) != len(self.water_plane_tilts_deg)
                or any(not math.isfinite(value) or not 0 <= value <= 60 for value in self.water_plane_tilts_deg)):
            raise ValueError("Choose one to three distinct water plane tilts between 0 and 60 degrees.")
        if (not self.co2_bend_angles_deg or len(self.co2_bend_angles_deg) > 2
                or len(set(self.co2_bend_angles_deg)) != len(self.co2_bend_angles_deg)
                or any(not math.isfinite(value) or not 100 <= value < 180 for value in self.co2_bend_angles_deg)):
            raise ValueError("Choose one or two distinct CO2 internal bend angles between 100 and 180 degrees.")
        if (not self.co2_o_approach_tilts_deg or len(self.co2_o_approach_tilts_deg) > 2
                or len(set(self.co2_o_approach_tilts_deg)) != len(self.co2_o_approach_tilts_deg)
                or any(not math.isfinite(value) or not 0 <= value <= 60 for value in self.co2_o_approach_tilts_deg)):
            raise ValueError("Choose one or two distinct O-bound CO2 approach tilts between 0 and 60 degrees.")
        if not self.coverages or any(not math.isfinite(x) or not 0 <= x <= 1 for x in self.coverages):
            raise ValueError("OH coverages must be finite fractions between 0 and 1.")
        if self.max_sites < 1 or self.max_backgrounds < 1 or self.max_candidates < 1 or self.max_regeneration_candidates < 1:
            raise ValueError("Site, background, and candidate counts must be positive.")
        if not self.azimuths or any(not math.isfinite(x) for x in self.azimuths):
            raise ValueError("At least one finite orientation is required.")
        if self.steps < 1 or not math.isfinite(self.fmax) or self.fmax <= 0:
            raise ValueError("Relaxation settings must be positive and finite.")
        if not all(math.isfinite(x) and x > 0 for x in (self.surface_depth_A, self.free_depth_A)):
            raise ValueError("Surface and relaxation depths must be positive and finite.")
        if type(self.interface_comparison) is not bool:
            raise ValueError("interface_comparison must be a boolean.")
        if type(self.include_adsorbed_oxygen) is not bool:
            raise ValueError("include_adsorbed_oxygen must be a boolean.")
        if type(self.include_extended_intermediates) is not bool:
            raise ValueError("include_extended_intermediates must be a boolean.")
        if (not self.water_counts or len(self.water_counts) > 4
                or any(type(n) is not int or not 1 <= n <= 128 for n in self.water_counts)):
            raise ValueError("Choose one to four explicit-water counts, each between 1 and 128.")
        if type(self.water_variants) is not int or not 1 <= self.water_variants <= 8:
            raise ValueError("Water variants must be an integer between 1 and 8.")
        if type(self.water_seed) is not int or not 0 <= self.water_seed < 2 ** 32:
            raise ValueError("Water seed must be a nonnegative 32-bit integer.")
        if (not math.isfinite(self.water_height_A) or not 1.8 <= self.water_height_A <= 8.0
                or not math.isfinite(self.water_depth_A) or not 0.25 <= self.water_depth_A <= 15.0):
            raise ValueError("Water height must be 1.8–8 Å and layer depth 0.25–15 Å.")
        if (not self.surface_oh_coverages or len(self.surface_oh_coverages) > 5
                or any(not math.isfinite(x) or not 0 <= x <= 1 for x in self.surface_oh_coverages)):
            raise ValueError("Surface OH coverages must be finite fractions between 0 and 1.")


@dataclass
class CaptureCandidate:
    candidate_id: str
    atoms: Any
    kind: str
    background_id: str
    parent_id: str | None = None
    # Positive values mean species added from the reservoir to the parent.
    additions: dict[str, float] = field(default_factory=dict)
    anchor_index: int | None = None
    co2_indices: tuple[int, ...] = ()
    origins: list[str] = field(default_factory=list)
    requested_coverage: float = 0.0
    actual_added_coverage: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self):
        return {
            "candidate_id": self.candidate_id, "kind": self.kind,
            "background_id": self.background_id, "parent_id": self.parent_id,
            "additions": self.additions, "anchor_index": self.anchor_index,
            "co2_indices": list(self.co2_indices), "origins": self.origins,
            "requested_coverage": self.requested_coverage,
            "actual_added_coverage": self.actual_added_coverage,
            "symbols": self.atoms.get_chemical_symbols(),
            "atom_ids": self.atoms.arrays.get("capture_atom_id", list(range(len(self.atoms)))).tolist()
                        if "capture_atom_id" in self.atoms.arrays else list(range(len(self.atoms))),
            "positions_A": self.atoms.positions.tolist(),
            "cell_A": self.atoms.cell.array.tolist(),
            "pbc": self.atoms.pbc.tolist(), "metadata": self.metadata,
        }


@dataclass(frozen=True)
class CaptureReaction:
    reaction_id: str
    stoichiometry: dict[str, float]  # products positive, reactants negative
    role: str
    candidate_id: str
    label: str = ""

    def as_dict(self):
        from dataclasses import asdict
        return asdict(self)
