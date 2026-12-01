"""Chemical evaluation criteria are independent of material and ML task.

Formal solution ions, bound states and neutral molecules are distinct records.
This registry describes needed evidence; membership never authorizes inference.
"""
from dataclasses import dataclass, asdict

MODEL_DOC = 'https://facebookresearch.github.io/fairchem/introduction/'
UMA_DOC = 'https://github.com/facebookresearch/fairchem/blob/main/docs/core/uma.md'
OC22_DOC = 'https://arxiv.org/html/2206.08917v3'
OC25_DOC = 'https://arxiv.org/html/2509.17862v1'

MATERIALS = {'metal': 'Metal', 'oxide': 'Metal oxide', 'mof': 'MOF'}
MECHANISMS = {
    'direct_binding': 'Direct / reversible binding',
    'redox_adduct': 'Redox–CO₂ adduct',
    'alkaline_ph_swing': 'OH⁻ / pH swing',
}
REPRESENTATIONS = {
    'neutral_proxy': 'Local interaction baseline for neutral structures',
    'explicit_interface': 'Explicit solvent/ion interface (composition and charge compensation require review)',
}


@dataclass(frozen=True)
class SpeciesSpec:
    key: str
    label: str
    formula: str
    phase: str
    formal_charge: int | None
    multiplicity: int | None
    binding: str
    site: str
    eligible_material_environment_task: tuple[str, ...]
    evidence_tier: str
    reference: str
    template: str | None = None

    def as_dict(self):
        return asdict(self)


SPECIES = {
    'CO2': SpeciesSpec('CO2', 'CO₂(g) ↔ bound CO₂', 'CO2', 'gas/bound', 0, 1, 'molecular/adduct', 'metal/linker/pore',
        ('metal/vacuum/oc20', 'mof/neutral-molecular/odac'), 'documented-subset; site accuracy requires validation', MODEL_DOC),
    'H2O': SpeciesSpec('H2O', 'H₂O: competition, coordination, and proton transfer', 'H2O', 'gas/bound', 0, 1, 'molecular/dissociated', 'metal/linker/pore',
        ('metal/vacuum/oc20', 'oxide/vacuum/oc22', 'mof/neutral-molecular/odac'), 'documented-subset', MODEL_DOC),
    'O2': SpeciesSpec('O2', 'O₂: oxygen competition / ORR reactant', 'O2', 'gas/bound', 0, 3, 'molecular', 'metal/pore',
        ('oxide/vacuum/oc22',), 'documented OC22 species; MOF route unvalidated', OC22_DOC),
    'OH_aq': SpeciesSpec('OH_aq', 'OH⁻(aq): alkaline environment', 'OH', 'aqueous', -1, None, 'solution ion', 'electrolyte',
        ('metal-oxide/explicit-solvent/oc25:conditional',), 'exact ion coverage not established by this audit', OC25_DOC),
    'OH_bound': SpeciesSpec('OH_bound', '*OH: surface hydroxylation / ORR', 'OH', 'bound', None, None, 'O-bound; charge belongs to full cell', 'metal/ligand',
        ('oxide/vacuum/oc22', 'metal-oxide/explicit-solvent/oc25:conditional'), 'bound OH is not aqueous OH−', OC22_DOC, 'OH'),
    'O_bound': SpeciesSpec('O_bound', '*O: ORR/OER state', 'O', 'bound', None, None, 'O-bound', 'metal',
        ('oxide/vacuum/oc22',), 'MOF inference unvalidated', OC22_DOC, 'O'),
    'OOH_bound': SpeciesSpec('OOH_bound', '*OOH: ORR/OER state', 'O2H', 'bound', None, None, 'O-bound', 'metal',
        ('oxide/vacuum/oc22',), 'MOF inference unvalidated', OC22_DOC, 'OOH'),
    'H_bound': SpeciesSpec('H_bound', '*H: HER competition / alkaline generation', 'H', 'bound', None, None, 'metal-H or O-H', 'metal/ligand O',
        ('metal/vacuum/oc20', 'legacy-SAGE-HER'), 'mechanism-dependent competing state', MODEL_DOC, 'H'),
    'HCO3_aq': SpeciesSpec('HCO3_aq', 'HCO₃⁻(aq): capture product', 'HCO3', 'aqueous', -1, None, 'solution product', 'electrolyte',
        (), 'balanced solution reference / validated method required', OC25_DOC),
    'CO3_aq': SpeciesSpec('CO3_aq', 'CO₃²⁻(aq): capture product', 'CO3', 'aqueous', -2, None, 'solution product', 'electrolyte',
        (), 'balanced solution reference / validated method required', OC25_DOC),
}


def default_species(mechanism, include_orr=False, include_her=False):
    if mechanism not in MECHANISMS:
        raise ValueError('Unknown capture mechanism')
    keys = ['CO2', 'H2O', 'O2', 'OH_aq', 'OH_bound', 'HCO3_aq', 'CO3_aq']
    if include_orr:
        keys += ['OOH_bound', 'O_bound']
    if include_her:
        keys += ['H_bound']
    return keys


def mechanism_requirements(mechanism, include_orr=False, include_her=False):
    common = ['Consistent task/level of theory, checkpoint, settings, constraints, and balanced references',
              '1 M KOH: experimental condition, not an automatically simulated electrolyte']
    if mechanism == 'direct_binding':
        rows = [('host + CO2(g) -> host·CO2', 'independent host/CO2/complex; frozen fragments'),
                ('host·H2O + CO2 -> host·CO2 + H2O', 'same parent/site and matched molecular references')]
    elif mechanism == 'redox_adduct':
        rows = [('host(ox) / host(red) / host(red)·CO2', 'defined electronic states, electrode electron reference and countercharge'),
                ('adduct formation / release', 'validated charge-balanced redox thermodynamics; neutral adsorption is only a sub-study')]
    elif mechanism == 'alkaline_ph_swing':
        rows = [('CO2 + OH- -> HCO3-', 'solution activities, solvation and balanced charge'),
                ('HCO3- + OH- -> CO3^2- + H2O', 'same solution reference convention')]
    else:
        raise ValueError('Unknown capture mechanism')
    if include_orr:
        rows += [('O2 + 2H2O + 4e- -> 4OH-', 'ORR purpose: O2*, OOH*, O*, OH*; potential, solvent and balanced electron reference')]
    if include_her:
        rows += [('2H2O + 2e- -> H2 + 2OH-', 'HER competition: H* and consistent water/H2/electron references')]
    return {'comparisons': [{'reaction_or_states': a, 'required_references': b} for a, b in rows], 'invariants': common}


def capability(material, representation, species, *, interface_defined=False):
    """Return implementation capability separately from documented coverage."""
    if material not in MATERIALS or representation not in REPRESENTATIONS or species not in SPECIES:
        raise ValueError('Unknown evaluation context/species')
    spec = SPECIES[species]
    if spec.phase == 'aqueous':
        return {'status': 'method_required', 'task': None,
                'reason': 'Aqueous ions are not replaced with neutral fragments. Solvation, charge compensation, balanced references, and a validated method are required.'}
    if material == 'mof':
        if representation == 'neutral_proxy' and species in {'CO2', 'H2O'}:
            return {'status': 'supported_neutral_calculation', 'task': 'odac',
                    'reason': 'Neutral CO2/H2O local interaction assessment for MOFs. This does not validate KOH stability or electrochemical regeneration.'}
        return {'status': 'review_structure_only', 'task': None,
                'reason': 'No validated automatic calculation route is available for this MOF species/interface. Structural review and links to external methods are provided.'}
    if representation == 'explicit_interface':
        return {'status': 'validation_required', 'task': 'oc25' if interface_defined else None,
                'reason': 'OC25 covers metal/oxide solvent and ion interfaces, but the actual solvent, composition, charge compensation, and coverage of the specific species require validation.'}
    return {'status': 'review_structure_only' if species in {'O2','O_bound','OOH_bound'} else 'legacy_surface_proxy',
            'task':None, 'documented_candidate_task': 'oc20' if material == 'metal' else 'oc22' if species in {'O2','OH_bound','O_bound','OOH_bound','H2O'} else 'oc25',
            'reason': 'Reuses the existing SAGE neutral surface state and geometry workflow. This record does not validate quantitative accuracy for this species or KOH conditions.'}


STABILITY_CRITERIA = (
    'structure_identity_and_periodic_connectivity', 'metal_coordination_and_ligand_integrity',
    'protonation_deprotonation_and_water_attack', 'dissolution_decomposition_and_phase_change',
    'condition_matched_KOH_concentration_temperature_potential_duration',
)
