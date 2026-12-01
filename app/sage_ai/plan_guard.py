from __future__ import annotations

from .schemas import ParsedIntent, StructureAwarePlan, StructureProfile


def _default_steps(intent: ParsedIntent, profile: StructureProfile) -> list[str]:
    steps = [
        f"Use the selected {profile.formula} {profile.structure_kind} structure as the SAGE input",
    ]
    if profile.structure_kind == "bulk":
        if intent.facet is not None:
            steps.append(f"Generate slab candidates for the specified facet {tuple(intent.facet)}")
        else:
            steps.append("Generate slab candidates by enumerating SAGE recommended facets and terminations")
    else:
        steps.append("Check the input slab vacuum and surface orientation, then apply slabify preprocessing")
    steps.extend(
        [
            "Automatically select XY repeats and slab thickness within the atom limit",
            (
                f"Replace {intent.host or 'selected host element'} atoms "
                f"with {', '.join(intent.dopants) or 'selected dopant'} to generate candidates"
            ),
            "Pass only candidates that satisfy the existing SAGE geometry and chemistry QA/QC to the selection stage",
        ]
    )
    if intent.reaction is not None or intent.adsorbates:
        steps.append(
            f"{intent.reaction or 'selected reaction'} / "
            f"{', '.join(intent.adsorbates) or 'selected adsorbate'} screening"
        )
    return steps


def reconcile_structure_plan(
    intent: ParsedIntent,
    profile: StructureProfile,
    proposed: StructureAwarePlan | None = None,
) -> StructureAwarePlan:
    """Make source facts and executable status deterministic after Agent planning."""

    warnings = list(proposed.warnings) if proposed is not None else []
    questions = list(proposed.questions) if proposed is not None else []
    plan_steps = list(proposed.plan_steps) if proposed is not None else []

    requested_host = intent.host
    host_present = bool(requested_host and requested_host in profile.elements)
    missing = list(intent.missing_fields)
    if requested_host is None and "host" not in missing:
        missing.append("host")
    if not intent.dopants and "dopants" not in missing:
        missing.append("dopants")

    if intent.status == "unsupported" or (intent.substitution_count or 1) != 1:
        status = "unsupported"
        structure_compatible = False
        warnings.append("The requested operation is outside the execution scope of prototype v1.")
    elif requested_host is not None and not host_present:
        status = "unsupported"
        structure_compatible = False
        warnings.append(
            f"The selected structure contains {profile.elements}, but not the requested host element {requested_host}."
        )
        questions.append("Select another structure or change the element to replace.")
    elif intent.status != "ready" or missing:
        status = "needs_review"
        structure_compatible = True
        questions.extend(intent.questions)
    else:
        status = "ready"
        structure_compatible = True

    source_label = profile.source_id or profile.formula
    source_summary = (
        f"{source_label}: {profile.formula}, {profile.atom_count} atoms, "
        f"{profile.structure_kind}, elements={', '.join(profile.elements)}"
    )
    operation_summary = (
        f"{requested_host or 'unspecified'} → {', '.join(intent.dopants) or 'unspecified'}, "
        f"depth={intent.depth or 'unspecified'}, facet="
        f"{tuple(intent.facet) if intent.facet is not None else intent.facet_policy}, "
        f"calculation={intent.reaction or 'structure_only'}"
    )
    if not plan_steps:
        plan_steps = _default_steps(intent, profile)

    return StructureAwarePlan(
        status=status,
        structure_compatible=structure_compatible,
        source_id=profile.source_id,
        formula=profile.formula,
        elements=profile.elements,
        atom_count=profile.atom_count,
        structure_kind=profile.structure_kind,
        host_present=host_present,
        requested_host=requested_host,
        dopants=intent.dopants,
        facet=intent.facet,
        facet_policy=intent.facet_policy,
        reaction=intent.reaction,
        adsorbates=intent.adsorbates,
        source_summary=source_summary,
        operation_summary=operation_summary,
        plan_steps=plan_steps,
        warnings=list(dict.fromkeys(warnings)),
        questions=list(dict.fromkeys(questions)),
    )
