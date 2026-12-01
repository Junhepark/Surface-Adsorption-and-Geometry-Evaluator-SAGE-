from __future__ import annotations

import re

from .enums import (
    DecisionSource,
    FacetPolicy,
    SourceKind,
    StructureKind,
    SubstitutionCountPolicy,
)
from .input_validation import InvalidMaterialsProjectQuery, normalize_materials_project_query
from .schemas import DecisionRecord, ParsedIntent


_FORMULA = r"(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?)+"
_MP_ID = re.compile(r"\b(?:mp|mvc)-\d+\b", re.IGNORECASE)
_FACET = re.compile(r"[\(\[]\s*([^\)\]]{1,20})\s*[\)\]]")
_SUBSTITUTION = re.compile(r"치환|도핑|substitut|\bdop(?:e|ing|ed)?\b", re.IGNORECASE)
_UNSUPPORTED_SURFACE_PROCESS = re.compile(
    r"코팅|도금|증착|합성|coating|plating|deposition|synthesis",
    re.IGNORECASE,
)
_INTERSTITIAL_OR_VACANCY = re.compile(
    r"침입형|공공|빈자리|interstitial|vacanc|charge[- ]?compensat",
    re.IGNORECASE,
)
_PURE_ELEMENT = re.compile(r"^[A-Z][a-z]?$")


def _explicit_facet(text: str) -> tuple[int, int, int] | None:
    for match in _FACET.finditer(text):
        raw = match.group(1).strip()
        values: list[int] = []
        if "," in raw:
            parts = [part.strip() for part in raw.split(",")]
            if len(parts) == 3 and all(re.fullmatch(r"[+-]?\d+", part) for part in parts):
                values = [int(part) for part in parts]
        elif re.fullmatch(r"\d{3}", raw):
            values = [int(character) for character in raw]
        elif re.fullmatch(r"[+-]?\d+\s+[+-]?\d+\s+[+-]?\d+", raw):
            values = [int(part) for part in raw.split()]
        if len(values) == 3 and values != [0, 0, 0]:
            return (values[0], values[1], values[2])
    return None


def _explicit_source(text: str) -> str | None:
    material_id = _MP_ID.search(text)
    if material_id:
        return material_id.group(0).lower()

    patterns = (
        rf"(?<![A-Za-z0-9])(?P<formula>{_FORMULA})\s*\([^\)]{{1,20}}\)\s*(?:표면|surface|slab)",
        rf"(?<![A-Za-z0-9])(?P<formula>{_FORMULA})\s*(?:표면|surface|slab)",
        rf"^\s*(?P<formula>{_FORMULA})(?=\s|\(|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue
        candidate = match.group("formula")
        try:
            return normalize_materials_project_query(candidate)
        except InvalidMaterialsProjectQuery:
            continue
    return None


def _explicit_substitution_elements(
    text: str,
    *,
    source_value: str | None,
) -> tuple[str | None, list[str]]:
    host: str | None = None
    dopants: list[str] = []

    korean_pair = re.search(
        r"\b([A-Z][a-z]?)\s*(?:원자\s*)?(?:를|을)\s*"
        r"([A-Z][a-z]?)\s*(?:로|으로)\s*(?:치환|도핑)",
        text,
    )
    if korean_pair:
        host = korean_pair.group(1)
        dopants.append(korean_pair.group(2))

    english_pair = re.search(
        r"(?:replace|substitute)\s+(?:surface\s+)?([A-Z][a-z]?).*?"
        r"(?:with|by)\s+([A-Z][a-z]?)\b",
        text,
        re.IGNORECASE,
    )
    if english_pair:
        host = english_pair.group(1).capitalize()
        dopants.append(english_pair.group(2).capitalize())

    dopant_patterns = (
        r"\b([A-Z][a-z]?)\s*(?:로|으로)\s*(?:치환|도핑)",
        r"\b([A-Z][a-z]?)\s*(?:를|을)\s*도핑",
        r"(?:with|by)\s+([A-Z][a-z]?)\b.*?(?:substitut|dop)",
        r"(?:substitut|dop).*?(?:with|by)\s+([A-Z][a-z]?)\b",
    )
    for pattern in dopant_patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            value = match.group(1).capitalize()
            if value not in dopants:
                dopants.append(value)

    if host is None and source_value and _PURE_ELEMENT.fullmatch(source_value):
        host = source_value
    if host is not None:
        dopants = [dopant for dopant in dopants if dopant != host]
    return host, dopants


_COUNT_WORDS = {
    "하나": 1,
    "한": 1,
    "한개": 1,
    "한 개": 1,
    "one": 1,
    "두": 2,
    "둘": 2,
    "두개": 2,
    "두 개": 2,
    "two": 2,
}


def _explicit_count(text: str) -> int | None:
    patterns = (
        r"원자\s*(하나|한\s*개|두\s*개|\d+\s*개?)(?:를|을)?",
        r"\b[A-Z][a-z]?\s*(?:로|으로)\s*(하나|한\s*개|두\s*개|\d+\s*개)",
        r"\b(one|two|\d+)\s+(?:surface\s+)?atoms?\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue
        raw = re.sub(r"\s+", " ", match.group(1).strip().lower())
        compact = raw.replace(" ", "")
        if raw in _COUNT_WORDS:
            return _COUNT_WORDS[raw]
        if compact in _COUNT_WORDS:
            return _COUNT_WORDS[compact]
        digits = re.search(r"\d+", raw)
        if digits:
            return int(digits.group(0))
    return None


def _explicit_depth(text: str) -> str | None:
    if re.search(r"subsurface|표면\s*(?:아래|하부)|아표면", text, re.IGNORECASE):
        return "subsurface"
    if re.search(r"surface|표면", text, re.IGNORECASE):
        return "surface"
    if re.search(r"bulk|벌크|내부", text, re.IGNORECASE):
        return "bulk"
    return None


def _explicit_reaction(text: str) -> tuple[str | None, list[str]]:
    if re.search(
        r"\bHER\b|hydrogen evolution|수소\s*(?:발생|관련|흡착|계산)|"
        r"(?:계산|흡착|스크리닝).*?수소|\bH\*?\s*(?:adsorption|흡착)",
        text,
        re.IGNORECASE,
    ):
        return "HER", ["H*"]
    if re.search(r"\bCO2RR\b|CO2 reduction|이산화탄소\s*환원", text, re.IGNORECASE):
        return "CO2RR", []
    if re.search(r"\bOER\b|oxygen evolution|산소\s*발생", text, re.IGNORECASE):
        return "OER", []
    return None, []


def _decision_map(intent: ParsedIntent) -> dict[str, DecisionRecord]:
    return {decision.field: decision for decision in intent.decisions}


def _question_for(field: str) -> str:
    questions = {
        "intent": "Specify whether you want substitution, doping, or adsorption.",
        "source_value": "Specify the host chemical formula or CIF structure.",
        "structure_kind": "Specify whether the input is a bulk structure or a prepared slab.",
        "host": "Specify the element to replace.",
        "dopants": "Specify the replacement element.",
        "depth": "Select the substitution depth: surface, subsurface, or bulk.",
    }
    return questions.get(field, f"Confirm the {field} setting.")


def reconcile_intent(text: str, intent: ParsedIntent) -> ParsedIntent:
    """Cross-check an LLM interpretation against explicit user tokens.

    Explicit syntax wins over model output. The guard never creates an MP ID,
    facet, element, or count that is absent from either the user text or an
    allowed deterministic SAGE policy.
    """

    data = intent.model_dump(mode="python")
    warnings = list(intent.warnings)
    assumptions = list(intent.assumptions)
    decisions = _decision_map(intent)

    if _UNSUPPORTED_SURFACE_PROCESS.search(text) or _INTERSTITIAL_OR_VACANCY.search(text):
        data["status"] = "unsupported"
        data["intent"] = "unknown"
        warnings.append(
            "The request was interpreted as coating, deposition, synthesis, interstitial doping, or vacancy creation, "
            "which is outside the atomic-substitution scope of prototype v1."
        )
        data["warnings"] = list(dict.fromkeys(warnings))
        return ParsedIntent.model_validate(data)

    explicit_source = _explicit_source(text)
    if explicit_source:
        data["source_kind"] = SourceKind.MATERIALS_PROJECT.value
        data["source_value"] = explicit_source
        data["structure_kind"] = StructureKind.BULK.value
        decisions["source_value"] = DecisionRecord(
            field="source_value",
            source=DecisionSource.USER_EXPLICIT,
            reason=f"Identified the structure query {explicit_source} in the research request.",
        )

    if _SUBSTITUTION.search(text):
        data["intent"] = "substitution_screening"
        decisions["intent"] = DecisionRecord(
            field="intent",
            source=DecisionSource.AGENT_EXTRACTED,
            reason="Normalized the substitution or doping request to an atomic-substitution operation.",
        )

    host, dopants = _explicit_substitution_elements(
        text,
        source_value=explicit_source or data.get("source_value"),
    )
    if host:
        data["host"] = host
        decisions["host"] = DecisionRecord(
            field="host",
            source=DecisionSource.AGENT_EXTRACTED,
            reason=f"Identified {host} as the element to replace.",
        )
    if dopants:
        data["dopants"] = dopants
        decisions["dopants"] = DecisionRecord(
            field="dopants",
            source=DecisionSource.AGENT_EXTRACTED,
            reason=f"Identified {', '.join(dopants)} as the replacement element(s).",
        )

    depth = _explicit_depth(text)
    if depth:
        data["depth"] = depth
        decisions["depth"] = DecisionRecord(
            field="depth",
            source=DecisionSource.AGENT_EXTRACTED,
            reason=f"Interpreted the substitution depth as {depth}.",
        )

    facet = _explicit_facet(text)
    if facet is not None:
        data["facet"] = facet
        data["facet_policy"] = FacetPolicy.EXPLICIT.value
        decisions["facet"] = DecisionRecord(
            field="facet",
            source=DecisionSource.AGENT_EXTRACTED,
            reason=f"Normalized the explicit Miller index to {facet}.",
        )
    elif data.get("facet") is not None:
        data["facet"] = None
        data["facet_policy"] = (
            FacetPolicy.PRESERVE_INPUT_SLAB.value
            if data.get("structure_kind") == StructureKind.SLAB.value
            else FacetPolicy.SAGE_RECOMMENDED.value
        )
        warnings.append("Removed facet values not specified in the request.")
    elif data.get("structure_kind") == StructureKind.SLAB.value:
        data["facet_policy"] = FacetPolicy.PRESERVE_INPUT_SLAB.value
    else:
        data["facet_policy"] = FacetPolicy.SAGE_RECOMMENDED.value
        decisions["facet"] = DecisionRecord(
            field="facet",
            source=DecisionSource.SAGE_POLICY,
            reason="No facet was specified; using the SAGE recommended-facet enumeration policy.",
        )

    count = _explicit_count(text)
    if count is not None:
        data["substitution_count"] = count
        data["substitution_count_policy"] = SubstitutionCountPolicy.EXPLICIT.value
        decisions["substitution_count"] = DecisionRecord(
            field="substitution_count",
            source=DecisionSource.AGENT_EXTRACTED,
            reason=f"Normalized the explicit substitution count to {count} atom(s).",
        )
    elif data.get("intent") == "substitution_screening":
        data["substitution_count"] = 1
        data["substitution_count_policy"] = (
            SubstitutionCountPolicy.ENUMERATE_SINGLE_SITES.value
        )
        decisions["substitution_count"] = DecisionRecord(
            field="substitution_count",
            source=DecisionSource.SAGE_POLICY,
            reason="No count was specified; enumerating a single substitution site per candidate.",
        )
        assumptions.append("Replace one atom per candidate and enumerate symmetry-distinct sites.")

    reaction, adsorbates = _explicit_reaction(text)
    if reaction:
        data["reaction"] = reaction
        data["adsorbates"] = adsorbates
        decisions["reaction"] = DecisionRecord(
            field="reaction",
            source=DecisionSource.AGENT_EXTRACTED,
            reason=f"Normalized the reaction request to a {reaction} calculation.",
        )

    required = {
        "intent": data.get("intent") if data.get("intent") != "unknown" else None,
        "source_value": data.get("source_value"),
        "structure_kind": data.get("structure_kind"),
        "host": data.get("host"),
        "dopants": data.get("dopants"),
        "depth": data.get("depth"),
    }
    missing = [field for field, value in required.items() if value is None or value == []]
    count_value = data.get("substitution_count")
    if isinstance(count_value, int) and count_value > 1:
        data["status"] = "unsupported"
        warnings.append(
            "Prototype v1 replaces one atom per candidate and does not support simultaneous multiple substitutions."
        )
    elif missing:
        data["status"] = "waiting_for_user"
    else:
        data["status"] = "ready"

    data["missing_fields"] = missing
    data["questions"] = [_question_for(field) for field in missing]
    data["warnings"] = list(dict.fromkeys(warnings))
    data["assumptions"] = list(dict.fromkeys(assumptions))
    data["decisions"] = [decisions[field].model_dump(mode="python") for field in decisions]
    return ParsedIntent.model_validate(data)
