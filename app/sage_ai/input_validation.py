from __future__ import annotations

import re


_MP_ID = re.compile(r"^(?:mp|mvc)-\d+$", re.IGNORECASE)
_CHEMICAL_SYSTEM = re.compile(r"^[A-Z][a-z]?(?:-[A-Z][a-z]?)+$")
_FORMULA = re.compile(r"^(?:[A-Z][a-z]?(?:\d+(?:\.\d+)?)?)+$")
_SECRET_LIKE = re.compile(r"^[A-Za-z0-9_-]{24,}$")


class InvalidMaterialsProjectQuery(ValueError):
    pass


def normalize_materials_project_query(value: str) -> str:
    """Accept searchable material identifiers and reject likely secret values."""
    query = str(value or "").strip()
    if not query:
        raise InvalidMaterialsProjectQuery("Enter a Materials Project search query.")
    if _SECRET_LIKE.fullmatch(query):
        raise InvalidMaterialsProjectQuery(
            "This looks like an API key. Enter a structure query such as Ni, Ni-O, or mp-1234 here. "
            "Enter your API key in the connection settings in the sidebar."
        )
    if not (
        _MP_ID.fullmatch(query)
        or _CHEMICAL_SYSTEM.fullmatch(query)
        or _FORMULA.fullmatch(query)
    ):
        raise InvalidMaterialsProjectQuery(
            "Unsupported query format. Enter a chemical formula (Fe2O3), chemical system (Ni-O), "
            "or Materials Project ID (mp-1234)."
        )
    return query
