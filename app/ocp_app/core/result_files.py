"""Only load a summary explicitly produced by the selected run."""
from pathlib import Path


def current_oer_summary_path(meta):
    value = meta.get("OXYGEN_SUMMARY_CSV") if isinstance(meta, dict) else None
    if not value:
        return None
    path = Path(str(value))
    return path if path.is_file() else None

