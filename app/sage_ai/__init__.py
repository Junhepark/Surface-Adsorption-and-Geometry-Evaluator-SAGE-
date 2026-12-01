"""SAGE_AI prototype package.

SAGE_AI owns intent parsing, deterministic policy, durable job orchestration,
and result aggregation. Atomistic calculations are provided by the existing
``ocp_app.core`` package in the same SAGE repository.
"""

from .schemas import BatchRequest

__all__ = ["BatchRequest"]
__version__ = "2.0.0a13"
