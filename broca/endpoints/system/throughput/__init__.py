"""Public router for inference throughput."""

from . import _endpoint as _endpoint
from ._router import throughput_router

__all__ = ["throughput_router"]
