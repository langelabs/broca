"""Public router for system metrics."""

from . import _endpoint as _endpoint
from ._router import system_router
from .throughput import throughput_router

system_router.include_router(throughput_router)

__all__ = ["system_router"]
