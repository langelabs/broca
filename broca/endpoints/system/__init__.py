"""Public router and Mesh tool group for system metrics."""

from . import _endpoint as _endpoint
from ._router import system_router, system_tool_group
from .throughput import throughput_router, throughput_tool_group

system_router.include_router(throughput_router)
system_tool_group.add_tool_group(throughput_tool_group)

__all__ = ["system_router", "system_tool_group"]
