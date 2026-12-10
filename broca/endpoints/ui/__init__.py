"""Public router and Mesh tool group for the AI dashboard and model test pages."""

from . import endpoints as endpoints
from ._router import ui_router, ui_tool_group

__all__ = ["ui_router", "ui_tool_group"]
