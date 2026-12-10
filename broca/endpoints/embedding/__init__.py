"""Public router and Mesh tool group for embedding inference endpoints."""

from . import _endpoint as _endpoint
from ._router import embedding_router, embedding_tool_group

__all__ = ["embedding_router", "embedding_tool_group"]
