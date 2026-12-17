"""FastAPI router and Mesh tool group for OpenAI-compatible Models endpoints."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

models_router = APIRouter(prefix="/models")
models_tool_group: MeshToolGroup = MeshToolGroup()
