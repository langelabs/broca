"""FastAPI router and Mesh tool group for the AI dashboard and model test pages."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

ui_router: APIRouter = APIRouter()
ui_tool_group: MeshToolGroup = MeshToolGroup()
