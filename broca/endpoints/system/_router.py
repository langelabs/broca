"""FastAPI router and Mesh tool group for system metrics."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

system_router: APIRouter = APIRouter(prefix="/system")
system_tool_group: MeshToolGroup = MeshToolGroup()
