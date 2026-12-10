"""FastAPI router and Mesh tool group for decision inference endpoints."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

decision_router: APIRouter = APIRouter(prefix="/decisions")
decision_tool_group: MeshToolGroup = MeshToolGroup()
