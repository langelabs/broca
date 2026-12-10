"""FastAPI router and Mesh tool group for inference throughput."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

throughput_router: APIRouter = APIRouter(prefix="/throughput")
throughput_tool_group: MeshToolGroup = MeshToolGroup()
