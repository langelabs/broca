"""FastAPI router and Mesh tool group for text inference endpoints."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

text_router: APIRouter = APIRouter(prefix="/chat")
text_tool_group: MeshToolGroup = MeshToolGroup()
