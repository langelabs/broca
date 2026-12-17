"""FastAPI router and Mesh tool group for image inference endpoints."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

images_router: APIRouter = APIRouter(prefix="/images")
images_tool_group: MeshToolGroup = MeshToolGroup()
