"""FastAPI router and Mesh tool group for video inference endpoints."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

video_router: APIRouter = APIRouter(prefix="/videos")
video_tool_group: MeshToolGroup = MeshToolGroup()
