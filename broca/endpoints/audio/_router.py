"""FastAPI router and Mesh tool group for audio inference endpoints."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

audio_router: APIRouter = APIRouter(prefix="/audio")
audio_tool_group: MeshToolGroup = MeshToolGroup()
