"""FastAPI router and Mesh tool group for embedding inference endpoints."""

from fastapi import APIRouter
from mesh.tool_group import MeshToolGroup

embedding_router: APIRouter = APIRouter(prefix="/embeddings")
embedding_tool_group: MeshToolGroup = MeshToolGroup()
