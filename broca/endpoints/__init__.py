"""Compose the FastAPI routers and Mesh tool groups for Broca."""

from fastapi import APIRouter
from mesh.connections.fastapi import create_mesh_router
from mesh.router import MeshRouter
from mesh.tool_group import MeshToolGroup

from .audio import audio_router, audio_tool_group
from .desicion import decision_router, decision_tool_group
from .embedding import embedding_router, embedding_tool_group
from .images import images_router, images_tool_group
from .models import models_router, models_tool_group
from .system import system_router, system_tool_group
from .text import text_router, text_tool_group
from .ui import ui_router, ui_tool_group
from .video import video_router, video_tool_group

router = APIRouter()
tool_group: MeshToolGroup = MeshToolGroup()

router.include_router(system_router)
tool_group.add_tool_group(system_tool_group)

ai_router: APIRouter = APIRouter(prefix="/v1")
ai_tool_group: MeshToolGroup = MeshToolGroup()

ai_router.include_router(audio_router)
ai_router.include_router(decision_router)
ai_router.include_router(embedding_router)
ai_router.include_router(images_router)
ai_router.include_router(models_router)
ai_router.include_router(text_router)
ai_router.include_router(video_router)

ai_tool_group.add_tool_group(audio_tool_group)
ai_tool_group.add_tool_group(decision_tool_group)
ai_tool_group.add_tool_group(embedding_tool_group)
ai_tool_group.add_tool_group(images_tool_group)
ai_tool_group.add_tool_group(models_tool_group)
ai_tool_group.add_tool_group(text_tool_group)
ai_tool_group.add_tool_group(video_tool_group)

router.include_router(ai_router)
router.include_router(ui_router)

tool_group.add_tool_group(ai_tool_group)
tool_group.add_tool_group(ui_tool_group)

_mesh_node = MeshRouter()
_mesh_node.add_tool_group(tool_group)
mesh_router = create_mesh_router(_mesh_node)
