"""Tests for AI endpoint routers and their shared registration."""

import asyncio
import importlib

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from mesh.messages import MeshMsgCan, MeshMsgCanAck, MeshMsgMeta
from mesh.router import MeshRouter
from mesh.tool_group import MeshToolGroup

from broca import endpoints

ENDPOINT_PACKAGES = (
    ("audio", "audio", "/audio/speech"),
    ("desicion", "decision", "/decisions"),
    ("embedding", "embedding", "/embeddings"),
    ("images", "images", "/images/generations"),
    ("text", "text", "/chat/completions"),
    ("video", "video", "/videos"),
)


@pytest.mark.parametrize("package_name,modality,path", ENDPOINT_PACKAGES)
def test_endpoint_subpackage_exposes_router(
    package_name: str, modality: str, path: str
) -> None:
    """Register each POST route on its own package router.

    :param package_name: Existing endpoint subpackage name.
    :param modality: Public inference modality name.
    :param path: Route path before including the versioned router.
    :returns: None.
    """
    module = importlib.import_module(f"broca.endpoints.{package_name}")
    router = getattr(module, f"{modality}_router", None)

    assert isinstance(router, APIRouter)
    app = FastAPI()
    app.include_router(router)
    assert "post" in app.openapi()["paths"][path]


def test_main_router_mounts_every_endpoint_subpackage() -> None:
    """Document the public inference routes under the API version prefix."""
    app = FastAPI()
    app.include_router(endpoints.ai_router)

    paths = app.openapi()["paths"]
    assert set(paths) == {
        *(f"/v1{path}" for _, _, path in ENDPOINT_PACKAGES),
        "/v1/models",
        "/v1/models/{model}",
        "/v1/models/{model_id}/download",
        "/v1/models/{model_id}/loaded",
    }
    assert "get" in paths["/v1/models"]
    assert {"get", "delete"} <= paths["/v1/models/{model}"].keys()
    assert "post" in paths["/v1/models/{model_id}/download"]
    assert "put" in paths["/v1/models/{model_id}/loaded"]


def discover_tool_ids(group: MeshToolGroup) -> set[str]:
    """Read the capability IDs advertised by a node with the given tool group.

    :param group: Tool group to install on the node.
    :returns: The IDs returned in a Mesh capability discovery reply.
    """
    node = MeshRouter()
    node.add_tool_group(group)
    node_id = node.get_greeting().node_id
    peer_id = MeshRouter().get_greeting().node_id
    request = MeshMsgCan(
        meta=MeshMsgMeta(version=0, node_from=peer_id, node_to=node_id, hops=[peer_id]),
        payload=MeshMsgCan.Payload(),
    )
    reply = asyncio.run(node.hande_message(request))
    assert isinstance(reply, MeshMsgCanAck)
    return {tool.id for tool in reply.payload.can}


def test_mesh_tool_groups_follow_the_router_hierarchy() -> None:
    """Advertise each route as a capability through its package and parent groups."""
    ai_packages = [
        *((package, name) for package, name, _ in ENDPOINT_PACKAGES),
        ("models", "models"),
    ]
    route_ids: dict[str, set[str]] = {}
    tool_ids: dict[str, set[str]] = {}
    for package, name in [
        *ai_packages,
        ("system", "system"),
        ("system.throughput", "throughput"),
        ("ui", "ui"),
    ]:
        module = importlib.import_module(f"broca.endpoints.{package}")
        local_router = getattr(module, f"{name}_router")
        route_ids[name] = {
            f"{route.endpoint.__module__}.{route.endpoint.__qualname__}"
            for route in local_router.routes
            if isinstance(route, APIRoute)
        }
        assert route_ids[name]
        group = getattr(module, f"{name}_tool_group", None)
        assert isinstance(group, MeshToolGroup), f"{package} has no Mesh tool group"
        tool_ids[name] = discover_tool_ids(group)

    route_ids["system"].update(route_ids["throughput"])
    assert tool_ids == route_ids
    ai_ids = set().union(*(route_ids[name] for _, name in ai_packages))
    assert discover_tool_ids(endpoints.ai_tool_group) == ai_ids
    assert discover_tool_ids(endpoints.tool_group) == (
        ai_ids | route_ids["system"] | route_ids["ui"]
    )
