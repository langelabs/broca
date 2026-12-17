"""Tests for AI endpoint routers and their shared registration."""

import asyncio
import importlib
from inspect import signature
from unittest.mock import AsyncMock

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from mesh.connections import BaseConnection
from mesh.messages import (
    MeshMsg,
    MeshMsgCan,
    MeshMsgCanAck,
    MeshMsgDo,
    MeshMsgDoAck,
    MeshMsgMeta,
)
from mesh.router import MeshRouter
from mesh.tool_group import MeshToolGroup

from broca import broca_mesh_router, endpoints
from broca.endpoints._mesh import MeshHttpResponse
from broca.endpoints.audio._request import SpeechRequest
from broca.inference import MODELS, audio, get_pipeline
from broca.inference._usage import MediaUsage
from broca.inference.audio._types import AudioResult

ENDPOINT_PACKAGES = (
    ("audio", "audio", "/audio/speech"),
    ("desicion", "decision", "/decisions"),
    ("embedding", "embedding", "/embeddings"),
    ("images", "images", "/images/generations"),
    ("text", "text", "/chat/completions"),
    ("video", "video", "/videos"),
)

requires_mesh_tool_options = pytest.mark.skipif(
    "enabled" not in signature(MeshToolGroup.meshed).parameters,
    reason="Requires the Mesh tool availability API in the editable checkout",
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
    if isinstance(group, MeshRouter):
        node = group
    else:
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


def test_mesh_tool_groups_follow_the_router_hierarchy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Advertise each route as a capability through its package and parent groups."""
    for model in MODELS:
        monkeypatch.setattr(get_pipeline(model), "_runtime", object())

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


def test_exported_mesh_router_serves_broca_tools() -> None:
    """Mount the public Mesh router and discover Broca's registered tools."""
    app = FastAPI()
    app.include_router(broca_mesh_router)

    with TestClient(app) as client:
        greeting = client.get("/.well-known/mesh")
        assert greeting.status_code == 200
        node_id = greeting.json()["node_id"]
        peer_id = MeshRouter().get_greeting().node_id
        request = MeshMsgCan(
            meta=MeshMsgMeta(
                version=0, node_from=peer_id, node_to=node_id, hops=[peer_id]
            ),
            payload=MeshMsgCan.Payload(),
        )
        with client.websocket_connect("/mesh") as socket:
            socket.send_text(request.model_dump_json(by_alias=True))
            reply = MeshMsgCanAck.model_validate_json(socket.receive_text())

    assert {tool.id for tool in reply.payload.can} == discover_tool_ids(
        endpoints.tool_group
    )
    assert {tool.node for tool in reply.payload.can} == {node_id}


@requires_mesh_tool_options
def test_mesh_inference_discovery_follows_each_model_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Update discovery on the exported node as individual runtimes come and go.

    :param monkeypatch: Replace real runtimes with sentinels for the test.
    """
    node = broca_mesh_router.node
    for model in MODELS:
        monkeypatch.setattr(get_pipeline(model), "_runtime", None)

    unloaded_tools = discover_tool_ids(node)
    for package, modality, _ in ENDPOINT_PACKAGES:
        module = importlib.import_module(f"broca.endpoints.{package}")
        inference = importlib.import_module(f"broca.inference.{modality}")
        router = getattr(module, f"{modality}_router")
        (route,) = router.routes
        tool_id = f"{route.endpoint.__module__}.{route.endpoint.__qualname__}"
        assert tool_id not in unloaded_tools
        pipeline = get_pipeline(inference._model)
        monkeypatch.setattr(pipeline, "_runtime", object())
        assert discover_tool_ids(node) == unloaded_tools | {tool_id}
        monkeypatch.setattr(pipeline, "_runtime", None)
        assert discover_tool_ids(node) == unloaded_tools


@requires_mesh_tool_options
def test_mesh_speech_uses_a_peer_after_unload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serialize audio and usage locally and delegate the tool after unload.

    :param monkeypatch: Stub the local audio runtime and model output.
    """
    node = MeshRouter()
    node.add_tool_group(endpoints.audio_tool_group)
    peer = MeshRouter()
    usage = MediaUsage(input_tokens=2, output_tokens=24)
    local_result = MeshHttpResponse(
        status_code=200, media_type="audio/mpeg", body_base64="bG9jYWw=", usage=usage
    )
    peer_result = MeshHttpResponse(
        status_code=200, media_type="audio/mpeg", body_base64="cmVtb3Rl"
    )

    @peer.meshed
    async def create_speech(body: SpeechRequest) -> MeshHttpResponse:
        """Return the peer's audio for the delegated speech input.

        :param body: Original model and speech prompt.
        :returns: The peer's encoded audio.
        """
        assert body.input == "Hello"
        return peer_result

    async def send(request: MeshMsg, *, via: str) -> MeshMsg:
        """Dispatch a mocked connection's requests to a real peer router.

        :param request: Capability query or tool invocation from the local node.
        :param via: ID of the peer receiving the request.
        :returns: The peer's reply envelope.
        """
        assert via == peer.get_greeting().node_id
        reply = await peer.hande_message(request)
        assert isinstance(reply, MeshMsg)
        return reply

    connection = AsyncMock(spec=BaseConnection, is_connected=True)
    connection.send.side_effect = send
    assert node.register_connection(peer.get_greeting(), connection)

    monkeypatch.setattr(audio.pipeline, "_runtime", object())
    monkeypatch.setattr(
        audio,
        "infer",
        AsyncMock(
            return_value=AudioResult(
                data=b"local",
                media_type="audio/mpeg",
                sample_rate=24000,
                channels=1,
                duration_seconds=1.0,
                usage=usage,
            )
        ),
    )
    (tool_id,) = discover_tool_ids(node)
    request = MeshMsgDo(
        meta=MeshMsgMeta(
            version=0,
            node_from=MeshRouter().get_greeting().node_id,
            node_to=node.get_greeting().node_id,
            hops=[],
        ),
        payload=MeshMsgDo.Payload(
            id=tool_id,
            input=[
                SpeechRequest(
                    model=audio._model.id, input="Hello", voice="alloy"
                ).model_dump_json()
            ],
        ),
    )

    local = asyncio.run(node.hande_message(request))
    assert isinstance(local, MeshMsgDoAck)
    assert local.payload.error is None
    assert local.payload.outputs == [local_result.model_dump_json()]
    connection.send.assert_not_awaited()

    monkeypatch.setattr(audio.pipeline, "_runtime", None)
    remote = asyncio.run(node.hande_message(request))
    assert isinstance(remote, MeshMsgDoAck)
    assert remote.payload.error is None
    assert remote.payload.outputs == [peer_result.model_dump_json()]
    assert [call.args[0].msg for call in connection.send.await_args_list] == [
        "can",
        "do",
    ]
