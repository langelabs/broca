"""Register HTTP endpoints as tools with Mesh-compatible response types."""

from base64 import b64encode
from collections.abc import Awaitable, Callable
from functools import wraps
from inspect import signature
from types import UnionType
from typing import TypeVar, Union, get_args, get_origin, get_type_hints

from fastapi import Response
from fastapi.responses import StreamingResponse
from mesh.tool_group import MeshToolGroup
from pydantic import BaseModel, Field

from ..inference._usage import MediaUsage
from ._usage import USAGE_HEADER

Endpoint = TypeVar("Endpoint", bound=Callable[..., Awaitable[object]])
_supports_tool_options = "enabled" in signature(MeshToolGroup.meshed).parameters


class MeshHttpResponse(BaseModel):
    """Represent a buffered HTTP response in a single Mesh result."""

    status_code: int
    media_type: str | None
    body_base64: str
    usage: MediaUsage | None = Field(
        default=None, exclude_if=lambda usage: usage is None
    )


def meshed_endpoint(
    group: MeshToolGroup,
    *,
    enabled: bool | Callable[[], bool] = True,
    distributed: bool = False,
) -> Callable[[Endpoint], Endpoint]:
    """Register the endpoint through a Mesh-compatible callable when needed.

    :param group: Tool group that owns the endpoint registration.
    :param enabled: Whether the tool can be advertised and invoked locally.
    :param distributed: Whether a peer can handle calls when the tool is unavailable.
    :returns: The decorator, preserving the original FastAPI endpoint signature.
    """
    if not _supports_tool_options:
        return group.meshed

    register = group.meshed(enabled=enabled, distributed=distributed)

    def decorate(endpoint: Endpoint) -> Endpoint:
        """Register a wire representation under the original tool ID.

        :param endpoint: Async HTTP endpoint to register.
        :returns: The original endpoint for FastAPI.
        """
        hints = get_type_hints(endpoint, include_extras=True)
        result_type = hints["return"]
        result_types = (
            get_args(result_type)
            if get_origin(result_type) in (Union, UnionType)
            else (result_type,)
        )
        model_types = tuple(
            result
            for result in result_types
            if not (isinstance(result, type) and issubclass(result, Response))
        )
        if model_types == result_types:
            return register(endpoint)

        @wraps(endpoint)
        async def invoke(*args: object, **kwargs: object) -> object:
            """Encode a buffered response for the Mesh invocation reply.

            :param args: Positional arguments passed by Mesh.
            :param kwargs: Keyword arguments passed by Mesh.
            :returns: The native result or a serialized HTTP response model.
            :raises ValueError: If the endpoint returns a streaming response.
            """
            result = await endpoint(*args, **kwargs)
            if isinstance(result, StreamingResponse):
                raise ValueError("Mesh tools require a buffered response.")
            if isinstance(result, Response):
                usage = result.headers.get(USAGE_HEADER)
                return MeshHttpResponse(
                    status_code=result.status_code,
                    media_type=result.headers.get("content-type"),
                    body_base64=b64encode(result.body).decode("ascii"),
                    usage=MediaUsage.model_validate_json(usage) if usage else None,
                )
            return result

        hints["return"] = Union[(*model_types, MeshHttpResponse)]
        invoke.__annotations__ = hints
        register(invoke)
        return endpoint

    return decorate
