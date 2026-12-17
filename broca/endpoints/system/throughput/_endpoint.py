"""Read rolling throughput for Broca's configured inference pipelines."""

from typing import Annotated

from fastapi import Query

from ....inference import MODELS, get_pipeline
from ....system.throughput import ThroughputHistory
from .._threading import run_in_worker_thread
from ._request import ThroughputRequest
from ._response import ThroughputResponse
from ._router import throughput_router, throughput_tool_group


@throughput_router.get("")
@throughput_tool_group.meshed
@run_in_worker_thread
def get_throughput(
    _request: Annotated[ThroughputRequest, Query()],
) -> ThroughputResponse:
    """Read throughput for the server process without loading model weights.

    :param _request: Parameterless query for throughput histories.
    :returns: The latest completed seconds for each tracked catalog pipeline.
    """
    histories: list[ThroughputHistory] = []
    for model in MODELS:
        history = get_pipeline(model).throughput_history()
        if history is not None:
            histories.append(history)
    return ThroughputResponse(data=histories)
