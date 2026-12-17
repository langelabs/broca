"""Response for the inference throughput endpoint."""

from pydantic import BaseModel

from ....system.throughput import ThroughputHistory


class ThroughputResponse(BaseModel):
    """Return histories for the server process's tracked pipelines."""

    data: list[ThroughputHistory]
