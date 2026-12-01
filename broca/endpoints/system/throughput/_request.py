"""Request for the inference throughput endpoint."""

from pydantic import BaseModel


class ThroughputRequest(BaseModel):
    """Read throughput without request parameters."""
