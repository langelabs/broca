"""Typed snapshots of pipeline work in completed one-second buckets."""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt

HISTORY_SECONDS: Final = 300
ThroughputUnit = Literal[
    "tokens_per_second", "images_per_second", "seconds_output_per_second"
]


class ThroughputSample(BaseModel):
    """Record how much work passed through a pipeline during one second."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    second_started_at: NonNegativeInt = Field(
        description="Bucket start as Unix seconds."
    )
    value: NonNegativeFloat


class ThroughputHistory(BaseModel):
    """Return the recent throughput of one inference pipeline instance."""

    model_id: str
    unit: ThroughputUnit
    samples: list[ThroughputSample] = Field(
        max_length=HISTORY_SECONDS,
        description="Completed seconds in chronological order.",
    )
