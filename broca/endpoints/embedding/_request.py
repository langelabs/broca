"""Request for the OpenAI-compatible embeddings endpoint."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt

from ...inference.embedding.types import EmbeddingTask

EmbeddingText = Annotated[str, Field(min_length=1)]
EmbeddingTokens = Annotated[list[NonNegativeInt], Field(min_length=1)]


class EmbeddingRequest(BaseModel):
    """Select a model and one input or a batch to embed."""

    model: str = Field(min_length=1)
    input: (
        EmbeddingText
        | Annotated[list[EmbeddingText], Field(min_length=1, max_length=2048)]
        | EmbeddingTokens
        | Annotated[list[EmbeddingTokens], Field(min_length=1, max_length=2048)]
    )
    task: EmbeddingTask = Field(
        default="document",
        description="Text task for every input. Use preformatted to send exact text without a prefix.",
    )
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: PositiveInt | None = None
    user: str | None = None
