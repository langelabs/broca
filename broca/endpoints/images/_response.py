"""Response for the OpenAI-compatible image generation endpoint."""

from typing import Literal

from pydantic import BaseModel, NonNegativeInt

from ...inference._usage import MediaUsage


class GeneratedImage(BaseModel):
    """Carry an encoded image or a URL to the generated asset."""

    b64_json: str | None = None
    url: str | None = None
    revised_prompt: str | None = None


class ImageInputTokenDetails(BaseModel):
    """Break down image-generation input tokens by modality."""

    text_tokens: NonNegativeInt
    image_tokens: NonNegativeInt


class ImageUsage(MediaUsage):
    """Report token usage for image generation when available."""

    input_tokens_details: ImageInputTokenDetails | None = None

    @classmethod
    def from_generation(cls, usage: MediaUsage | None) -> "ImageUsage | None":
        """Describe usage for generation conditioned on text alone.

        :param usage: Counts reported by the image inference backend.
        :returns: The response usage object, if counts were available.
        """
        if usage is None:
            return None
        return cls(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            input_tokens_details=ImageInputTokenDetails(
                text_tokens=usage.input_tokens, image_tokens=0
            ),
        )


class ImageGenerationResponse(BaseModel):
    """Return generated images and the output metadata."""

    created: NonNegativeInt
    data: list[GeneratedImage] | None = None
    background: Literal["transparent", "opaque"] | None = None
    output_format: Literal["png", "jpeg", "webp", "gif", "svg"] | None = None
    quality: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    size: str | None = None
    safety_identifier: str | None = None
    usage: ImageUsage | None = None
