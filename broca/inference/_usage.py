"""Token accounting for media inference."""

from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import BaseModel, NonNegativeInt, computed_field
from torch import Tensor
from torch.nn import Module


class MediaUsage(BaseModel):
    """Report text prompt tokens and discrete media output tokens."""

    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt

    @computed_field
    @property
    def total_tokens(self) -> int:
        """Return the sum of input and output tokens."""
        return self.input_tokens + self.output_tokens


@contextmanager
def count_prompt_tokens(encoder: Module) -> Iterator[list[Tensor]]:
    """Capture the unpadded positive prompt length from a diffusion text encoder.

    :param encoder: The text encoder used for positive and optional negative prompts.
    :yields: A list populated with the positive prompt's token count during inference.
    :raises RuntimeError: If generation did not encode a text prompt.
    """
    counts: list[Tensor] = []

    def record(
        _module: Module, args: tuple[Tensor, ...], kwargs: dict[str, Tensor]
    ) -> None:
        """Read the first encoder call's attention mask.

        :param _module: The text encoder being called.
        :param args: Positional inputs, including the mask for Wan.
        :param kwargs: Keyword inputs, including the mask for FLUX.
        """
        if not counts:
            mask = kwargs["attention_mask"] if "attention_mask" in kwargs else args[1]
            counts.append(mask.sum())

    with encoder.register_forward_pre_hook(record, with_kwargs=True):
        yield counts
    if not counts:
        raise RuntimeError("The diffusion backend did not encode a text prompt.")
