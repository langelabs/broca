"""Load Bark models and their speaker preset processor with Transformers."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from transformers import BarkModel, BarkProcessor

from .__base import BasePipeline, Input, Result


class BarkSpeechModel(BarkModel):
    """Track the number of acoustic codes decoded into the speech output."""

    output_tokens: int = 0

    def codec_decode(
        self, fine_output: torch.Tensor, output_lengths: torch.Tensor | None = None
    ) -> torch.Tensor | list[torch.Tensor]:
        """Decode the generated audio codes and record the unpadded code count.

        :param fine_output: Acoustic codes shaped as batch, codebooks, and frames.
        :param output_lengths: Optional unpadded frame counts per batch entry.
        :returns: The decoded waveform or a list of unpadded waveforms.
        """
        audio = super().codec_decode(fine_output, output_lengths)
        self.output_tokens = (
            fine_output.numel()
            if output_lengths is None
            else fine_output.shape[1] * int(output_lengths.sum().item())
        )
        return audio


@dataclass(frozen=True, slots=True)
class BarkRuntime:
    """Hold the speech generator and processor for one loaded Bark model."""

    model: BarkSpeechModel
    processor: BarkProcessor


class BarkPipeline(BasePipeline[BarkRuntime, Input, Result]):
    """Load Bark from a local snapshot on the selected inference device."""

    @contextmanager
    def _open_runtime(self) -> Generator[BarkRuntime, None, None]:
        """Load Bark weights and speaker presets from local model assets.

        :returns: The model and processor for the lifetime of the loaded pipeline.
        """
        config = self.model
        path = str(config.local_path)
        device = self.get_device()
        dtype = self.get_dtype(config.dtype, torch.float32)
        processor = BarkProcessor.from_pretrained(path, local_files_only=True)
        model = BarkSpeechModel.from_pretrained(
            path,
            dtype=dtype,
            local_files_only=True,
            use_safetensors=config.model_format == "safetensors",
        )
        # Bark passes a new-token limit for each coarse sliding window.
        coarse = getattr(model.generation_config, "coarse_acoustics_config", None)
        if isinstance(coarse, dict) and coarse.get("max_length") is not None:
            coarse["max_length"] = None

        semantic = getattr(model.generation_config, "semantic_config", None)
        if isinstance(semantic, dict) and semantic.get("max_new_tokens") is not None:
            semantic["max_length"] = None

        yield BarkRuntime(model=model.eval().to(device), processor=processor)
