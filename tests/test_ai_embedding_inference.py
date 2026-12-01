"""Check request batching at the EmbeddingGemma pipeline boundary."""

import asyncio
from collections.abc import Callable, Sequence
from unittest.mock import Mock

import pytest

from broca.inference._pipelines import llama_pipeline
from broca.inference.embedding import _pipeline as embedding_pipeline
from broca.inference.embedding._model import _model
from broca.inference.embedding._pipeline import EmbeddingPipeline
from broca.inference.embedding.types import (
    AudioEmbeddingInput,
    EmbeddingOptions,
    EmbeddingResult,
    ImageEmbeddingInput,
    MediaEmbeddingInput,
)


def test_concurrent_requests_share_embedding_batches_and_keep_their_settings(
    monkeypatch: pytest.MonkeyPatch, throughput_clock: Callable[[float], None]
) -> None:
    """Format and flatten mixed inputs, then restore request order and dimensions.

    :param monkeypatch: Install a lightweight runtime at the native model boundary.
    :param throughput_clock: Advance from text embedding to the media batch.
    """
    pipeline = EmbeddingPipeline(_model)
    prompts = {
        "title: none | text: First document": [3.0, 4.0] + [0.0] * 766,
        "title: none | text: Second document": [5.0] + [0.0] * 767,
        "task: search result | query: Third input": [0.0, 9.0] + [0.0] * 766,
        "title: none | text: Fourth input": [4.0] + [0.0] * 767,
    }
    runtime = Mock()

    def embed_texts(
        texts: list[str], *, truncate: bool, return_count: bool
    ) -> tuple[list[list[float]], int]:
        """Return deterministic vectors and the runtime's aggregate token count.

        :param texts: Formatted text inputs.
        :param truncate: Whether to truncate inputs to fit the batch.
        :param return_count: Whether the caller requested aggregate token usage.
        :returns: The requested vectors and aggregate token usage.
        """
        assert not truncate
        assert return_count
        return [prompts[text] for text in texts], 4 * len(texts)

    runtime.embed.side_effect = embed_texts
    runtime.tokenize.return_value = [1, 2, 3, 4]
    monkeypatch.setattr(pipeline, "_runtime", runtime)
    image = ImageEmbeddingInput(data=b"image")
    audio = AudioEmbeddingInput(data=b"audio")

    def embed_media(
        _runtime: object,
        inputs: Sequence[MediaEmbeddingInput],
        *,
        record_tokens: Callable[[int], None],
    ) -> list[list[float]]:
        """Simulate a media batch completing in the second after text embeddings.

        :param _runtime: Placeholder native runtime.
        :param inputs: The media inputs ordered across callers.
        :param record_tokens: The sink for completed media batch work.
        :returns: Deterministic vectors in media input order.
        """
        assert list(inputs) == [image, audio]
        throughput_clock(1)
        record_tokens(25)
        return [[0.0, 2.0] + [0.0] * 766, [2.0] + [0.0] * 767]

    monkeypatch.setattr(embedding_pipeline, "embed_media", embed_media)

    async def collect() -> list[EmbeddingResult]:
        """Submit calls with different task prefixes and output settings.

        :returns: Results in public call order.
        """
        return await asyncio.gather(
            pipeline.infer(["First document", image, "Second document"]),
            pipeline.infer(
                inputs=[audio, "Third input"],
                options=EmbeddingOptions(
                    task="search_query", dimensions=128, normalize=False
                ),
            ),
            pipeline.infer(["Fourth input"]),
        )

    first, second, third = asyncio.run(collect())
    throughput_clock(1)
    history = pipeline.throughput_history()
    assert history is not None
    assert history.unit == "tokens_per_second"
    assert [sample.value for sample in history.samples] == [16, 25]

    runtime.embed.assert_called_once_with(
        list(prompts), truncate=False, return_count=True
    )
    runtime.tokenize.assert_called_once_with(b"title: none | text: Fourth input")
    assert third.prompt_tokens == 4
    assert first == EmbeddingResult(
        vectors=[
            [0.6, 0.8] + [0.0] * 766,
            [0.0, 1.0] + [0.0] * 766,
            [1.0] + [0.0] * 767,
        ],
        dimensions=768,
        normalized=True,
    )
    assert second == EmbeddingResult(
        vectors=[[2.0] + [0.0] * 127, [0.0, 9.0] + [0.0] * 126],
        dimensions=128,
        normalized=False,
    )


@pytest.mark.parametrize(
    ("logical", "physical", "expected"), [(256, 128, 128), (300, 300, 256)]
)
def test_embedding_runtime_limits_text_batches_to_native_microbatch_size(
    monkeypatch: pytest.MonkeyPatch, logical: int, physical: int, expected: int
) -> None:
    """Keep complete non-causal sequences within the native physical batch.

    :param monkeypatch: Simulate a runtime with a smaller physical batch limit.
    :param logical: Requested logical batch size.
    :param physical: Requested physical batch size.
    :param expected: Allowed token budget for the native batch.
    """

    class Runtime:
        """Expose the logical batch size consumed by the binding's embed method."""

        def __init__(self, *, n_batch: int, **_: object) -> None:
            """Record the binding's initial logical batch size.

            :param n_batch: Model's configured logical batch size.
            :param _: Remaining model arguments.
            """
            self.n_batch = n_batch

        def close(self) -> None:
            """Close the placeholder runtime."""

    monkeypatch.setattr(llama_pipeline, "Llama", Runtime)
    monkeypatch.setattr(
        llama_pipeline, "llama_max_parallel_sequences", Mock(return_value=256)
    )
    pipeline = EmbeddingPipeline(
        _model.model_copy(
            update={
                "clip": None,
                "batch_size": logical,
                "physical_batch_size": physical,
            }
        )
    )

    assert pipeline.load()
    try:
        assert pipeline.runtime.n_batch == expected
    finally:
        pipeline.unload()
