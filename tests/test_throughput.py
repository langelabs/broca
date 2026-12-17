"""Exercise the bounded inference throughput history."""

import asyncio
from collections.abc import Callable
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from broca.inference.images import _pipeline as images
from broca.inference.video import VideoPipeline
from broca.inference.video._types import VideoOptions
from broca.server import app
from broca.system.throughput import ThroughputSample, ThroughputTracker


def diffusion_runtime(result: object, *, positional_mask: bool = False) -> Mock:
    """Supply media after simulating prompt and negative-prompt encoding.

    :param result: Output from the stubbed diffusion model.
    :param positional_mask: Use the Wan encoder calling convention.
    :returns: The runtime stub with an instrumentable text encoder.
    """
    encoder = torch.nn.Module()
    encoder.forward = Mock()

    def generate(**_options: object) -> object:
        """Pass padded prompts through the text encoder before returning the media."""
        prompt_mask = torch.tensor([[1, 1, 1, 0]])
        if positional_mask:
            encoder(torch.tensor([[1, 2, 3, 0]]), prompt_mask)
            encoder(torch.tensor([[0, 0, 0, 0]]), torch.tensor([[1, 0, 0, 0]]))
        else:
            encoder(attention_mask=prompt_mask)
        return result

    return Mock(side_effect=generate, text_encoder=encoder)


def test_throughput_history_closes_seconds_and_fills_idle_gaps(
    throughput_clock: Callable[[float], None],
) -> None:
    """Sum work within each second and expose only completed buckets.

    :param throughput_clock: Advance the tracker's clock deterministically.
    """
    tracker = ThroughputTracker(model_id="example/model", unit="tokens_per_second")
    tracker.record(3)
    throughput_clock(0.5)
    tracker.record(7)
    assert tracker.snapshot().samples == []

    throughput_clock(2.5)
    tracker.record(4)
    throughput_clock(1)
    history = tracker.snapshot()
    assert history.model_id == "example/model"
    assert history.unit == "tokens_per_second"
    assert history.samples == [
        ThroughputSample(second_started_at=1_800_000_000 + second, value=value)
        for second, value in enumerate([10, 0, 0, 4])
    ]


def test_throughput_history_evicts_old_samples_after_a_long_idle_period(
    throughput_clock: Callable[[float], None],
) -> None:
    """Keep the latest 300 consecutive seconds, even after a long gap.

    :param throughput_clock: Advance the monotonic clock across a long idle period.
    """
    tracker = ThroughputTracker(model_id="example/model", unit="images_per_second")
    tracker.record(1)
    throughput_clock(10_000)
    tracker.record(2)
    throughput_clock(1)

    history = tracker.snapshot()
    assert [sample.second_started_at for sample in history.samples] == list(
        range(1_800_009_701, 1_800_010_001)
    )
    assert [sample.value for sample in history.samples] == [0] * 299 + [2]
    history.samples.clear()
    assert len(tracker.snapshot().samples) == 300


def test_system_throughput_reads_the_shared_image_pipeline(
    monkeypatch: pytest.MonkeyPatch, throughput_clock: Callable[[float], None]
) -> None:
    """Publish completed images through the API across runtime unloads.

    :param monkeypatch: Replace the server's image pipeline with a fresh instance.
    :param throughput_clock: Close the second containing the final image.
    """
    pipeline = images.ImagePipeline()
    monkeypatch.setattr(images, "pipeline", pipeline)
    runtime = diffusion_runtime([Image.new("RGB", (16, 16))])
    monkeypatch.setattr(pipeline, "_runtime", runtime)
    image = asyncio.run(pipeline.infer("A teapot"))
    assert image.usage is not None
    assert image.usage.total_tokens == 3
    assert pipeline.unload()
    throughput_clock(1)

    with TestClient(app) as client:
        response = client.get("/system/throughput")

    assert response.status_code == 200
    histories = {history["model_id"]: history for history in response.json()["data"]}
    assert len(histories) == 5
    assert histories[pipeline.model.id] == {
        "model_id": pipeline.model.id,
        "unit": "images_per_second",
        "samples": [{"second_started_at": 1_800_000_000, "value": 1}],
    }


@pytest.mark.parametrize("use_reference", [False, True])
def test_video_throughput_counts_playback_seconds(
    monkeypatch: pytest.MonkeyPatch,
    throughput_clock: Callable[[float], None],
    use_reference: bool,
) -> None:
    """Count the actual encoded frame count divided by the playback rate.

    :param monkeypatch: Supply a fixed sequence of video frames at the model boundary.
    :param throughput_clock: Close the second containing the encoded video.
    :param use_reference: Condition the video on a reference image.
    """
    pipeline = VideoPipeline()
    frames = [Image.new("RGB", (16, 16)) for _ in range(5)]
    runtime = diffusion_runtime(SimpleNamespace(frames=[frames]), positional_mask=True)
    runtime.vae_scale_factor_spatial = 8
    runtime.transformer.config.patch_size = (1, 2, 2)
    monkeypatch.setattr(pipeline, "_runtime", runtime)
    reference = BytesIO()
    if use_reference:
        frames[0].save(reference, format="PNG")
        monkeypatch.setattr(pipeline, "_image_runtime", runtime)
    video = asyncio.run(
        pipeline.infer(
            "A teapot",
            image=reference.getvalue() if use_reference else None,
            options=VideoOptions(width=16, height=16, fps=4),
        )
    )
    assert video.usage is not None
    assert video.usage.total_tokens == 3
    throughput_clock(1)

    history = pipeline.throughput_history()
    assert history is not None
    assert history.unit == "seconds_output_per_second"
    assert [sample.value for sample in history.samples] == [1.25]
