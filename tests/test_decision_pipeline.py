"""Exercise decision token accounting without loading model weights."""

import asyncio

import pytest
from pydantic import JsonValue
from torch import tensor
from torch.nn import Identity, Sequential

from broca.inference.decision import DecisionPipeline
from broca.inference.decision.types import DecisionRequest, NoulDecision


class Runtime(Sequential):
    """Expose the decision module and its collated masks like the Bekko runtime."""

    def predict(
        self, _request: dict[str, JsonValue], **_options: JsonValue
    ) -> dict[str, dict[str, float]]:
        """Score two candidates with a shared prefix and differently padded rows.

        :param _request: Native decision request.
        :param _options: Bekko runtime options.
        :returns: The native predicate result.
        """
        self[0](
            {
                "prefix_mask": tensor([[True, True, False]]),
                "doc_mask": tensor([[True, True, False], [True, True, True]]),
            }
        )
        return {"decision": {"probability_yes": 0.8}}


def test_decision_usage_counts_shared_prefix_once_and_excludes_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report only the unpadded tokens from the shared prefix and candidates."""
    pipeline = DecisionPipeline()
    monkeypatch.setattr(pipeline, "_runtime", Runtime(Identity()))
    request = DecisionRequest(
        state="The sunflower is thriving.",
        decision=NoulDecision(
            instructions="Is it growing?",
            yes_description="It is growing.",
            no_description="It is not growing.",
        ),
    )

    result = asyncio.run(pipeline.infer(request))

    assert result.input_tokens == 7
    assert type(result).model_validate(result.model_dump()).input_tokens is None
