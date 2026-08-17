"""Tests for the evaluator callback handler."""

from __future__ import annotations

import unittest.mock
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from langsmith import Client, RunEvaluator
from langsmith.evaluation.evaluator import EvaluationResult, EvaluationResults

from langchain_core.outputs import LLMResult
from langchain_core.tracers.evaluation import EvaluatorCallbackHandler

if TYPE_CHECKING:
    from langsmith.schemas import Example
    from langsmith.schemas import Run as LangSmithRun


class _FakeEvaluator(RunEvaluator):
    """Evaluator that returns a canned response."""

    def __init__(self, response: EvaluationResult | EvaluationResults) -> None:
        self.response = response

    def evaluate_run(
        self,
        run: LangSmithRun,  # noqa: ARG002
        example: Example | None = None,  # noqa: ARG002
        evaluator_run_id: uuid.UUID | None = None,  # noqa: ARG002
    ) -> EvaluationResult | EvaluationResults:
        return self.response


def _trace_run(response: EvaluationResult | EvaluationResults) -> Any:
    """Trace a trivial LLM run through the handler and return the mock client."""
    client = unittest.mock.MagicMock(spec=Client)
    client.tracing_queue = None
    # `max_concurrency=0` evaluates inline, so there are no futures to wait on.
    handler = EvaluatorCallbackHandler(
        evaluators=[_FakeEvaluator(response)], client=client, max_concurrency=0
    )
    run_id = uuid.uuid4()
    handler.on_llm_start({"name": "example"}, ["foo"], run_id=run_id)
    handler.on_llm_end(LLMResult(generations=[[]], llm_output={}), run_id=run_id)
    return client


@pytest.mark.parametrize(
    "feedback_config",
    [
        {"type": "continuous", "min": 0, "max": 1},
        {"type": "freeform"},
        # Keys outside of `FeedbackConfig` are accepted by the result model, so they
        # must be forwarded rather than dropped.
        {"threshold": 1.0},
        None,
    ],
)
def test_feedback_config_is_forwarded(feedback_config: dict[str, Any] | None) -> None:
    """`EvaluationResult.feedback_config` should reach `create_feedback`."""
    result = EvaluationResult(
        key="sentiment", value="positive", feedback_config=feedback_config
    )

    client = _trace_run(result)

    client.create_feedback.assert_called_once()
    forwarded = client.create_feedback.call_args.kwargs["feedback_config"]
    # Compare against the model's own value: `langsmith` is free to normalize the
    # input, but nothing may be lost between the result and the feedback call.
    assert forwarded == result.feedback_config


def test_feedback_config_is_forwarded_for_each_result() -> None:
    """Each result in an `EvaluationResults` carries its own config."""
    results: EvaluationResults = {
        "results": [
            EvaluationResult(
                key="sentiment",
                score=1,
                feedback_config={"type": "continuous", "min": 0, "max": 1},
            ),
            EvaluationResult(key="tone", value="formal"),
        ]
    }

    client = _trace_run(results)

    forwarded = {
        call.args[1]: call.kwargs["feedback_config"]
        for call in client.create_feedback.call_args_list
    }
    assert forwarded == {
        "sentiment": {"type": "continuous", "min": 0.0, "max": 1.0},
        "tone": None,
    }
