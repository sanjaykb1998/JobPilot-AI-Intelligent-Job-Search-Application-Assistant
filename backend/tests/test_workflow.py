import asyncio

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from jobpilot.workflow import build_preparation_graph


def test_workflow_requires_approval_before_mock_submission():
    async def run():
        model = FakeListChatModel(responses=["Requirements", "Evidence-based match", "Tailored draft", "VERDICT: PASS"])
        graph = build_preparation_graph(lambda: model, InMemorySaver())
        config = {"configurable": {"thread_id": "test-thread"}}
        paused = await graph.ainvoke(
            {"resume_text": "Python developer", "job_description": "Python role",
             "job_title": "Engineer", "application_url": "https://example.com/apply"},
            config,
        )
        assert paused["__interrupt__"][0].value["draft"] == "Tailored draft"
        assert "outcome" not in paused
        completed = await graph.ainvoke(Command(resume={"approved": True, "draft": "Reviewed draft"}), config)
        assert completed["outcome"] == "mock_submitted"
        assert completed["draft"] == "Reviewed draft"

    asyncio.run(run())


def test_workflow_rejection_does_not_submit():
    async def run():
        model = FakeListChatModel(responses=["Requirements", "Match", "Draft", "VERDICT: PASS"])
        graph = build_preparation_graph(lambda: model, InMemorySaver())
        config = {"configurable": {"thread_id": "test-reject"}}
        await graph.ainvoke(
            {"resume_text": "Python", "job_description": "Python",
             "job_title": "Engineer", "application_url": "https://example.com/apply"}, config,
        )
        completed = await graph.ainvoke(Command(resume={"approved": False}), config)
        assert completed["outcome"] == "rejected"

    asyncio.run(run())


START = {"resume_text": "Python developer", "job_description": "Python role",
         "job_title": "Engineer", "application_url": "https://example.com/apply"}


def test_reviewer_sends_unsupported_draft_back_for_one_revision():
    async def run():
        model = FakeListChatModel(responses=[
            "Requirements", "Match", "Draft claiming Kubernetes",
            "VERDICT: REVISE\nKubernetes is not in the resume", "Corrected draft", "**Verdict: PASS**",
        ])
        graph = build_preparation_graph(lambda: model, InMemorySaver())
        paused = await graph.ainvoke(START, {"configurable": {"thread_id": "revise"}})
        assert paused["__interrupt__"][0].value["draft"] == "Corrected draft"
        assert paused["draft_count"] == 2
        assert paused["review_verdict"] == "pass"

    asyncio.run(run())


def test_revision_loop_stops_and_keeps_reviewer_warning_for_human():
    async def run():
        model = FakeListChatModel(responses=[
            "Requirements", "Match", "Draft 1", "VERDICT: REVISE\nissue", "Draft 2", "VERDICT: REVISE\nstill wrong",
        ])
        graph = build_preparation_graph(lambda: model, InMemorySaver())
        paused = await graph.ainvoke(START, {"configurable": {"thread_id": "capped"}})
        assert paused["__interrupt__"][0].value["draft"] == "Draft 2"
        assert paused["review_verdict"] == "revise"
        assert paused["review"].endswith("still wrong")

    asyncio.run(run())


def test_review_without_verdict_goes_to_human_as_unclear():
    async def run():
        model = FakeListChatModel(responses=["Requirements", "Match", "Draft", "Looks fine to me"])
        graph = build_preparation_graph(lambda: model, InMemorySaver())
        paused = await graph.ainvoke(START, {"configurable": {"thread_id": "unclear"}})
        assert paused["review_verdict"] == "unclear"
        assert paused["draft_count"] == 1

    asyncio.run(run())

class RateLimitedModel:
    """Refuses the first `failures` calls the way Groq does, then answers from `responses`."""

    def __init__(self, failures: int, responses: list[str]):
        self.failures = failures
        self.responses = iter(responses)

    async def ainvoke(self, messages):
        import httpx
        from groq import RateLimitError
        from langchain_core.messages import AIMessage
        if self.failures:
            self.failures -= 1
            response = httpx.Response(429, headers={"retry-after": "1.2"},
                                      request=httpx.Request("POST", "https://api.groq.com"))
            raise RateLimitError("Rate limit reached", response=response, body=None)
        return AIMessage(content=next(self.responses))


def test_agents_wait_and_retry_when_model_rate_limit_is_hit(monkeypatch):
    from jobpilot import workflow
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(workflow.asyncio, "sleep", fake_sleep)

    async def run():
        model = RateLimitedModel(2, ["Requirements", "Match", "Draft", "VERDICT: PASS"])
        graph = build_preparation_graph(lambda: model, InMemorySaver())
        paused = await graph.ainvoke(START, {"configurable": {"thread_id": "limited"}})
        assert paused["__interrupt__"][0].value["draft"] == "Draft"

    asyncio.run(run())
    assert waits == [2.2, 2.2]


def test_persistent_rate_limit_stops_after_bounded_retries(monkeypatch):
    import pytest
    from groq import RateLimitError
    from jobpilot import workflow
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(workflow.asyncio, "sleep", fake_sleep)

    async def run():
        graph = build_preparation_graph(lambda: RateLimitedModel(100, []), InMemorySaver())
        with pytest.raises(RateLimitError):
            await graph.ainvoke(START, {"configurable": {"thread_id": "blocked"}})

    asyncio.run(run())
    assert len(waits) == workflow.RATE_LIMIT_ATTEMPTS - 1
