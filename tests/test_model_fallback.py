"""Switching models when one runs out of tokens, at the start of a run or midway."""
from unittest.mock import MagicMock, patch

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.graph import llm as llm_mod
from app.graph.model_fallback import (
    FallbackLLM,
    LLMUnavailableError,
    classify_failure,
    log_model_switches,
    parse_wait_seconds,
    shrink_messages,
)

TPM = (
    "Rate limit reached for model `m` in organization `org_secret` on tokens per minute (TPM): "
    "Limit 8000, Used 7904, Requested 1640. Please try again in 11.58s."
)
TPD = (
    "Rate limit reached for model `m` in organization `org_secret` on tokens per day (TPD): "
    "Limit 200000, Used 199000, Requested 4000. Please try again in 2h3m20s."
)
TOO_LARGE = (
    "Request too large for model `m` in organization `org_secret` on tokens per minute (TPM): "
    "Limit 8000, Requested 10030, please reduce your message size and try again."
)


def api_error(status, message, code="rate_limit_exceeded", headers=None):
    response = httpx.Response(
        status, headers=headers, request=httpx.Request("POST", "https://api.groq.com/x")
    )
    kind = {
        400: groq.BadRequestError,
        401: groq.AuthenticationError,
        404: groq.NotFoundError,
        429: groq.RateLimitError,
        503: groq.InternalServerError,
    }.get(status, groq.APIStatusError)
    body = {"error": {"message": message, "code": code}}
    return kind(f"Error code: {status} - {body}", response=response, body=body)


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class Client:
    """Replays a script of replies and errors; the last item repeats."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []

    def invoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if callable(item) and not isinstance(item, Exception):
            item = item(messages)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, AIMessage) else AIMessage(content=item)


def build(*clients, **options):
    clock = Clock()
    names = ["main", "second", "third"]
    llm = FallbackLLM(list(zip(names, clients)), clock=clock, sleep=clock.sleep, **options)
    return llm, clock


def test_switches_at_once_when_first_model_is_out_of_tokens():
    main, second = Client(api_error(429, TPM)), Client("from second")
    llm, clock = build(main, second)
    assert llm.invoke("hi").content == "from second"
    assert clock.slept == []


def test_limit_hit_midway_moves_only_the_later_calls():
    main, second = Client("step 1", api_error(429, TPM)), Client("step 2")
    llm, _ = build(main, second)
    assert [llm.invoke("a").content, llm.invoke("b").content] == ["step 1", "step 2"]


def test_exhausted_model_is_skipped_then_preferred_again():
    main, second = Client(api_error(429, TPM), "main is back"), Client("second")
    llm, clock = build(main, second)
    llm.invoke("a")
    llm.invoke("b")
    assert len(main.calls) == 1  # not asked again while cooling down
    clock.now += 12
    assert llm.invoke("c").content == "main is back"


def test_daily_limit_blocks_for_hours():
    main, second = Client(api_error(429, TPD), "later"), Client("second")
    llm, clock = build(main, second)
    llm.invoke("a")
    clock.now += 3600
    assert llm.invoke("b").content == "second"
    clock.now += 3 * 3600
    assert llm.invoke("c").content == "later"


@pytest.mark.parametrize(
    "error",
    [
        api_error(413, TOO_LARGE),
        api_error(404, "The model `m` does not exist", "model_not_found"),
        api_error(400, "The model `m` has been decommissioned", "model_decommissioned"),
        api_error(503, "over capacity", "over_capacity"),
        groq.APITimeoutError(httpx.Request("POST", "https://api.groq.com/x")),
    ],
)
def test_other_model_failures_switch_too(error):
    llm, _ = build(Client(error), Client("second"))
    assert llm.invoke("hi").content == "second"


def test_third_model_is_used_when_two_are_spent():
    llm, _ = build(Client(api_error(429, TPM)), Client(api_error(429, TPD)), Client("third"))
    assert llm.invoke("hi").content == "third"


def test_bad_api_key_is_reported_not_retried():
    second = Client("second")
    llm, _ = build(Client(api_error(401, "Invalid API Key", "invalid_api_key")), second)
    with pytest.raises(groq.AuthenticationError):
        llm.invoke("hi")
    assert second.calls == []


def test_code_errors_are_not_mistaken_for_limits():
    llm, _ = build(Client(ValueError("bug")), Client("second"))
    with pytest.raises(ValueError):
        llm.invoke("hi")


def test_prompt_too_large_for_every_model_is_shortened():
    def picky(messages):
        size = sum(len(m.content) for m in messages)
        return api_error(413, TOO_LARGE) if size > 20000 else "fits now"

    llm, clock = build(Client(picky), Client(picky))
    prompt = [SystemMessage(content="RULES"), HumanMessage(content="QUERY " + "e" * 30000 + " END")]
    assert llm.invoke(prompt).content == "fits now"
    sent = llm._models[0].client.calls[-1][0]
    assert sent[0].content == "RULES"
    assert sent[1].content.startswith("QUERY ") and sent[1].content.endswith(" END")
    assert clock.slept == []
    assert len(prompt[1].content) > 30000  # the caller's messages are untouched


def test_hopeless_prompt_gives_up():
    llm, _ = build(Client(api_error(413, TOO_LARGE)), Client(api_error(413, TOO_LARGE)))
    with pytest.raises(LLMUnavailableError):
        llm.invoke("x" * 50000)


def test_waits_for_the_first_model_to_free_up_when_all_are_spent():
    llm, clock = build(Client(api_error(429, TPM), "recovered"), Client(api_error(429, TPD)))
    assert llm.invoke("hi").content == "recovered"
    assert sum(clock.slept) == pytest.approx(11.83, abs=0.1)


def test_does_not_wait_past_the_limit_and_says_when_to_retry():
    llm, clock = build(Client(api_error(429, TPD)), Client(api_error(429, TPD)))
    with pytest.raises(LLMUnavailableError) as error:
        llm.invoke("hi")
    assert clock.slept == []
    assert "tokens-per-day limit reached" in str(error.value) and "2.1 hours" in str(error.value)
    assert "org_secret" not in str(error.value)


def test_allow_wait_false_fails_fast():
    llm, clock = build(Client(api_error(429, TPM)), max_wait=75)
    with pytest.raises(LLMUnavailableError):
        llm.invoke("hi", allow_wait=False)
    assert clock.slept == []


def test_outage_stops_after_the_configured_retries():
    down = Client(api_error(503, "over capacity", "over_capacity"))
    llm, _ = build(down, max_retries=2)
    with pytest.raises(LLMUnavailableError):
        llm.invoke("hi")
    assert len(down.calls) == 3


def test_thinking_is_removed_from_replies():
    llm, _ = build(Client("<think>hmm ## Not the report</think>\n\n## Report"))
    assert llm.invoke("hi").content == "## Report"


@pytest.mark.parametrize(
    "text, seconds",
    [("try again in 36.5s", 36.5), ("try again in 1m26.4s", 86.4), ("try again in 2h3m20s", 7400),
     ("try again in 250ms", 0.25), ("no hint", None)],
)
def test_parse_wait(text, seconds):
    assert parse_wait_seconds(text) == (pytest.approx(seconds) if seconds else None)


def test_retry_after_header_is_used():
    failure = classify_failure(api_error(429, "slow down", headers={"retry-after": "42"}))
    assert failure.cooldown == 42


def test_switch_is_written_to_the_agent_log():
    llm, _ = build(Client(api_error(429, TPM)), Client("second"))

    @log_model_switches
    def node(state):
        llm.invoke("a")
        llm.invoke("b")
        return {"agent_log": ["done"]}

    log = node({})["agent_log"]
    assert log == ["LLM switched to second (main: tokens-per-minute limit reached)", "done"]


def test_shrink_messages_keeps_short_ones():
    out = shrink_messages([SystemMessage(content="s" * 500), HumanMessage(content="h" * 9000)], 3000)
    assert out[0].content == "s" * 500
    assert sum(len(m.content) for m in out) <= 3000


# --- app/graph/llm.py on top of the fallback ---


def test_get_llm_orders_models_and_disables_sdk_retries():
    llm_mod.get_llm.cache_clear()
    try:
        with patch.object(llm_mod.settings, "llm_model", "a"), \
             patch.object(llm_mod.settings, "llm_fallback_models", " b, a ,,c"), \
             patch.object(llm_mod.settings, "groq_api_key", "test"):
            llm = llm_mod.get_llm()
        assert llm.model_names == ["a", "b", "c"]
        assert all(model.client.max_retries == 0 for model in llm._models)
    finally:
        llm_mod.get_llm.cache_clear()


def cut_off(text):
    return AIMessage(content=text, response_metadata={"finish_reason": "length"})


def test_cut_off_report_is_finished_by_another_model():
    main = Client(cut_off("## Summary\nfirst half "), api_error(429, TPM))
    llm, _ = build(main, Client("second half."))
    text = llm_mod.invoke_complete(llm, [HumanMessage(content="write")])
    assert text == "## Summary\nfirst half second half."


def test_full_size_prompt_still_leaves_room_to_continue():
    # 4000 reply tokens on top of a full prompt used up the request limit, so
    # the continuation was skipped and the report ended mid-sentence.
    long_reply = "## Executive Summary\n" + "word " * 3000 + "\n## Analysis\n" + "word " * 500
    client = Client(cut_off(long_reply), "the end.")
    llm, _ = build(client)
    with patch.object(llm_mod.settings, "llm_request_token_limit", 8000):
        prompt = [HumanMessage(content="x" * (llm_mod.prompt_char_budget() or 0))]
        text = llm_mod.invoke_complete(llm, prompt)
    assert text.endswith("the end.")
    messages, options = client.calls[1]
    assert llm_mod.estimate_tokens(messages) + options["max_tokens"] <= 8000
    assert "Executive Summary; Analysis" in messages[1].content


def test_partial_report_survives_when_no_model_can_continue():
    llm, _ = build(Client(cut_off("most of it"), api_error(429, TPD)))
    assert llm_mod.invoke_complete(llm, [HumanMessage(content="w")]) == "most of it"


# --- What the user gets when every model is spent ---


def make_state(**extra):
    return {
        "query": "Compare RAG and fine-tuning", "summaries": [], "search_results": [],
        "rag_results": [], "dataset_outputs": [], "code_outputs": [], "error_log": [], **extra,
    }


def test_summary_is_returned_when_only_the_last_step_fails():
    from app.graph.agents import synthesiser

    llm, _ = build(Client(api_error(429, TPD)))
    state = make_state(summaries=["RAG retrieves; fine-tuning trains."], search_results=[{"title": "t", "url": "u"}])
    with patch.object(synthesiser, "get_llm", return_value=llm):
        result = synthesiser.synthesiser_node(state)
    assert "RAG retrieves; fine-tuning trains." in result["final_report"]
    assert "2.1 hours" in result["final_report"]
    assert "org_secret" not in result["final_report"]


def test_failed_summary_is_not_presented_as_findings():
    from app.graph.agents import synthesiser

    llm, _ = build(Client(api_error(429, TPD)))
    with patch.object(synthesiser, "get_llm", return_value=llm):
        result = synthesiser.synthesiser_node(make_state(summaries=["Summary failed: x"]))
    assert "Summary failed" not in result["final_report"]


def test_supervisor_reports_the_real_reason():
    from app.graph.agents import supervisor

    llm, _ = build(Client(api_error(429, TPD)))
    with patch.object(supervisor, "get_llm", return_value=llm):
        result = supervisor.supervisor_node(make_state())
    assert "tokens-per-day limit" in result["error_log"][0]
    assert "RetryError" not in result["error_log"][0]


def test_unrelated_placeholder_is_not_passed_off_as_the_dataset(tmp_path):
    from app.graph.agents import dataset_manager

    with patch("app.tools.dataset_registry.settings.dataset_root_dir", str(tmp_path)), \
         patch.object(dataset_manager, "get_llm"), \
         patch.object(dataset_manager, "dataset_pipeline", side_effect=LLMUnavailableError("spent")):
        result = dataset_manager.run_dataset_manager_request(
            "Create a dataset of monthly rainfall for 6 Indian cities"
        )
    assert result["dataset_outputs"][0]["status"] == "error"
    assert "spent" in result["error_log"][0]
    assert not list(tmp_path.rglob("*.csv"))


def test_placeholder_is_labelled_and_not_reused(tmp_path):
    from app.graph.agents import dataset_manager

    request = "Create a stock price dataset for testing"
    rows = {"status": "success", "data": [{"Date": "2026-01-01", "Close": 1.0}], "columns": ["Date", "Close"], "rows": 1}
    with patch("app.tools.dataset_registry.settings.dataset_root_dir", str(tmp_path)), \
         patch.object(dataset_manager, "get_llm"), \
         patch.object(dataset_manager, "dataset_pipeline", side_effect=[LLMUnavailableError("spent"), rows]):
        first = dataset_manager.run_dataset_manager_request(request)["dataset_outputs"][0]
        second = dataset_manager.run_dataset_manager_request(request)["dataset_outputs"][0]
    assert "placeholder" in first["note"]
    assert second["status"] == "created" and second["path"] != first["path"]


def test_placeholder_dates_are_valid():
    import pandas as pd
    from app.graph.agents.dataset_manager import _build_fallback_dataset_spec

    spec = _build_fallback_dataset_spec("stock prices")
    pd.to_datetime([row[0] for row in spec["rows"]], format="%Y-%m-%d")
