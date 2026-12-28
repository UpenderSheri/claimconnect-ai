"""Usage totals, cost estimates, the metrics API and the dashboard."""

import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest

from app.api import metrics_api
from app.metrics import collector, pricing
from app.metrics.collector import ConversationMetrics, MetricsStore
from app.metrics.pricing import load_pricing
from app.realtime_config import MODEL
from app.workflows import session_service
from test_realtime_and_restart import needs_node, run_page

USAGE = {
    "total_tokens": 1150,
    "input_tokens": 1000,
    "output_tokens": 150,
    "input_token_details": {
        "text_tokens": 600,
        "audio_tokens": 400,
        "image_tokens": 0,
        "cached_tokens": 500,
        "cached_tokens_details": {
            "text_tokens": 300, "audio_tokens": 200, "image_tokens": 0,
        },
    },
    "output_token_details": {"text_tokens": 50, "audio_tokens": 100},
}
# Worked by hand from the published prices, in millionths of a dollar:
# input 300 x 4 + 200 x 32 = 7600; cached 500 x 0.40 = 200;
# output 50 x 24 + 100 x 64 = 7600.
USAGE_COST = "0.015400"


class Time:
    now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def time():
    return Time()


@pytest.fixture
def metrics(time):
    return ConversationMetrics(MODEL, load_pricing(MODEL), time)


def changed(**paths):
    """USAGE with fields replaced, or removed when the value is None."""
    usage = deepcopy(USAGE)
    for path, value in paths.items():
        *parents, name = path.split("__")
        target = usage
        for parent in parents:
            target = target[parent]
        if value is None:
            del target[name]
        else:
            target[name] = value
    return usage


# Aggregation ---------------------------------------------------

def test_usage_is_added_across_responses(metrics):
    metrics.response_finished("a", "completed", USAGE)
    metrics.response_finished("b", "completed", USAGE)
    result = metrics.snapshot()
    assert result["responses"]["completed"] == 2
    assert result["tokens"] == {
        "input": 2000, "input_text": 1200, "input_audio": 800,
        "cached": 1000, "cached_text": 600, "cached_audio": 400,
        "output": 300, "output_text": 100, "output_audio": 200,
        "total": 2300,
    }
    assert result["cost"]["amount"] == "0.030800"


def test_repeated_events_count_once(metrics):
    for _ in range(3):
        metrics.response_started("a")
        metrics.response_finished("a", "completed", USAGE)
        metrics.tool_started("t")
        metrics.tool_finished("t", True, claim_created=True)
    metrics.response_finished("a", "cancelled", changed(input_tokens=9))
    metrics.tool_finished("t", False)

    result = metrics.snapshot()

    assert result["responses"]["completed"] == 1
    assert result["responses"]["interrupted"] == 0
    assert result["tokens"]["total"] == 1150
    assert result["function_calls"] == {
        "total": 1, "succeeded": 1, "failed": 0, "unfinished": 0,
    }


def test_repeat_can_supply_missing_usage(metrics):
    metrics.response_finished("a", "completed", None)
    metrics.response_finished("a", "completed", USAGE)
    result = metrics.snapshot()
    assert result["responses"]["completed"] == 1
    assert result["cost"]["amount"] == USAGE_COST


def test_function_calls_and_claim_creation(metrics):
    metrics.tool_started("a")
    metrics.tool_finished("a", True)
    metrics.tool_started("b")
    metrics.tool_finished("b", False, claim_created=True)
    metrics.tool_started("c")
    result = metrics.snapshot()
    assert result["function_calls"] == {
        "total": 3, "succeeded": 1, "failed": 1, "unfinished": 1,
    }
    assert result["claim_created"] is False
    metrics.tool_finished("c", True, claim_created=True)
    assert metrics.snapshot()["claim_created"] is True


def test_duration_stops_when_the_call_ends(metrics, time):
    time.now += 65.25
    assert metrics.snapshot()["duration_seconds"] == 65.2
    metrics.end()
    time.now += 500
    metrics.end()
    assert metrics.snapshot()["duration_seconds"] == 65.2


# Cached tokens -------------------------------------------------

def test_cached_tokens_are_part_of_input(metrics):
    metrics.response_finished("a", "completed", USAGE)
    result = metrics.snapshot()
    assert result["tokens"]["input"] == 1000
    assert result["cost"]["breakdown"] == {
        "input": "0.007600",
        "cached_input": "0.000200",
        "output": "0.007600",
    }


def test_no_cached_tokens_needs_no_breakdown(metrics):
    usage = changed(input_token_details__cached_tokens=0)
    del usage["input_token_details"]["cached_tokens_details"]
    metrics.response_finished("a", "completed", usage)
    # 600 x 4 + 400 x 32 + 7600 for output.
    assert metrics.snapshot()["cost"]["amount"] == "0.022800"


def test_cached_total_without_breakdown_is_shown_but_not_priced(metrics):
    metrics.response_finished(
        "a", "completed",
        changed(input_token_details__cached_tokens_details=None),
    )
    result = metrics.snapshot()
    assert result["tokens"]["cached"] == 500
    assert result["tokens"]["cached_text"] is None
    assert result["cost"]["status"] == "unavailable"


# Missing or invalid usage --------------------------------------

@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        "text",
        [],
        changed(input_tokens=None),
        changed(output_tokens=None),
        changed(input_token_details=None),
        changed(output_token_details=None),
        changed(input_token_details__audio_tokens=None),
        changed(input_token_details__cached_tokens=None),
        changed(input_token_details="x"),
        changed(input_tokens=-1),
        changed(input_tokens=True),
        changed(input_tokens="1000"),
        changed(input_token_details__cached_tokens=9999),
        changed(
            input_token_details__cached_tokens=700,
            input_token_details__cached_tokens_details__audio_tokens=400,
            input_token_details__audio_tokens=300,
            input_token_details__text_tokens=700,
        ),
    ],
)
def test_unclear_usage_is_never_priced(metrics, usage):
    metrics.response_finished("good", "completed", USAGE)
    metrics.response_finished("bad", "completed", usage)
    result = metrics.snapshot()
    assert result["responses"]["completed"] == 2
    assert result["responses"]["incomplete_usage"] == 1
    assert result["cost"] == {
        "status": "unavailable",
        "reason": "Usage details are missing for 1 response(s).",
    }
    assert result["tokens"]["total"] >= 1150


def test_unreported_counts_are_unknown_not_zero(metrics):
    metrics.response_finished("a", "completed", None)
    assert set(metrics.snapshot()["tokens"].values()) == {None}


def test_zero_is_inferred_only_when_the_total_proves_it(metrics):
    usage = changed(
        input_token_details__image_tokens=None,
        input_token_details__cached_tokens_details__image_tokens=None,
    )
    metrics.response_finished("a", "completed", usage)
    assert metrics.snapshot()["cost"]["amount"] == USAGE_COST


# Interrupted and incomplete calls ------------------------------

def test_interrupted_response_with_usage_is_counted(metrics):
    metrics.response_finished("a", "cancelled", USAGE)
    result = metrics.snapshot()
    assert result["responses"]["completed"] == 0
    assert result["responses"]["interrupted"] == 1
    assert result["tokens"]["total"] == 1150
    assert result["cost"]["amount"] == USAGE_COST


def test_interrupted_response_without_usage_stops_the_estimate(metrics):
    metrics.response_finished("a", "completed", USAGE)
    metrics.response_finished("b", "cancelled", None)
    result = metrics.snapshot()
    assert result["tokens"]["total"] == 1150
    assert result["cost"]["status"] == "unavailable"


def test_failed_responses_are_not_completed(metrics):
    metrics.response_finished("a", "failed", USAGE)
    metrics.response_finished("b", "incomplete", USAGE)
    assert metrics.snapshot()["responses"]["completed"] == 0
    assert metrics.snapshot()["responses"]["other"] == 2


def test_call_ending_during_a_response_has_no_final_estimate(metrics):
    metrics.response_finished("a", "completed", USAGE)
    metrics.response_started("b")
    assert metrics.snapshot()["cost"]["status"] == "estimated"  # so far
    metrics.end()
    result = metrics.snapshot()
    assert result["responses"]["unfinished"] == 1
    assert "ended before 1 response" in result["cost"]["reason"]


def test_call_without_responses_has_no_cost(metrics):
    metrics.end()
    assert metrics.snapshot()["cost"]["status"] == "unavailable"


# Pricing -------------------------------------------------------

def test_prices_match_the_verified_openai_page():
    """Checked on 2026-12-23. Update with pricing.json, never alone."""
    price = load_pricing("gpt-realtime-2.1")
    assert price.verified_on == "2026-12-23"
    assert price.source.startswith("https://developers.openai.com/")
    assert price.rates == {
        "input": {
            "text": Decimal(4), "audio": Decimal(32), "image": Decimal(5),
        },
        "cached_input": {
            "text": Decimal("0.4"),
            "audio": Decimal("0.4"),
            "image": Decimal("0.5"),
        },
        "output": {"text": Decimal(24), "audio": Decimal(64)},
    }


def test_unknown_model_has_no_price(time):
    assert load_pricing("some-other-model") is None
    metrics = ConversationMetrics("some-other-model", None, time)
    metrics.response_finished("a", "completed", USAGE)
    assert metrics.snapshot()["tokens"]["total"] == 1150
    assert metrics.snapshot()["cost"] == {
        "status": "unavailable",
        "reason": "No verified price for this model.",
    }


def test_price_file_can_be_replaced(monkeypatch, tmp_path, time):
    data = json.loads(pricing.DEFAULT_FILE.read_text())
    rates = data["models"][MODEL]["per_million_tokens"]
    rates["output"]["audio"] = "164.00"  # 100 tokens at 100 more
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(data))
    monkeypatch.setenv("CLAIMCONNECT_PRICING_FILE", str(path))

    metrics = ConversationMetrics(MODEL, load_pricing(MODEL), time)
    metrics.response_finished("a", "completed", USAGE)
    assert metrics.snapshot()["cost"]["amount"] == "0.025400"


@pytest.mark.parametrize("rate", ["-1", "NaN", "free", 4.0, None])
def test_invalid_price_means_no_price(monkeypatch, tmp_path, rate):
    data = json.loads(pricing.DEFAULT_FILE.read_text())
    data["models"][MODEL]["per_million_tokens"]["input"]["audio"] = rate
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(data))
    monkeypatch.setenv("CLAIMCONNECT_PRICING_FILE", str(path))
    assert load_pricing(MODEL) is None


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"models": []}'])
def test_broken_price_file_means_no_price(monkeypatch, tmp_path, content):
    path = tmp_path / "prices.json"
    path.write_text(content)
    monkeypatch.setenv("CLAIMCONNECT_PRICING_FILE", str(path))
    assert load_pricing(MODEL) is None


# Limits and separation -----------------------------------------

def test_memory_is_limited(monkeypatch, time):
    store = MetricsStore(limit=2)
    for key in "abc":
        store.start(key, lambda: ConversationMetrics(MODEL, None, time))
    assert store.get("a") is None and store.get("c")

    monkeypatch.setattr(collector, "MAX_ITEMS", 1)
    metrics = store.get("c")
    metrics.response_finished("1", "completed", USAGE)
    metrics.response_finished("2", "completed", USAGE)
    assert metrics.snapshot()["responses"]["completed"] == 1


def test_metrics_and_workflow_do_not_import_each_other():
    app = Path(collector.__file__).parents[1]
    for path in (app / "metrics").glob("*.py"):
        for name in ("fastapi", "app.business", "app.tools", "app.workflows"):
            assert name not in path.read_text()
    for folder in ("business", "tools", "workflows"):
        for path in (app / folder).glob("*.py"):
            assert "app.metrics" not in path.read_text()


# API -----------------------------------------------------------

@pytest.fixture
def post(client, caller):
    def send(*events, session=caller.session_id):
        return client.post(
            "/metrics/events",
            headers={"X-Workflow-Session": session},
            json={"events": list(events)},
        )

    return send


STARTED = {"type": "started"}


def finished(response_id="a", **changes):
    return {
        "type": "response_finished", "response_id": response_id,
        "status": "completed", "usage": USAGE, **changes,
    }


def test_api_reports_a_conversation(post, caller):
    before = caller.state()
    response = post(
        STARTED,
        {"type": "response_started", "response_id": "a"},
        finished(),
        {"type": "tool_started", "call_id": "t"},
        {"type": "tool_finished", "call_id": "t", "success": True},
    )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["cost"]["amount"] == USAGE_COST
    assert post(finished()).json()["tokens"]["total"] == 1150
    assert post({"type": "ended"}).json()["ended"] is True
    assert caller.state() == before


def test_new_conversation_starts_at_zero(post, new_caller):
    post(STARTED, finished())
    second = post(STARTED, session=new_caller().session_id).json()
    assert second["responses"]["completed"] == 0
    assert second["tokens"]["total"] is None
    # Resending "started" does not reset a running conversation.
    assert post(STARTED).json()["responses"]["completed"] == 1


def test_api_needs_a_real_started_session(post):
    assert post(finished()).status_code == 404
    assert post(STARTED, session="unknown").status_code == 404


@pytest.mark.parametrize(
    "event",
    [
        {"type": "transcript", "text": "x"},
        {**STARTED, "transcript": "x"},
        finished(transcript="x"),
        finished(status="done"),
        finished(response_id=""),
        finished(response_id="x" * 201),
        finished(usage="x"),
    ],
)
def test_api_rejects_unexpected_events(post, event):
    assert post(STARTED, event).status_code == 422


def test_nothing_private_is_kept_or_logged(post, caller, caplog):
    caplog.set_level("DEBUG")
    reply = post(
        STARTED, finished(usage={**USAGE, "transcript": "PRIVATE-TEXT"})
    )
    kept = repr([
        (key, vars(value)) for key, value in metrics_api.store._items.items()
    ])
    for text in (reply.text, kept, caplog.text):
        assert "PRIVATE-TEXT" not in text
        assert caller.session_id not in text


def test_metrics_never_reach_the_model(intake):
    replies = json.dumps(
        [intake.to_review(), intake.summary(), intake.caller.state()]
    )
    for word in ("tokens", "cost", "duration"):
        assert word not in replies


def test_metrics_failure_does_not_affect_the_workflow(
    client, intake, monkeypatch
):
    monkeypatch.setattr(metrics_api, "store", None)
    assert intake.file_claim()["claim_outcome"] == "new_claim_created"
    assert session_service.get_session(intake.caller.session_id)[
        "claim_number"
    ]


# Dashboard -----------------------------------------------------

DASHBOARD = """
const posted = [];
let refuse = 0;
const workflowFetch = globalThis.fetch;
globalThis.fetch = async (url, options) => {
    if (url !== "/metrics/events") return workflowFetch(url, options);
    if (refuse) return { ok: false, status: refuse };
    posted.push(...JSON.parse(options.body).events);
    return { ok: true, status: 200, json: async () => SNAPSHOT };
};
const settle = () => new Promise(r => setTimeout(r, 5));
const tiles = () => Object.fromEntries(elements.metrics.children.slice(-9)
    .map(t => [t.children[0].textContent,
               [t.children[1].textContent, t.children[2].textContent]]));
const startMetrics = () => {
    call = make();
    call.metrics = createMetrics("w");
};
""".replace("\n", "\n    ")


def page(body, snapshot=None):
    if snapshot is None:
        metrics = ConversationMetrics(MODEL, load_pricing(MODEL), Time())
        metrics.response_finished("a", "completed", USAGE)
        metrics.tool_finished("t", True, claim_created=True)
        snapshot = metrics.snapshot()
    data = f"const SNAPSHOT = {json.dumps(snapshot)};\n"
    return run_page(data + DASHBOARD + body)


@needs_node
def test_page_reports_usage_without_private_content():
    out = page(f"""
    startMetrics(); created("a");
    event("response.done", {{ response: {{ id: "a", status: "completed",
        output: [{{ type: "message",
                   content: [{{ transcript: "PRIVATE-TEXT" }}] }}],
        usage: {{ ...{json.dumps(USAGE)}, note: "PRIVATE-TEXT" }} }} }});
    event("response.done", {{ response: {{ id: "b", status: "cancelled",
        output: [] }} }});
    await tool("c", "submit_claim", CREATED,
        {{ arguments: {{ customer_response: "no" }} }});
    await tool("d", "submit_claim",
        {{ ...CREATED, claim_outcome: "new_claim_created" }});
    await settle();
    out.posted = posted;
    out.toModel = JSON.stringify(sent);
    """)
    posted = out["posted"]
    assert posted[0] == STARTED
    assert posted[1] == {"type": "response_started", "response_id": "a"}
    assert posted[2] == finished()
    assert posted[3] == finished("b", status="cancelled", usage=None)
    assert "PRIVATE-TEXT" not in json.dumps(posted)
    assert "CLM-1" not in json.dumps(posted)
    assert "tokens" not in out["toModel"]
    for item in posted:
        metrics_api.EventBatch(events=[item])


@needs_node
@pytest.mark.parametrize(
    ("result", "created"),
    [
        ({"success": True, "claim_outcome": "new_claim_created"}, True),
        ({"success": True, "claim_outcome": "existing_duplicate_claim"},
         False),
        ({"success": True, "claim_outcome": "existing_claim_status"}, False),
        ({"success": False, "code": "claim_not_found"}, False),
    ],
)
def test_page_reports_function_results(result, created):
    out = page(f"""
    startMetrics();
    await tool("a", "get_claim_status", {json.dumps(result)});
    await settle(); out.posted = posted.slice(-2);
    """)
    call_id = out["posted"][0]["call_id"]
    assert out["posted"] == [
        {"type": "tool_started", "call_id": call_id},
        {"type": "tool_finished", "call_id": call_id,
         "success": result["success"], "claim_created": created},
    ]


@needs_node
def test_held_submission_is_not_a_function_call():
    out = page("""
    startMetrics(); await submit("a"); await settle();
    out.types = posted.map(e => e.type);
    """)
    assert "tool_started" not in out["types"]


@needs_node
def test_dashboard_shows_and_keeps_final_metrics():
    out = page("""
    clock = 0; startMetrics(); await settle();
    clock = 65000; endCall(); await settle();
    clock = 900000; showMetrics(shownMetrics);
    out.tiles = tiles(); out.last = posted.at(-1);
    out.headline = elements.metricHeadline.textContent;
    out.footnote = elements.metricFootnote.textContent;
    shownMetrics = null; showMetrics(null); out.reset = tiles();
    """)
    assert out["last"] == {"type": "ended"}
    assert out["tiles"] == {
        "LLM responses": ["1", "completed"],
        "Python function calls": ["1", "1 succeeded · 0 failed"],
        "Call duration": ["1:05", "minutes:seconds"],
        "New claim created": ["Yes", ""],
        "Input tokens": ["1,000", "600 text · 400 audio"],
        "Cached input tokens": [
            "500", "300 text · 200 audio · 50% of input",
        ],
        "Output tokens": ["150", "50 text · 100 audio"],
        "Total tokens": ["1,150", "input + output"],
        "Estimated OpenAI cost": ["$0.0154", "estimate, not a bill"],
    }
    assert "est. $0.0154" in out["headline"]
    assert "not an OpenAI bill" in out["footnote"]
    assert out["reset"]["Total tokens"][0] == "—"
    assert out["reset"]["Call duration"][0] == "—"


@needs_node
def test_dashboard_shows_no_cost_when_unavailable():
    metrics = ConversationMetrics(MODEL, load_pricing(MODEL), Time())
    metrics.response_finished("a", "completed", None)
    out = page(
        """
    startMetrics(); await settle(); out.tiles = tiles();
    out.headline = elements.metricHeadline.textContent;
    out.footnote = elements.metricFootnote.textContent;
    """,
        metrics.snapshot(),
    )
    assert out["tiles"]["Estimated OpenAI cost"] == [
        "Not available", "Usage details are missing for 1 response(s).",
    ]
    assert out["tiles"]["Total tokens"][0] == "—"
    assert "$" not in out["headline"]
    assert "may be low" in out["footnote"]


@needs_node
def test_late_metrics_from_an_old_call_are_not_shown():
    out = page("""
    startMetrics(); await settle(); const old = call.metrics;
    endCall(); shownMetrics = null; showMetrics(null);
    showMetrics(old); out.tiles = tiles();
    """)
    assert out["tiles"]["Total tokens"][0] == "—"


@needs_node
def test_metrics_outage_keeps_the_call_working():
    out = page("""
    refuse = 500; startMetrics(); await settle();
    out.result = (await tool("a", "record_accident_details",
        { success: true, stage: "accident_details" })).success;
    await settle(); out.footnote = elements.metricFootnote.textContent;
    refuse = 0; event("response.created", { response: { id: "b" } });
    await settle(); out.types = posted.map(e => e.type);

    refuse = 422; created("bad"); await settle();
    refuse = 0; created("good"); await settle();
    out.last = posted.at(-1).response_id;
    """)
    assert out["result"] is True
    assert "could not be saved" in out["footnote"]
    assert out["types"] == [
        "started", "response_finished", "tool_started", "tool_finished",
        "response_started",
    ]
    assert out["last"] == "good"


@needs_node
def test_page_does_not_call_a_duplicate_a_new_claim():
    out = run_page("""
    call = make(); call.claimRecorded = true;
    await tool("a", "submit_claim",
        { ...CREATED, claim_outcome: "existing_duplicate_claim" });
    out.title = elements.claimTitle.textContent;
    out.stage = workflowPanel.textContent;
    await tool("b", "get_claim_status", { success: true,
        stage: "claim_status", claim_outcome: "existing_claim_status",
        claims: [{ claim_number: "CLM-2", claim_status: "in_progress",
                   status_statement: "x" }] });
    out.lookup = elements.claimTitle.textContent;
    out.number = elements.claimNumber.textContent;
    out.details = elements.claimDetails.children.slice(-2)
        .map(e => e.textContent);
    """)
    assert out == {
        "title": "Existing claim found. No new claim was created.",
        "stage": "Workflow: existing claim found",
        "lookup": "Existing claim status",
        "number": "CLM-2",
        "details": ["claim status", "in progress"],
    }


# Vision API metrics and dashboard integration ------------------

VISION_USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 200,
    "total_tokens": 1200,
    "prompt_tokens_details": {"cached_tokens": 200, "audio_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 0, "audio_tokens": 0},
}
# Worked by hand from gpt-6-luna published rates (input $0.10/1M, cached $0.01/1M,
# output $0.50/1M): uncached 800 x 0.10 + cached 200 x 0.01 + output 200 x 0.50
# = 80 + 2 + 100 = 182 millionths = $0.000182.
VISION_USAGE_COST = "0.000182"


def test_vision_prices_match_verified_openai_page():
    """Checked on 2026-12-27. Update with pricing.json, never alone."""
    price = load_pricing("gpt-6-luna")
    assert price is not None
    assert price.verified_on == "2026-12-27"
    assert price.source.startswith("https://developers.openai.com/")
    assert price.rates == {
        "input": {
            "text": Decimal("0.10"),
            "audio": Decimal("0.10"),
            "image": Decimal("0.10"),
        },
        "cached_input": {
            "text": Decimal("0.01"),
            "audio": Decimal("0.01"),
            "image": Decimal("0.01"),
        },
        "output": {"text": Decimal("0.50"), "audio": Decimal("0.50")},
    }


def test_vision_usage_combines_with_realtime_tokens_and_cost(metrics):
    vision_price = load_pricing("gpt-6-luna")
    metrics.response_finished("r1", "completed", USAGE)
    metrics.vision_finished("v1", "gpt-6-luna", "completed", VISION_USAGE, vision_price)
    # Duplicate call_id must not double-count.
    metrics.vision_finished("v1", "gpt-6-luna", "completed", VISION_USAGE, vision_price)

    snap = metrics.snapshot()
    assert snap["vision"]["calls"] == 1
    assert snap["vision"]["completed"] == 1
    assert snap["vision"]["failed"] == 0
    assert snap["vision"]["model"] == "gpt-6-luna"
    assert snap["vision"]["tokens"] == {
        "input": 1000,
        "cached": 200,
        "output": 200,
        "total": 1200,
    }
    assert snap["vision"]["cost"]["status"] == "estimated"
    assert snap["vision"]["cost"]["amount"] == VISION_USAGE_COST

    # Combined conversation totals include both Realtime and Vision.
    assert snap["tokens"]["input"] == 2000
    assert snap["tokens"]["cached"] == 700
    assert snap["tokens"]["output"] == 350
    assert snap["tokens"]["total"] == 2350
    # 0.015400 + 0.000182 = 0.015582
    assert snap["cost"]["status"] == "estimated"
    assert snap["cost"]["amount"] == "0.015582"
    assert snap["cost"]["breakdown"]["vision"] == VISION_USAGE_COST


def test_vision_missing_price_or_usage_marks_cost_unavailable(metrics):
    metrics.response_finished("r1", "completed", USAGE)
    metrics.vision_finished("v1", "unknown-vision-model", "completed", VISION_USAGE, None)
    snap = metrics.snapshot()
    assert snap["vision"]["cost"]["status"] == "unavailable"
    assert snap["cost"]["status"] == "unavailable"
    assert "unknown-vision-model" in snap["cost"]["reason"]

    m2 = ConversationMetrics(MODEL, load_pricing(MODEL), Time())
    m2.response_finished("r1", "completed", USAGE)
    m2.vision_finished("v2", "gpt-6-luna", "failed", None, load_pricing("gpt-6-luna"))
    snap2 = m2.snapshot()
    assert snap2["vision"]["incomplete_usage"] == 1
    assert snap2["cost"]["status"] == "unavailable"
    assert "Vision call(s)" in snap2["cost"]["reason"]


@needs_node
def test_dashboard_displays_vision_tokens_and_combined_cost():
    m = ConversationMetrics(MODEL, load_pricing(MODEL), Time())
    m.response_finished("a", "completed", USAGE)
    m.vision_finished(
        "v1", "gpt-6-luna", "completed", VISION_USAGE, load_pricing("gpt-6-luna")
    )
    m.tool_finished("t", True, claim_created=True)
    snap = m.snapshot()

    out = page(
        """
    startMetrics(); await settle();
    out.allTiles = Object.fromEntries(elements.metrics.children
        .map(t => [t.children[0].textContent,
                   [t.children[1].textContent, t.children[2].textContent]]));
    out.headline = elements.metricHeadline.textContent;
    out.footnote = elements.metricFootnote.textContent;
    """,
        snap,
    )
    assert out["allTiles"]["Vision photo analysis"][0] == "1 photo"
    assert "1,200 tokens" in out["allTiles"]["Vision photo analysis"][1]
    assert "gpt-6-luna" in out["allTiles"]["Vision photo analysis"][1]
    assert out["allTiles"]["Total tokens"] == [
        "2,350",
        "input + output (incl. 1,200 vision)",
    ]
    assert out["allTiles"]["Estimated OpenAI cost"] == [
        "$0.0156",
        "estimate incl. Vision, not a bill",
    ]
    assert "1 vision" in out["headline"]
    assert "Vision token counts are recorded on the server" in out["footnote"]
