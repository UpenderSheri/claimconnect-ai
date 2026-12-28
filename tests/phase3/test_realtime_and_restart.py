"""Realtime configuration, startup, restart and the read-back check."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from app.main import build_instructions
from app.workflows.claim_workflow import build_claim_workflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAGE = PROJECT_ROOT / "app" / "static" / "index.html"


def test_instructions_include_the_local_date(fixed_clock, monkeypatch):
    assert "Today is Monday, 2026-06-15 in the America/Chicago" in (
        build_instructions()
    )
    fixed_clock.advance(hours=14)
    monkeypatch.setenv("CLAIMCONNECT_TIMEZONE", "UTC")
    assert "Tuesday, 2026-06-16 in the UTC" in build_instructions()


def test_instructions_cover_the_required_rules():
    text = " ".join(build_instructions().split())
    assert "not yet connected" not in text
    for rule in (
        "Never say which detail was wrong",
        "is never explicit_yes",
        "Never speak the confirmation token",
        "covered, approved, denied or rejected",
    ):
        assert rule in text


def test_phase2_checkpoint_continues_in_the_new_graph(tmp_path):
    """Write state with the Phase 2 fields only, then load it."""

    class OldState(TypedDict, total=False):
        intent: str
        safety_status: str
        stage: str
        next_action: str
        message: str

    config = {"configurable": {"thread_id": "old"}}
    path = str(tmp_path / "old.sqlite3")

    with SqliteSaver.from_conn_string(path) as saver:
        old = StateGraph(OldState)
        old.add_node("safety_check", lambda s: {"stage": "safety_check"})
        old.add_edge(START, "safety_check")
        old.add_edge("safety_check", END)
        old.compile(checkpointer=saver).invoke(
            {"intent": "new_claim", "safety_status": "unknown"}, config
        )

    with SqliteSaver.from_conn_string(path) as saver:
        graph = build_claim_workflow(saver)
        assert graph.get_state(config).values["intent"] == "new_claim"
        state = graph.invoke({"safety_status": "safe"}, config)

    assert state["stage"] == "identity_verification"


RUN = """
import json, sys
from fastapi.testclient import TestClient
from app.main import app
from app.workflows.session_service import create_session
from app.tools.registry import execute_tool
steps = json.loads(sys.argv[2])
with TestClient(app):
    session = sys.argv[1] or create_session()["session_id"]
    print(json.dumps([session, [
        execute_tool(session, name, json.dumps(args)) for name, args in steps
    ]]))
"""


def run_process(tmp_path, session, steps):
    completed = subprocess.run(
        [sys.executable, "-c", RUN, session, json.dumps(steps)],
        cwd=PROJECT_ROOT,
        env={
            **os.environ,
            "CLAIMCONNECT_CHECKPOINT_DB": str(tmp_path / "c.sqlite3"),
            "CLAIMCONNECT_BUSINESS_DB": str(tmp_path / "b.sqlite3"),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_draft_and_claim_survive_restarts(tmp_path):
    session, replies = run_process(tmp_path, "", [
        ("update_claim_workflow",
         {"intent": "new_claim", "safety_status": "safe"}),
        ("verify_customer_identity",
         {"policy_number": "100001", "date_of_birth": "1985-04-12",
          "zip_code": "60601"}),
        ("select_insured_vehicle", {"vehicle_ref": "vehicle_1"}),
        ("record_accident_details", {
            "incident_date": "2026-01-02", "incident_time": "unknown",
            "location": "Oak Park Mall", "incident_type": "other",
            "description": "Scraped a wall.", "injuries_reported": False,
            "other_vehicle_involved": False, "vehicle_drivable": True}),
        ("get_claim_summary", {}),
    ])
    assert all(reply["success"] for reply in replies)
    submit = ("submit_claim", {
        "confirmation_token": replies[-1]["confirmation_token"],
        "customer_response": "explicit_yes",
    })

    _, (created,) = run_process(tmp_path, session, [submit])
    _, (retry,) = run_process(tmp_path, session, [submit])

    assert created["success"]
    assert retry["claim"] == created["claim"]


# The page has no JavaScript build, so its script is run in Node with a
# small fake browser. Skipped where Node is not installed.

FAKE_BROWSER = r"""
const element = () => ({
    textContent: "", className: "", hidden: false, style: {},
    classList: { add() {}, remove() {} }, children: [],
    addEventListener() {}, insertAdjacentElement() {}, setAttribute() {},
    appendChild(e) { this.children.push(e); },
    append(...e) { this.children.push(...e); }, pause() {}
});
const elements = {};
globalThis.document = {
    getElementById: id => (elements[id] ||= element()),
    createElement: element
};
globalThis.window = { addEventListener() {} };
const fetched = [], sent = [], bodies = [], logs = [];
console.info = (...parts) => logs.push(parts.join(" "));
let clock = 0;
Object.defineProperty(performance, "now", {
    value: () => clock,
    configurable: true,
    writable: true
});
let reply = {};
globalThis.fetch = async (url, options) => {
    const body = JSON.parse(options.body);
    fetched.push(body.tool_name);
    bodies.push(JSON.parse(body.arguments));
    return { ok: (reply.status || 200) < 400, status: reply.status || 200,
             json: async () => reply.body };
};
"""

HELPERS = r"""
const make = () => ({
    abort: new AbortController(), transcripts: new Map(),
    processedCalls: new Set(), customerSpeaking: false,
    activeResponseId: null, readback: createReadback(),
    claimRecorded: false, confirmationToken: null, workflowId: "w",
    dc: { readyState: "open", close() {}, send: m => sent.push(JSON.parse(m)) }
});
let n = 0;
const event = (type, extra = {}) => handleEvent(call, { type, ...extra });
const created = id => event("response.created", { response: { id } });
const sound = (state, id) =>
    event("output_audio_buffer." + state, { response_id: id });
const speak = () => {
    event("input_audio_buffer.speech_started");
    event("input_audio_buffer.speech_stopped");
};
// A finished response: what Sarah said, its length, and any tool call.
const QUESTION = "The accident was on Main Street. Should I submit it?";
const done = (id, said, seconds, call) =>
    event("response.done", { response: { id, status: "completed",
        usage: seconds === undefined ? undefined
            : { output_token_details: { audio_tokens: seconds * 20 } },
        output: [
            { type: "message", content: [{ transcript: said || "" }] },
            ...(call ? [call] : [])
        ] } });
const tool = async (id, name, body, options = {}) => {
    reply = { body, status: options.status };
    done(id, options.said, options.seconds, { type: "function_call",
        call_id: "c" + (++n), name,
        arguments: JSON.stringify(options.arguments || {}) });
    await new Promise(r => setTimeout(r, 5));
    const outputs = sent.filter(m => m.type === "conversation.item.create");
    return JSON.parse(outputs.at(-1).item.output);
};
const SUMMARY = { success: true, stage: "claim_review",
    summary: { location: "<b>x</b>" }, confirmation_token: "SECRET-1" };
const CREATED = { success: true, stage: "claim_created",
    claim: { claim_number: "CLM-1", claim_status: "submitted" } };
const summary = async (id = "s", body = SUMMARY) => {
    created(id);
    return tool(id, "get_claim_summary", body);
};
const begin = async () => { call = make(); clock = 0; await summary(); };
// Sarah reads the summary, which takes ten seconds, and asks.
const ask = (id, said = QUESTION) => {
    created(id); sound("started", id); done(id, said, 10);
};
const finish = id => { clock += 10000; sound("stopped", id); };
const submit = (id, answer = "explicit_yes", options = {}) =>
    tool(id, "submit_claim", CREATED,
        { ...options, arguments: { customer_response: answer } });
const outcome = async (...args) => {
    const result = await submit(...args);
    return result.success ? "created" : result.code;
};
const speaks = () => sent.filter(m => m.type === "response.create").length;
(async () => {
    const out = {};
"""


def run_page(body):
    script = re.search(r"<script>(.*)</script>", PAGE.read_text(), re.S)[1]
    completed = subprocess.run(
        ["node", "-e", FAKE_BROWSER + script + HELPERS + body
         + "\nconsole.log(JSON.stringify(out)); process.exit(0); })();"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


needs_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node is not installed"
)


# These call sequences were refused before the fix, although the customer
# had heard the question and answered it.

@needs_node
@pytest.mark.parametrize(
    "sequence",
    [
        pytest.param("""
            ask("a"); finish("a"); speak(); created("b");
            """, id="answer after playback"),
        pytest.param("""
            ask("a"); clock += 9500;
            event("input_audio_buffer.speech_started");
            sound("cleared", "a");
            event("input_audio_buffer.speech_stopped"); created("b");
            """, id="quick answer clears the last moment"),
        pytest.param("""
            ask("a"); clock += 14000;
            event("input_audio_buffer.speech_started");
            sound("cleared", "a");
            event("input_audio_buffer.speech_stopped"); created("b");
            """, id="stopped event is late and never arrives"),
        pytest.param("""
            created("a"); sound("started", "a"); done("a", QUESTION);
            event("input_audio_buffer.speech_started");
            sound("stopped", "a");
            event("input_audio_buffer.speech_stopped"); created("b");
            """, id="speech and stopped events cross"),
        pytest.param("""
            created("a"); sound("started", "a"); done("a", QUESTION);
            speak(); created("b"); sound("stopped", "a");
            """, id="stopped arrives after the next response begins"),
        pytest.param("""
            ask("a"); finish("a"); speak();
            created("x"); sound("started", "x");
            speak(); sound("cleared", "x"); created("b");
            """, id="yes, then please submit over the acknowledgement"),
        pytest.param("""
            ask("a"); finish("a"); speak();
            await summary("x", { ...SUMMARY, confirmation_token: "SECRET-2" });
            created("b");
            """, id="same summary fetched again after the answer"),
        pytest.param("""
            created("a"); sound("started", "a");
            await submit("a", "no_response", { said: QUESTION, seconds: 10 });
            finish("a"); speak(); created("b");
            """, id="submitted too early, then answered"),
    ],
)
def test_real_answers_are_accepted(sequence):
    out = run_page(f"""
    await begin(); {sequence}
    out.result = await outcome("b");
    out.submitted = fetched.filter(name => name === "submit_claim").length;
    """)
    assert out == {"result": "created", "submitted": 1}


@needs_node
@pytest.mark.parametrize(
    "sequence",
    [
        pytest.param('created("b");', id="summary never read"),
        pytest.param("""
            ask("a"); finish("a"); created("b");
            """, id="silence"),
        pytest.param("""
            ask("a"); clock += 5000; speak(); sound("cleared", "a");
            created("b");
            """, id="interrupted half way"),
        pytest.param("""
            created("a"); sound("started", "a"); done("a", QUESTION);
            clock += 9500; speak(); sound("cleared", "a"); created("b");
            """, id="interrupted with unknown length"),
        pytest.param("""
            ask("a", "Let me read that back."); finish("a"); speak();
            created("b");
            """, id="spoke before any question"),
        pytest.param("""
            speak(); ask("a"); finish("a"); created("b");
            """, id="spoke only before the question"),
        pytest.param("""
            ask("a"); finish("a"); speak(); ask("x"); finish("x");
            created("b");
            """, id="new question has no answer"),
        pytest.param("""
            ask("a"); finish("a"); speak();
            await summary("x", { ...SUMMARY, summary: { location: "y" } });
            created("b");
            """, id="summary changed after the answer"),
        pytest.param("""
            ask("a"); finish("a"); speak(); created("x");
            await tool("x", "submit_claim",
                { success: false, code: "confirmation_expired" },
                { arguments: { customer_response: "explicit_yes" } });
            await summary("y");
            fetched.length = 0; created("b");
            """, id="server refused the earlier answer"),
    ],
)
def test_missing_answers_are_held(sequence):
    out = run_page(f"""
    await begin(); {sequence}
    out.result = await outcome("b");
    out.sent = fetched.includes("submit_claim");
    """)
    assert out == {"result": "confirmation_not_heard", "sent": False}


@needs_node
def test_early_submission_waits_for_the_customer():
    """Sarah used to be prompted to speak again, and apologised."""
    out = run_page("""
    await begin();
    created("a"); sound("started", "a");
    let before = speaks();
    out.early = await submit("a", "explicit_yes",
        { said: QUESTION, seconds: 10 });
    out.spokeOverQuestion = speaks() - before;

    // Cut off half way, Sarah must be prompted to finish.
    clock += 5000; speak(); sound("cleared", "a"); created("b");
    before = speaks();
    out.cutOff = await submit("b");
    out.promptedToFinish = speaks() - before;
    """)
    assert out["early"]["code"] == "confirmation_not_heard"
    assert "Say nothing more" in out["early"]["error"]
    assert out["spokeOverQuestion"] == 0
    assert "Do not get a new summary" in out["cutOff"]["error"]
    assert out["promptedToFinish"] == 1


@needs_node
def test_interrupted_summary_can_still_be_confirmed():
    out = run_page("""
    await begin();
    ask("a"); clock += 5000; speak(); sound("cleared", "a");
    created("b"); out.first = await outcome("b");
    ask("c"); finish("c"); speak(); created("d");
    out.second = await outcome("d");
    """)
    assert out == {"first": "confirmation_not_heard", "second": "created"}


@needs_node
def test_no_is_sent_at_once_and_needs_a_new_answer():
    out = run_page("""
    await begin();
    ask("a"); clock += 5000; speak(); sound("cleared", "a"); created("b");
    await tool("b", "submit_claim", { success: false, code: "not_confirmed" },
        { arguments: { customer_response: "no" } });
    out.sent = fetched.at(-1);
    await summary("c"); created("d"); out.after = await outcome("d");
    """)
    assert out == {"sent": "submit_claim", "after": "confirmation_not_heard"}


@needs_node
def test_page_holds_the_token_and_logs_nothing_private():
    out = run_page("""
    await begin();
    await summary("x", { ...SUMMARY, confirmation_token: "SECRET-2" });
    ask("a"); finish("a"); speak(); created("b");
    await tool("b", "submit_claim", CREATED, { arguments: {
        customer_response: "explicit_yes", confirmation_token: "wrong" } });
    out.sent = bodies.at(-1);
    out.model = JSON.stringify(sent);
    out.logs = logs.join("\\n");
    """)
    assert out["sent"] == {
        "customer_response": "explicit_yes",
        "confirmation_token": "SECRET-2",
    }
    assert "SECRET" not in out["model"]
    assert "[claim-confirmation] submit" in out["logs"]
    for private in ("SECRET", "<b>x</b>", "Main Street", "CLM-1"):
        assert private not in out["logs"]


@needs_node
def test_page_forwards_errors_and_shows_the_claim():
    out = run_page("""
    call = make();
    out.invalid = await tool("a", "record_accident_details",
        { detail: "Invalid arguments: incident_date." }, { status: 400 });
    out.server = await tool("b", "record_accident_details",
        { detail: "private" }, { status: 500 });
    await tool("c", "get_claim_summary", SUMMARY);
    out.details = elements.claimDetails.children.map(e => e.textContent);
    out.panelHidden = elements.claimPanel.hidden;
    out.tokenShown = JSON.stringify(elements).includes("SECRET");
    call.claimRecorded = true;
    await submit("d");
    out.number = elements.claimNumber.textContent;
    """)
    assert out["invalid"]["error"] == "Invalid arguments: incident_date."
    assert out["server"]["error"] == "Unable to update workflow."
    assert out["details"] == ["location", "<b>x</b>"]
    assert out["panelHidden"] is False
    assert out["tokenShown"] is False
    assert out["number"] == "CLM-1"
