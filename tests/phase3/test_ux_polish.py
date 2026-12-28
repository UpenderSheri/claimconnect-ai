"""Tests for graceful wrap-up auto-disconnect, emergency safety holds, and silence handling."""

from app.main import build_instructions
from tests.phase3.test_realtime_and_restart import needs_node, run_page


def test_instructions_include_silence_and_wrapup_guidance():
    text = " ".join(build_instructions().split())
    assert "without asking another question" in text
    assert "silence check-in" in text
    assert "never as explicit_yes to submit a claim" in text


@needs_node
def test_wrapup_auto_disconnect_waits_for_goodbye_audio_and_never_cuts_questions():
    out = run_page("""
    out.questionRejected = isWrapUpGoodbye("Have a great day — is there anything else?");
    out.farewellAccepted = isWrapUpGoodbye("Thank you for calling ClaimConnect AI, and have a great day.");
    out.staySafeRejected = isWrapUpGoodbye("Please stay safe and call 911 immediately.");

    // Before outcome is delivered, farewell text must NOT auto-disconnect
    call = make();
    created("g0");
    done("g0", "Have a great day.");
    sound("stopped", "g0");
    out.timerBeforeOutcome = Boolean(call.goodbyeTimer);

    // After claim creation, asking a question must NOT auto-disconnect
    showToolResult(call, "submit_claim", CREATED);
    created("g1");
    done("g1", "Your claim is created. Is there anything else I can help with today?");
    sound("stopped", "g1");
    out.timerAfterQuestion = Boolean(call.goodbyeTimer);

    // After claim creation + warm farewell without '?', goodbye timer arms cleanly
    created("g2");
    done("g2", "You're very welcome — have a wonderful day!");
    out.pendingBeforeAudioStop = call.pendingAutoEndResponseId;
    sound("stopped", "g2");
    out.timerArmedAfterGoodbye = Boolean(call.goodbyeTimer);

    // If caller interrupts and speaks again, auto-disconnect cancels immediately
    event("input_audio_buffer.speech_started");
    out.timerAfterInterrupt = Boolean(call.goodbyeTimer);
    endCall();
    """)
    assert out["questionRejected"] is False
    assert out["farewellAccepted"] is True
    assert out["staySafeRejected"] is False
    assert out["timerBeforeOutcome"] is False
    assert out["timerAfterQuestion"] is False
    assert out["pendingBeforeAudioStop"] == "g2"
    assert out["timerArmedAfterGoodbye"] is True
    assert out["timerAfterInterrupt"] is False


@needs_node
def test_auto_hangup_and_silence_hangup_are_disabled_during_safety_and_handoff():
    out = run_page("""
    // 1. Safety escalation: never auto-hangup on farewell/reassurance or silence
    call = make();
    showToolResult(call, "update_claim_workflow", {
        success: true, stage: "safety_escalation"
    });
    created("s1");
    done("s1", "Please stay safe and call 911 right away. Take care.");
    sound("stopped", "s1");
    out.safetyCanAutoWrapUp = Boolean(call.canAutoWrapUp);
    out.safetyPendingAutoEnd = call.pendingAutoEndResponseId;
    out.safetyGoodbyeTimer = Boolean(call.goodbyeTimer);
    out.safetySilenceTimer = Boolean(call.silenceTimer);
    // Even invoking handleSilenceTimeout twice must NOT prompt or hang up
    handleSilenceTimeout(call);
    handleSilenceTimeout(call);
    out.safetyStillActive = call !== null;
    endCall();

    // 2. Human handoff: never auto-hangup or silence-disconnect
    call = make();
    showToolResult(call, "verify_customer_identity", {
        success: false, stage: "human_handoff", code: "verification_locked"
    });
    created("h1");
    done("h1", "A representative will need to help you directly. Thank you for calling and take care.");
    sound("stopped", "h1");
    out.handoffCanAutoWrapUp = Boolean(call.canAutoWrapUp);
    out.handoffGoodbyeTimer = Boolean(call.goodbyeTimer);
    handleSilenceTimeout(call);
    handleSilenceTimeout(call);
    out.handoffStillActive = call !== null;
    endCall();

    // 3. Safety escalation AFTER an earlier claim_status lookup revokes auto-wrap-up
    call = make();
    showToolResult(call, "get_claim_status", {
        success: true, stage: "claim_status",
        claims: [{ claim_number: "CLM-1", claim_status: "submitted", status_statement: "submitted" }]
    });
    out.enabledAfterStatus = Boolean(call.canAutoWrapUp);
    showToolResult(call, "update_claim_workflow", {
        success: true, stage: "safety_escalation"
    });
    created("s2");
    done("s2", "Goodbye, please get emergency help.");
    sound("stopped", "s2");
    out.revokedAfterEmergency = Boolean(call.canAutoWrapUp);
    out.revokedGoodbyeTimer = Boolean(call.goodbyeTimer);
    endCall();
    """)
    assert out["safetyCanAutoWrapUp"] is False
    assert out["safetyPendingAutoEnd"] is None
    assert out["safetyGoodbyeTimer"] is False
    assert out["safetySilenceTimer"] is False
    assert out["safetyStillActive"] is True
    assert out["handoffCanAutoWrapUp"] is False
    assert out["handoffGoodbyeTimer"] is False
    assert out["handoffStillActive"] is True
    assert out["enabledAfterStatus"] is True
    assert out["revokedAfterEmergency"] is False
    assert out["revokedGoodbyeTimer"] is False


@needs_node
def test_silence_reprompt_checks_in_once_resets_on_speech_and_ends_on_second_silence():
    out = run_page("""
    call = make();
    // 1st silence timeout sends one gentle check-in response.create
    handleSilenceTimeout(call);
    out.promptsAfterFirst = call.silencePrompts;
    out.firstSentType = sent[0]?.type || null;
    out.firstInstructions = sent[0]?.response?.instructions || "";
    out.callStillActiveAfterFirst = call !== null;

    // Customer speaks -> silence counter resets cleanly to 0
    event("input_audio_buffer.speech_started");
    event("input_audio_buffer.speech_stopped");
    out.promptsAfterSpeech = call.silencePrompts;

    // Next silence -> check-in #1 again, then 2nd consecutive silence ends call
    handleSilenceTimeout(call);
    out.activeAfterCheckIn = call !== null;
    handleSilenceTimeout(call);
    out.activeAfterSecondSilence = call !== null;
    out.finalStatus = elements.status.textContent;
    """)
    assert out["promptsAfterFirst"] == 1
    assert out["firstSentType"] == "response.create"
    assert "quiet" in out["firstInstructions"].lower()
    assert out["callStillActiveAfterFirst"] is True
    assert out["promptsAfterSpeech"] == 0
    assert out["activeAfterCheckIn"] is True
    assert out["activeAfterSecondSilence"] is False
    assert "silence" in out["finalStatus"].lower()


@needs_node
def test_silence_timeout_waits_for_audio_playback_tools_and_out_of_order_events():
    out = run_page("""
    call = make();
    // While audio is playing (even after response.done clears activeResponseId),
    // silence timeout must NOT fire.
    created("a1");
    sound("started", "a1");
    done("a1", "Let me check that for you.");
    const sentBefore = sent.length;
    handleSilenceTimeout(call);
    out.firedDuringAudio = sent.length - sentBefore;
    out.timerDuringAudio = Boolean(call.silenceTimer);

    // Once audio stops, silence timer arms cleanly
    sound("stopped", "a1");
    out.timerAfterAudioStopped = Boolean(call.silenceTimer);
    clearSilenceTimer(call);

    // If audio stops BEFORE response.done arrives, response.done arms the timer
    created("a2");
    sound("started", "a2");
    sound("stopped", "a2");
    out.timerWhileResponseStillActive = Boolean(call.silenceTimer);
    done("a2", "What city did that happen in?");
    out.timerAfterLateResponseDone = Boolean(call.silenceTimer);
    clearSilenceTimer(call);

    // While a server tool call is in flight, silence timeout must NOT fire
    call.toolsInFlight = 1;
    handleSilenceTimeout(call);
    out.firedDuringTool = sent.length - sentBefore;
    call.toolsInFlight = 0;
    endCall();
    """)
    assert out["firedDuringAudio"] == 0
    assert out["timerDuringAudio"] is False
    assert out["timerAfterAudioStopped"] is True
    assert out["timerWhileResponseStillActive"] is False
    assert out["timerAfterLateResponseDone"] is True
    assert out["firedDuringTool"] == 0


@needs_node
def test_silence_reprompt_never_fires_during_confirmation_readback():
    out = run_page("""
    await begin();
    ask("q1");
    finish("q1");
    const sentBefore = sent.length;
    handleSilenceTimeout(call);
    out.sentDelta = sent.length - sentBefore;
    out.stillActive = call !== null;
    endCall();
    """)
    assert out["sentDelta"] == 0
    assert out["stillActive"] is True
