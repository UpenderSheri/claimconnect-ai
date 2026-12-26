"""Tests for graceful wrap-up auto-disconnect and gentle silence check-ins."""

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
    assert out["timerBeforeOutcome"] is False
    assert out["timerAfterQuestion"] is False
    assert out["pendingBeforeAudioStop"] == "g2"
    assert out["timerArmedAfterGoodbye"] is True
    assert out["timerAfterInterrupt"] is False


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
