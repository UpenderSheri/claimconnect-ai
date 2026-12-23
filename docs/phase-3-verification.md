# Phase 3 verification

Status on 2026-12-23. All customers, policies and claims are synthetic.

## Automated tests

427 passed, 0 failed. Run them with:

    .venv/bin/python -m pip install -r requirements-dev.txt
    .venv/bin/python -m pytest -q

The 15 test functions that run the voice page's script need
Node and are skipped without it. OpenAI is simulated in every automated test.

## Verified in live voice calls

Reported by the project owner after calls with a real microphone and OpenAI
Realtime (`gpt-realtime-2.1`).

| Check | Result |
|---|---|
| Claim submission after the confirmation fix | Claim CLM-672516 created |
| Claim creation with usage monitoring | Claim CLM-292111 created |
| Live usage dashboard | Figures below |

| Metric for the CLM-292111 call | Value |
|---|---|
| Call duration | 3 min 20 s |
| LLM responses | 26 |
| Function calls | 12 succeeded, 0 failed |
| Input tokens | 79,864 |
| Cached input tokens (included in input) | 68,160 |
| Output tokens | 4,750 |
| Total tokens | 84,614 |
| Estimated OpenAI cost | $0.3503 |

The cost is an estimate from browser-reported usage and published prices. It has
not been compared with actual OpenAI billing.

An earlier live call reached the summary but refused the caller's confirmation.
That defect was fixed before the two claims above, and has regression tests.

## Not yet verified in live calls

These pass automated tests, but no live result has been recorded.

| Check | Expected result |
|---|---|
| Status lookup | Sarah states the current status and does not imply a new claim |
| Question about payment or timing | Sarah says she does not have that information |
| Same accident reported on a second call | Existing claim number and status, no new claim |
| Two distinct accidents on one day | Two separate `submitted` claims |
| Wrong ZIP code, then the right one | Verified, with no hint about which detail was wrong |
| Repeated failed verification | Locked and referred to a representative |
| Driver without permission | Referred, with no vehicle or claim details |
| Lapsed, cancelled or expired policy | `coverage_review`, with no coverage decision stated |
| Unsafe caller | Intake stays paused for the rest of the call |
| Injury reported during intake | Safety is checked again before continuing |
| Interrupted summary, silence or an unclear answer | No claim until a clear yes |
| Very quick yes | Accepted |
| Interruption counted in the dashboard | Interrupted count and totals update |
| Metrics after ending and restarting a call | Final figures stay, then reset |
| Estimated cost compared with OpenAI usage | Close to the billed amount |

See [phase-3-limitations.md](phase-3-limitations.md) and [metrics.md](metrics.md).
