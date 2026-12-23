# Phase 3 limitations

ClaimConnect AI is a prototype that uses synthetic data only. Read this before
connecting it to real customers or a public address.

## Voice confirmation

The server cannot hear the call. It relies on the AI model to report that the
customer clearly said yes (`customer_response = explicit_yes`).

These controls reduce mistakes, but they do not prove consent:

- The confirmation token is random, single-use, expires after 5 minutes, and is
  bound to the session and the exact summary.
- The voice page holds back a submission until the customer has heard the
  confirmation question to the end and has spoken afterwards. A modified browser
  could skip this check.
- Speech counts as an answer if it starts within the last second of the question,
  because people often answer slightly early. Playing time is estimated from the
  audio token count that OpenAI reports.
- The page keeps the token and adds it to the submission. The model never sees it.

Production would need stronger evidence, such as a server-side transcript of the
answer, a keypad response or a signed message.

### Diagnosing a refused confirmation

The browser console shows `[claim-confirmation]` lines and the server log shows
`tool=... success=... code=... stage=...`. Neither contains tokens, transcripts
or customer details. `confirmation_not_heard` appears only in the browser, because
the page did not send that submission to the server.

## Session token

`X-Workflow-Session` works like a password for one session.

- Anyone who obtains it can act as that caller, including after verification.
- It has no expiry, logout or revocation, and is not tied to a device or line.
- It is held in browser memory, so script injection could read it.
- Creating workflow and OpenAI sessions needs no login and has no rate limit.
  OpenAI sessions cost money, so do not leave a public port open.

Production would need user authentication, short-lived signed tokens, rate limits
and HTTPS only.

## Identity verification

- Policy number, date of birth and ZIP code are weak evidence of identity.
  Production would need a one-time code or similar.
- Five failures in 15 minutes lock a policy number for every caller, so someone
  could briefly lock out a real customer.

## Claims

- Each session can create one claim. A second accident needs a new call.
- Duplicate checks compare vehicle, date, time and simplified location text.
  Some separate accidents will be flagged for review. The 60-minute threshold is
  a demonstration value.
- `coverage_review` is based on policy dates only. It is not a coverage decision.
- `human_handoff` is a message. No call is transferred.
- Accident dates are checked in one timezone, set by `CLAIMCONNECT_TIMEZONE`
  (default `America/Chicago`). Near midnight, a caller in a timezone further east
  may have today's date refused as a future date.

## Data

- Identity details are not kept in workflow checkpoints, but the policy number is
  kept with each verification attempt.
- Accident details are stored unencrypted in both SQLite databases.
- Keep LangSmith tracing off. It would send workflow state to another service.
- Tool handling uses one lock per process, which suits a demonstration only.
