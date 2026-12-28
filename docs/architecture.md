# ClaimConnect AI — Present and Proposed Architecture

Developer handoff | Phase 3 baseline: commit 2d60640 | December 2026

## 1. Goal and scope

ClaimConnect AI is an insurance first-notice-of-loss (FNOL) assistant. Sarah conducts a real-time voice conversation, collects accident information, verifies the caller and policy, and uses controlled business functions to create a claim or retrieve its status. The prototype uses synthetic data only. The next milestone is telephone integration without replacing the working browser application or its business logic.

## 2. Present architecture — Phase 3 (implemented)

```mermaid
flowchart TD
    U[Customer] <-->|Microphone and speaker| W[Browser voice UI]
    W <-->|Realtime audio and events| O[OpenAI GPT Realtime - Sarah]
    W -->|Session setup and business tool requests| A[FastAPI backend]
    O -->|Function requests via browser| W
    A -->|Authorized results via browser| W
    A --> G[LangGraph claim workflow and session service]
    G --> T[Validated Python tool registry and business functions]
    G <--> S[(SQLite workflow state)]
    T <--> B[(SQLite business database)]
    W -->|Optional damage photos| P[Photo API: container validation, EXIF stripping & slot cap]
    P -->|Sanitized image| V[OpenAI Vision - gpt-6-luna]
    V -->|Structured enum observations + usage| P
    P <--> B
    P -->|Vision token usage| M[Server metrics service]
    W -->|Response usage and function events| M
    M -->|Combined counters and estimated cost| W
```

### Technology and responsibility

| Component | Technology / responsibility |
| --- | --- |
| Frontend | HTML, CSS, JavaScript; browser voice, claim progress and analytics |
| AI | OpenAI GPT Realtime (configured model `gpt-realtime-2.1`) for native speech-to-speech, intent, conversational responses and tool selection; OpenAI Vision (configured model `gpt-6-luna`, migrated from deprecated `gpt-4.1-mini`) for observable-only damage photo classification |
| Photo evidence | `app/api/photo_api.py`, `app/business/photo_service.py`, `app/business/vision_service.py`; streaming 5 MB size cap, strict JPEG/PNG/WebP container & dimension validation, EXIF/GPS/XMP/comment/PNG text metadata stripping, atomic pre-Vision slot reservation (5/call), closed-enum prompt-injection defense, and post-Vision safety revalidation |
| Backend | FastAPI / Python / Uvicorn; session setup, API validation and deterministic business rules |
| Workflow | LangGraph and persisted session state; intent, safety and claim stages |
| Function tools | Python functions behind a validated registry; no MCP required |
| Persistence | SQLite workflow state and separate SQLite synthetic business data |
| Metrics | Python metrics service; browser-reported Realtime usage plus server-recorded Vision token usage, token cache, function counts, duration and combined estimated cost |
| Development | GitHub Codespaces, GitHub, virtual environment, Pytest |
| Knowledge | No RAG in the current MVP |

### Implemented claim flow

1. Identify intent (new claim or claim status).
2. Handle safety issues; an unsafe workflow cannot silently resume.
3. Verify identity using policy number, DOB and ZIP; enforce authorization and attempt limits.
4. Validate policy at accident date and select authorized vehicle; flag coverage-review cases without making a coverage decision.
5. Collect accident details (plus optional verified damage photos) and create a server-generated summary. Photos are validated, stripped of EXIF/XMP/text metadata, slot-reserved atomically before Vision inspection, and passed to Sarah only as closed-enum structured observations (never unrestricted text).
6. Read the summary back and obtain explicit confirmation. Use a summary-bound, expiring, single-use token.
7. Run duplicate detection and create the claim transactionally, linking pending session photos atomically for newly created claims. Duplicate matches and status lookups remain read-only and do not attach photos to existing claims. Safety emergencies and human handoffs never auto-disconnect the call.

### LLM and token usage

```mermaid
sequenceDiagram
    participant U as Customer
    participant W as Browser
    participant L as OpenAI Realtime
    participant P as Python backend
    participant D as SQLite
    U->>W: Speak
    W->>L: Audio and session context (input tokens)
    L-->>W: Voice response or tool call (output tokens)
    W->>P: Execute requested tool
    P->>D: Verify, read or write if authorized
    D-->>P: Result
    P-->>W: Structured result
    W->>L: Tool result as context (input tokens)
    L-->>W: Audio response (output tokens)
    W-->>U: Play response
    L-->>W: Reported usage events
    W->>P: Forward usage metrics
```

Python execution and SQLite operations do not independently consume LLM tokens. Sending tool results to the model can consume input tokens. OpenAI prompt caching is automatic where eligible; cached input remains part of the total input token count but uses the corresponding discounted rate. Estimated cost is not an invoice.

## 3. Proposed architecture — Phase 4 and beyond (not implemented)

```mermaid
flowchart TD
    C[Customer phone] <-->|Phone call| V[Twilio Programmable Voice]
    V <-->|Bidirectional Media Streams| X[Python WebSocket bridge]
    X <-->|Realtime audio and tool events| L[OpenAI GPT Realtime]
    W[Existing browser UI] <-->|Realtime audio and tool events| L
    W --> A[Existing FastAPI backend]
    X --> A
    A --> G[Existing LangGraph workflow and Python tool registry]
    G --> B[(SQLite workflow and business data)]
    X --> M[Shared usage metrics]
    W --> M
    C <-->|SMS or MMS| N[Twilio Messaging - planned]
    N --> H[Planned media intake and validation]
    H --> I[Approved vision-capable AI analysis]
    I --> G
    A --> E[Planned authorized callback or specialist escalation]
    E --> V
```

**Architecture decision:** Use Twilio Programmable Voice and bidirectional Media Streams to preserve native OpenAI speech-to-speech. Keep the existing web channel and the same server-side tool registry. Twilio Agent Connect (TAC) and Conversation Relay are an alternative to evaluate later, not a requirement of the proposed implementation. Avoid adding a second orchestration framework or rebuilding the insurance business layer.

### Phase 4 — telephone integration

- Add a Twilio inbound call webhook that returns TwiML to initiate a secure bidirectional media stream. Validate Twilio signatures on inbound HTTP and WebSocket requests; verify the public URL and HTTPS/WSS configuration.
- Build a server-side WebSocket bridge that forwards audio between Twilio and OpenAI Realtime. Negotiate compatible audio formats, correlate CallSid/StreamSid to one isolated application session, handle turn detection, cancellation, playback interruption and cleanup.
- Keep business tools on the server. Route model function requests to the existing tool registry, enforce workflow state and authorization, and return structured function results to the same Realtime session. Do not trust model-supplied authorization or session identifiers.
- Adapt the confirmation/read-back mechanism to the telephone channel; test interrupted summaries, silence, unclear responses, explicit yes, repeated requests and duplicate submissions. Require session-bound confirmation, not a blind model assertion.
- Extend the existing metrics collector to server-side Realtime usage events for phone calls; track duration, input/output/cached tokens, completed/interrupted responses, tool calls, estimated OpenAI costs and separate Twilio charges. Avoid double-counting events.
- Retain the existing browser flow and all its regression tests.

### Roadmap

| Milestone | Scope | Priority / rough complexity |
| --- | --- | --- |
| 4.1 | Twilio Voice + Media Streams + Realtime bridge | Must-have / medium |
| 4.2 | Reuse claim workflow for a real telephone call | Must-have / medium |
| 4.3 | Telephone usage, cost and latency monitoring | High / medium |
| 4.4 | SMS claim number/status confirmation with appropriate consent | High / low-medium |
| 5.1 | Collect accident images via MMS or secure upload | High / medium |
| 5.2 | Analyze images as evidence, update ongoing claim context, distinguish observations from conclusions | High / medium |
| 6 | Authorized callback, identity re-verification and resume incomplete claim | Innovation / medium-high |
| 7 | Transfer to appropriate specialist with authorized structured summary | Optional / medium |
| 8 | Authorized multi-party conversation and participant-specific verification | Optional / high |

Suggested hackathon target: through Phase 5.2 if time permits. Demonstrate the phone workflow end-to-end before adding optional enhancements. No automatic coverage or liability decisions from photos.

## 4. Developer handoff

Start from branch **phase-3-claim-intake** (Phase 3 application baseline: 2d60640). Main was still on Phase 2 when this handoff was prepared. Create a dedicated Phase 4 branch and do not merge without review.

```bash
git fetch origin
git switch phase-3-claim-intake
git pull --ff-only origin phase-3-claim-intake
git switch -c phase-4-twilio-integration
source .venv/bin/activate
python -m pytest -q
```

If setting up a fresh clone, first create a Python virtual environment and install requirements.txt and requirements-dev.txt. Configure a valid OpenAI API key through environment secrets; never commit credentials, runtime databases or real customer information. Add Twilio credentials through secrets when implementing the integration.

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The existing browser demo is at /voice on port 8000. Keep the forwarded development port private. The health check indicates whether the key is configured, not whether OpenAI accepts it. A session 502 can indicate an upstream authentication error; check the sanitized server error before changing business code.

| Source area | Responsibility |
| --- | --- |
| app/main.py and app/realtime_config.py | API and Realtime setup |
| app/static/index.html | Browser voice UI and event handling |
| app/workflows/ | LangGraph workflow, session service |
| app/tools/ | Tool registry and function implementation |
| app/business/ | Business database, claim rules, photo storage and Vision inspection |
| app/metrics/ and app/api/ | Usage collection, workflow API, photo upload API and metrics API |
| tests/ | Automated regression, workflow and metrics tests |

## 5. Verification and constraints

The Phase 3 baseline commit records 427 passing automated tests. Two live browser claim creations and an analytics dashboard were verified during development; the reported 3m20s call had 84,614 tokens and an estimated OpenAI charge of $0.3503. These are prototype results, not a telephone benchmark. Rerun regression tests and verify live phone calls before claiming the Phase 4 milestone is complete.

Before a public deployment, address authentication, session expiry, rate limiting, independently trustworthy confirmation, secure media handling and per-user authorization. The current browser metrics are not authoritative billing data and are in-memory. Treat any external caller identity and media as untrusted; use only synthetic customer records for the hackathon. Do not expose the existing unauthenticated endpoint publicly with a live API key.

### Related documents

- [Phase 3 verification](phase-3-verification.md)
- [Phase 3 limitations](phase-3-limitations.md)
- [Usage metrics](metrics.md)

### Integration references

- https://www.twilio.com/docs/voice/media-streams
- https://www.twilio.com/docs/conversations/agent-connect/overview
- https://platform.openai.com/docs/guides/realtime
