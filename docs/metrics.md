# Conversation metrics

The voice page has a collapsible **Technical analytics** section. It shows token
usage, function calls, duration and an estimated OpenAI cost for one call.

These figures are for demonstration. The browser reports them and could report
anything, so they are not billing data. Use the OpenAI usage dashboard for actual
charges.

## How it works

1. OpenAI sends Realtime token counts to the browser in each `response.done` event.
2. The page posts only IDs, statuses and token counts to `POST /metrics/events`.
3. When a caller uploads a damage photo (`POST /workflow/photos`), the server inspects the sanitized image with OpenAI Vision (`gpt-6-luna`) and records the Chat Completions `usage` object directly into the same session's `ConversationMetrics`, returning the updated snapshot to refresh the dashboard.
4. `app/metrics/collector.py` aggregates Realtime and Vision usage and returns a combined snapshot to display.

Metrics make no extra model calls, are not sent to the model, and are kept in memory
only. Restarting the server clears them, and a call in progress stops updating.

## Counting rules

- Each response ID, Vision call ID and function call ID counts once.
- Cached tokens are part of input tokens. They are priced at the cached rate and
  removed from the full-price input count.
- Vision token counts (`prompt_tokens`, `cached_tokens`, `completion_tokens`) are
  recorded on the server and included in the call's total tokens and estimated
  cost, with a dedicated Vision breakdown tile shown whenever photos are analyzed.
- An interrupted response is not a completed response, but any usage it reports is
  included.
- Function calls are requests sent to the Python tools. A submission held by the
  page, because the customer has not answered, is not counted.
- "Failed" includes business refusals, such as a wrong ZIP code.
- "New claim created" is "No" for duplicates and status lookups.

## Cost estimate

Prices are in `app/metrics/pricing.json`, in US dollars per million tokens, for
both the Realtime model (`gpt-realtime-2.1`, checked `2026-12-23`) and the Vision
model (`gpt-6-luna`, checked `2026-12-27`, replacing `gpt-4.1-mini` ahead of its
`2027-01-14` OpenAI shutdown). They were checked against
<https://developers.openai.com/api/docs/pricing> on each entry's `verified_on`
date. To use another file, set `CLAIMCONNECT_PRICING_FILE`. Update `verified_on`
whenever you check the prices.

The page shows "Not available" instead of an amount when:

- the Realtime or Vision model has no valid price entry;
- any finished Realtime response or Vision call has missing or inconsistent token counts; or
- the call ended while a Realtime response was still being generated.

The estimate excludes taxes, discounts, credits and regional processing charges.
Input transcription is billed separately by OpenAI. This application does not
enable it.

## Twilio Media Streams

A future server-side bridge can create a `ConversationMetrics` and call
`response_started`, `response_finished`, `tool_started`, `tool_finished` and `end`
directly, with no browser involved. Twilio's own charges are not covered.
