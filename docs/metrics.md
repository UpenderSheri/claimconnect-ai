# Conversation metrics

The voice page has a collapsible **Technical analytics** section. It shows token
usage, function calls, duration and an estimated OpenAI cost for one call.

These figures are for demonstration. The browser reports them and could report
anything, so they are not billing data. Use the OpenAI usage dashboard for actual
charges.

## How it works

1. OpenAI sends token counts to the browser in each `response.done` event.
2. The page posts only IDs, statuses and token counts to `POST /metrics/events`.
3. `app/metrics/collector.py` adds them up and returns a snapshot to display.

Metrics make no model calls, are not sent to the model, and are kept in memory
only. Restarting the server clears them, and a call in progress stops updating.

## Counting rules

- Each response ID and function call ID counts once.
- Cached tokens are part of input tokens. They are priced at the cached rate and
  removed from the full-price input count.
- An interrupted response is not a completed response, but any usage it reports is
  included.
- Function calls are requests sent to the Python tools. A submission held by the
  page, because the customer has not answered, is not counted.
- "Failed" includes business refusals, such as a wrong ZIP code.
- "New claim created" is "No" for duplicates and status lookups.

## Cost estimate

Prices are in `app/metrics/pricing.json`, in US dollars per million tokens. They
were checked against <https://developers.openai.com/api/docs/pricing> on the
`verified_on` date. To use another file, set `CLAIMCONNECT_PRICING_FILE`. Update
`verified_on` whenever you check the prices.

The page shows "Not available" instead of an amount when:

- the model has no valid price entry;
- any finished response has missing or inconsistent token counts; or
- the call ended while a response was still being generated.

The estimate excludes taxes, discounts, credits and regional processing charges.
Input transcription is billed separately by OpenAI. This application does not
enable it.

## Twilio Media Streams

A future server-side bridge can create a `ConversationMetrics` and call
`response_started`, `response_finished`, `tool_started`, `tool_finished` and `end`
directly, with no browser involved. Twilio's own charges are not covered.
