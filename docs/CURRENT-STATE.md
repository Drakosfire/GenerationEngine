# GenerationEngine current state

**Status:** current `main` implementation reference  
**Contract:** [CORE-CONTRACT.md](CORE-CONTRACT.md)  
**Structured conformance:** [STRUCTURED-CONFORMANCE.md](STRUCTURED-CONFORMANCE.md)

## Public execution surface

```text
GenerationClient
  generate_text
  generate_structured
  decide
  stream_text
  generate_image
  edit_image
  aclose
```

Public request/result/failure/observation types are exported from `generationengine`.

## Typed decisions

The generic `DECISION` capability has provider-neutral Binary, Choice, and Score questions/results and a distinct `DecisionProvider` execution seam. `decide()` requires an explicit registered decision provider and model, validates JSON-safe state and typed answer alignment, and applies the existing overall deadline, transport retry, and normalized failure rules. The optional `typesafe` extra wires the first provider adapter through the official async SDK and the Vercel AI Gateway route with SDK retries disabled. The adapter reads `TYPESAFE_JEV_API_KEY` itself. No text fallback or decision profile is added.

### Prepared dispatch gate

The optional TypeSafe adapter now accepts a product-owned `DecisionDispatchGate`
from `generationengine.decision_dispatch`. It authorizes actual SDK-serialized
body bytes before HTTP I/O and records sending, known-not-sent, response-header
acknowledgment and uncertain outcomes. This mode disables compression, redirects
and all automatic retries; failed lifecycle acknowledgment fails execution.
The TypeSafe extra requires SDK 0.7.5 for supported compression control.
Actual SDK serialization, concurrent calls and failure boundaries are tested with
mock HTTP transports; this feature does not claim a live provider witness or
product adoption. See the [dispatch contract](CORE-CONTRACT.md#opt-in-decision-dispatch-authorization).

The guarded TypeSafe gate also supports an optional closed context selector over
actual prepared bytes. Its final descriptor records `DEFAULT` or `LONG_CONTEXT`;
the latter adds only the adapter-owned TypeSafe long-context header. Selection
and persistence remain product-owned, and cannot authorize a send. Invalid
selection or an ambient context header fails before network entry. No default,
model, retry or prompt changes are introduced. SDK/mock transport tests cover the
contract; a separate synthetic Gateway contrast observed default400 versus
long-context200 on identical over-default input, without proving product quality.

## Text execution

Registered text providers:

- `openai` → OpenAI Responses adapter;
- `openrouter` → OpenRouter Chat Completions adapter;
- `vercel` → Vercel AI Gateway Chat Completions adapter (`vercel` extra).

OpenRouter structured generation now sends native strict `response_format`
JSON Schema with parameter-aware endpoint routing. It never appends schema
instructions to system/user prose or falls back to prompt-only JSON. Endpoint
errors remain normalized; original-schema local validation still applies.

OpenAI native strict-schema projection omits the unsupported `uniqueItems`
keyword from schema positions. The original caller schema is not mutated and
still governs GE local validation and bounded structural repair; duplicate array
items cannot become a successful structured result when that schema forbids them.
Literal data and properties named `uniqueItems` are preserved.

Selection supports:

- governed profile/catalog resolution;
- explicit `provider + model` execution without requiring a catalog row.

Vercel execution accepts explicit model IDs without a catalog row. The adapter
reads `AI_GATEWAY_API_KEY` and fixes its destination to
`https://ai-gateway.vercel.sh/v1`. It forwards unchanged prompts, native JSON
Schema, `max_tokens`, temperature and documented reasoning effort; schema-less
JSON-object intent uses the gateway's `response_format.type=json`. Existing GE
local conformance, repair, retry and deadlines still apply. OpenRouter route
controls are rejected rather than reinterpreted. Upstream model-specific control
support is not guaranteed by registration; provider rejections remain failures.

Only one assistant choice ending in `stop` supplies a completed answer. Refusal,
length truncation, tools and malformed/missing terminals fail closed with safe
IDs and available usage. Streams remain provisional until a stop terminal and
close their HTTP response on completion, failure or consumer close. Final
usage-only chunks are retained; missing usage stays unknown. Reasoning content
is not substituted for answer text. Provider-free real-SDK/mock-HTTP tests cover
this contract; no live account/model compatibility or semantic quality is claimed.

`TextRequest.temperature` semantics:

```text
omitted          GE default 0.7
explicit number  forward exact value, including 0.0
explicit None    omit provider field; provider/model default owns sampling
```

`TextRequest.max_output_tokens`:

```text
None / omitted   no provider ceiling
positive int     exact provider-neutral output-token ceiling
<= 0             invalid before provider execution
```

Provider adapters translate the generic ceiling into provider-native wire vocabulary. GE does not locally truncate text.

`TextRequest.reasoning_effort=None` omits provider reasoning controls; an
explicit label reaches OpenAI Responses or OpenRouter Chat unchanged, including
structured repair and streaming. On OpenRouter, `"none"` also emits
`reasoning.enabled=false`. An optional typed `provider_route` constrains
OpenRouter's upstream provider order and fallback behavior; it composes with
reasoning controls and survives structured repair and transport retries. Its
strict `require_parameters` option defaults false; true asks OpenRouter to
filter endpoints lacking any requested parameter, and is sent only when true.
This filters route eligibility but does not guarantee valid generated output.
A route for another selected GE text provider fails before its adapter is
constructed. Omitting the route keeps the existing provider request shape.

`max_transport_retries=None` preserves two transport retries after the first
attempt. Explicit nonnegative values set the
ceiling per non-streaming provider execution within the overall deadline.
Streaming accepts `None` or `0`; a positive value fails before provider work.

### Schema-less JSON-object mode

Ordinary `generate_text()` supports `json_object=True`.

```text
provider asked for JSON object
→ raw provider text returned
→ TextResult.parsed remains None
→ no local JSON parse/schema validation/repair
```

Products own parsing/domain validation/fallback for this mode.

`json_object=True` is incompatible with `json_schema`, and JSON-object streaming is rejected before provider execution.

### Prepared ordinary-text dispatch gate

The OpenAI adapter accepts opt-in `TextDispatchGate` from
`generationengine.text_dispatch`. It authorizes exact SDK-serialized ordinary or streaming
Responses bytes with an explicit empty tool list and no automatic transport
retries, redirects or ambient proxy routing. Actual headers/outcome uncertainty
are distinct from response-body parsing. Guarded text success requires SDK status
completed, no response error and nonblank text; residual output from failed or
nonterminal responses fails without retry and retains safe IDs/model/usage.
Structural-repair requests and JSON-object streaming are rejected on a guarded
provider. Strict-schema streaming is supported with `max_conformance_retries=0`.
Unguarded provider terminal interpretation is unchanged; schema-bearing streaming
now preserves the requested schema and validates final output as described below.
Synthetic real-SDK/mock-HTTP tests prove the boundary; live provider and product
adoption remain separate. See [text dispatch contract](CORE-CONTRACT.md#opt-in-text-dispatch-authorization).

### OpenAI final-answer selection

Ordinary, guarded and streaming terminal results select one completed assistant
answer from actual Responses output messages. Explicit `final_answer` excludes
commentary; one unphased message is valid when unambiguous. Missing answers fail
incomplete; duplicate, unknown or mixed phases fail malformed without repair,
resend or aggregate-text fallback. Refusal and guarded status checks remain in
force, and usage/IDs cover the entire received response. Deltas stay provisional.

## Structured generation

`generate_structured()` implements provider-independent structural conformance:

```text
caller JSON Schema
→ provider-specific generation strategy
→ GE local JSON parse
→ GE local JSON Schema validation
→ at most one structural corrective inference retry
→ parsed schema-conforming object OR normalized failure
```

Callers may opt into an awaited `on_attempt_completed` evidence callback for
each returned provider response. The hook runs before refusal handling,
conformance checks, or a corrective follow-up; it is not called for transport
attempts that return no provider result. See the accepted
[structured attempt evidence handoff](Handoffs/HANDOFF-structured-attempt-completion-evidence.md).

Provider-native strict-schema support is an optimization, not the semantic contract.

OpenAI Responses `status == "incomplete"` on non-streaming generation is a
terminal `PROVIDER_INCOMPLETE` failure before parse or repair. Refusal retains
precedence. Safe provider IDs and reported usage, including reasoning tokens,
remain in the failure observation; partial response text does not. Streaming
semantics are unchanged.

Products retain domain/business/evidence validation.

## Streaming

`stream_text()` is transport-neutral and yields provisional deltas followed by
exactly one terminal event for a fully consumed stream. Streaming does not retry.
Unsupported/invalid requests return a failed terminal before provider execution.
Schema-bearing requests require `max_conformance_retries=0` and a valid schema;
GE validates complete final text locally before `TextCompleted`, without repair.
OpenAI preserves the native strict schema in its streaming envelope. Products own
domain validation and publication. Guarded OpenAI streaming preserves exact-byte
authorization, truthful response-header lifecycle, safe IDs/usage and strict
provider-terminal checks. It closes resources on completion, failure, early close,
timeout or cancellation; early retirement does not promise terminal delivery.
Real locked SDK/mock-SSE tests prove these boundaries, not live provider adoption.

## Images

Fal-backed image generation/editing returns bytes through `ImageResult`.
Explicit fal422 `content_policy_violation` responses wrapped by its SDK are
normalized as non-retryable `PROVIDER_REFUSED`, with a fixed safe message.
The SDK/HTTP exception chain stays internal; other unknown SDK failures retain
`PROVIDER_ERROR`. No content-policy retry or alternate-provider fallback is added.

GenerationEngine does not publish artifacts, upload to Cloudflare, or return product URLs.

## Observations and failures

`InferenceObservation` records inference-call truth across success/failure:

- provider/requested/resolved/response model IDs;
- optional intermediary `provider_transport`, without inferring an upstream concrete model;
- provider request/response IDs when known;
- input/cached/output token usage when known;
- provider-reported reasoning tokens when known (`None` remains unknown);
- cost when known;
- operation latency;
- transport retry count;
- structured conformance retry count;
- provider attempt count;
- normalized state/failure code.

Unknown values remain `None`; they are not invented as zero.

Public failures use `GenerationEngineError` + normalized `InferenceFailure` / `FailureCode`, never provider SDK exceptions.

## Client lifecycle

`await GenerationClient.aclose()` is terminal and idempotent.

It:

- closes instantiated closeable providers once;
- does not construct lazy providers just to close them;
- attempts all instantiated providers even if one close fails, then re-raises the first cleanup error;
- causes later inference to fail with `INVALID_REQUEST` before provider execution.

Built-in OpenAI/OpenRouter adapters close their underlying async SDK clients.

## Current limitations / intentional boundaries

- no product-specific generation methods;
- no Agent runtime;
- no network GenerationEngine service;
- no artifact publication/storage;
- no embeddings/transcription/speech/moderation contract yet;
- no JSON-object streaming;
- provider-specific experimental controls not represented by the generic contract may require a bounded lab-only direct path.

Deleted E2-era facades and cutover details are historical under `docs/archive/`.

Guarded OpenAI strict-schema execution is supported with caller-selected
`max_conformance_retries=0`. Local validation remains mandatory for
`generate_structured`; a mismatch returns `STRUCTURED_OUTPUT_INVALID` after one
attempt. `TextRequest.max_conformance_retries` accepts0 or1 (default1 preserves
the existing unguarded repair behavior). Schema and domain meaning remain caller-owned.

## Explicit image controls

`ImageRequest.options` / `ImageOptions` expose typed quality, background, seed and
output-format intent. The fal adapter supports model-specific subsets and rejects
unsupported combinations before submission. GPT Image dimensions with explicit
controls require exact supported sizes. Returned encoding is detected from bytes;
actual image dimensions remain unknown rather than copied from the request.
See the [image contract](CORE-CONTRACT.md#9-image-generation-vs-artifact-persistence).
No new models, product wizard, artifact storage or live fal witness is included.

## Current fal image endpoints

Named generation-only models: `gpt-image-2.5-flare`, `gpt-image-2.5-sunburst`, and `nano-banana-2.1`. GPT2.5 uses explicit pixel sizes and existing quality/background/format controls; Nano2.1 uses aspect ratio, provider-default1K resolution and seed/format. These entries do not advertise image editing. Product catalogs/defaults remain caller-owned; no profile defaults change.

### Read-only image model discovery

`GenerationClient.list_image_models(category="text-to-image", cursor=None, limit=50,
endpoint_id=None, include_schema=False)` reads one fal catalog page. It returns
provider metadata, UTC fetch time, pagination and optional provider OpenAPI (including
expansion errors). `executable_model` identifies an existing GE adapter alias, or is
null for discovery-only entries. Catalog listing never changes resolver authority,
profile defaults or executable routes. Consumers own curation, pagination and caching.
HTTP uses fixed fal origin, credentials server-side, 15-second timeout, no redirects
or retries. Public failures omit provider response bodies and credentials.

Operator-selected adapters also include generation-only `seedream-v5-pro`
(`bytedance/seedream/v5/pro/text-to-image`, explicit dimensions with 1–4 megapixel
bounds, aspect ratio at most 16, PNG/JPEG) and `nano-banana-2-lite`
(`google/nano-banana-2-lite`, documented aspect ratios, seed and PNG/JPEG/WebP).
Lite does not receive an invented resolution control. No editing or default change.
Schemas: https://fal.ai/models/bytedance/seedream/v5/pro/text-to-image/api and
https://fal.ai/models/google/nano-banana-2-lite/api .

OpenRouter text preserves valid finite nonnegative `usage.cost` as a
provider-reported USD charge. Ordinary and structured calls propagate actual
charge metadata; structured correction/transport attempts aggregate without
inventing unknown prices. Streams retain the latest known charge snapshot,
without summing cumulative snapshots; a later missing price or interrupted
stream preserves a partial subtotal. Other adapters continue to report unknown
price unless actual charge evidence is supplied. No rate estimate or billing
lookup is introduced.

## Private DeepSeek OCR 2 worker

Run `scripts/serve_local_ocr.py --checkpoint /absolute/pinned/checkpoint`
with the same CUDA Python environment as `scripts/run_local_ocr.py`. Supply
`GENERATIONENGINE_OCR_TOKEN` through the worker's private service environment.
The worker listens on `127.0.0.1:8798` by default. Reach it through an
authenticated private tunnel and keep the listener off public interfaces.

Send `POST /ocr` with a Bearer token and an `image/png` body. The body may
contain one frame up to 1024 pixels on either axis and 4,500,000 bytes encoded,
with a Content-Length header. A successful response is JSON containing
`text`, including the model's image grounding markup. The worker processes
one capture at a time and limits CUDA inference to 120 seconds.

The worker writes one JSON usage record to stderr per HTTP response status.
It reports the status, elapsed milliseconds up to response headers, and body
bytes read. Requests rejected before reading the body report zero bytes.
The record omits request lines, credentials, capture pixels and transcriptions.

The [native tool turn](CORE-CONTRACT.md#guarded-native-tool-turn) interface
supports one guarded OpenAI Responses call with sequential function use.
It can stream provisional final text while retaining a function call until terminal validation.
