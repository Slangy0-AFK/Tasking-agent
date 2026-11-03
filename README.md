# Tasking-agent

A small, single-node RAG control plane. The caller supplies `retrieve(query)`,
`generate(query, chunks)`, and `version()`; the deterministic governor applies
fixed gates and records every release or hold in a SQLite hash chain.

## Requirements

Python 3.10 or later. There are no third-party dependencies.

## Use the governor

```python
from governor import Governor

def count_tokens(text: str) -> int:
    # Replace with the tokenizer matching the model used by your adapter.
    return len(text.split())

governor = Governor(
    "tasking-agent.sqlite3",
    token_counter=count_tokens,
    max_query_tokens=512,
    max_context_tokens=2048,
    allowed_organizations=("example-org",),
    allowed_scopes=("tasking agent maintenance",),
)
governor.create_agent("research-agent", balance=20)

def retrieve(query: str) -> list[str]:
    return ["The source explains the task clearly for every reader."]

def generate(query: str, chunks: list[str]) -> str:
    return "The source explains the task clearly for every reader."

def version() -> str | None:
    return "documents-v1"  # Change this whenever indexed source data changes.

result = governor.govern(
    "research-agent",
    "Explain tasking agent maintenance",
    retrieve,
    generate,
    version,
    organization_id="example-org",
    scope="tasking agent maintenance",
)
print(result)
governor.close()
```

Organization and scope allowlists are required configuration; empty or omitted
allowlists fail closed. Every request must provide an exact allowlisted
`organization_id` and `scope`, and the request text must lexically overlap that
scope. This is a scope filter, not organization authentication: the caller's
organization ID must be verified by the hosting application.

Each active agent begins with a configurable integer balance; every uncached
generation consumes one unit **before** the adapter is called, with no refund.
An exact-answer cache hit is free. Returning `None` from `version()` disables
both caches. RAG requests pass in this order: identity, organization/scope,
request injection flags, operator restriction, failure breaker, noise,
five-minute rate limit, exact-answer cache, retrieval, retrieval alignment and
injection flags, token budget, precharged spend, generation, and evidence checks.
Retrieved chunks must share at least one
non-stopword term with the query; otherwise the request is held as
`query_alignment` before spending or generation. Every answer clause and every
quoted passage must independently meet the configured source-overlap threshold;
an unsupported extra sentence therefore prevents release and caching. Explicit
instruction-override patterns in the request or retrieved chunks are flagged
and held before generation. Those holds are treated as scope-boundary violations.
Detection uses fixed patterns and four-base checks of its match counts; it is
not a comprehensive prompt-injection defense and can have false positives or
miss novel phrasing.

## Applying code tasks

Code changes must go through `apply_task`, not an unguarded application
callback. It requires an allowlisted organization and scope, and invokes code
inspection and tests before the application callback:

```python
result = governor.apply_task(
    "research-agent",
    "Update tasking agent maintenance behavior",
    organization_id="example-org",
    scope="tasking agent maintenance",
    inspect_code=inspect_relevant_code,
    run_tests=run_relevant_tests,
    apply=apply_code_change,
)
```

`inspect_code(scope, request)` must return the inspected file paths. The test
callback receives those paths and must return the literal `True`; exceptions,
empty inspection results, or failed tests prevent application. On success,
the inspected paths and test result are included in the hash-chained audit
record. These callbacks are a trusted integration boundary: the host must make
the inspector enumerate all relevant code and tests and make the test runner
actually execute them. The governor cannot independently verify callback
honesty or repository coverage.

## Gating host actions

Route every agent-proposed host/tool action through `execute_action`; do not
call tool executors directly. Actions are denied by default unless their exact
lowercase ID appears in `allowed_actions`. Destructive IDs containing parts
such as `kill`, `self_delete`, `delete`, `terminate`, `shutdown`, `erase`, or
`wipe` are always held, even if configured. Code changes must use `apply_task`
so inspection and tests cannot be skipped.

```python
governor = Governor(
    "tasking-agent.sqlite3",
    allowed_organizations=("example-org",),
    allowed_scopes=("tasking agent maintenance",),
    allowed_actions=("read_file", "search", "inspect_code", "run_tests"),
)

result = governor.execute_action(
    "research-agent",
    "read_file",
    "Read tasking agent maintenance instructions",
    organization_id="example-org",
    scope="tasking agent maintenance",
    execute=lambda: host_read_file("README.md"),
)
```

Denied actions are audited and their executor is not called. Successful actions
are precharged and audited as well. This is an enforcement point only when the
hosting application routes **all** agent tool calls through it; direct host
tool access, deceptive action callbacks, and actions outside the configured
IDs are not controlled by this library. The host must also authenticate the
organization, choose the correct scope, and map each action ID to its intended
operation.

The query limit defaults to 512 tokens and the retrieved-context limit to 2048.
Oversized queries are held as `query_token_limit`; retrieved chunks are ranked
by query-term overlap, and only whole chunks that fit the context budget are
sent to generation. A tokenizer can be supplied as `token_counter`; it must
return a non-negative integer. Without one, the governor uses a clearly labeled
rough estimate of one token per four UTF-8 bytes. That estimate is not a model
tokenizer and may differ materially from provider billing. The input count
measures query plus selected chunk text, not hidden system prompts or adapter
formatting.

Each governed request is recorded in SQLite's `token_usage` table. Generated
requests include input/output counts, and exact-cache hits report the saved
counts from the original generation where available. Retrieve totals in code
with `governor.token_usage_summary()` or directly from SQLite. The table labels
counting method, and cache hits with older/missing measurements have unknown
savings rather than invented counts.

The overlap counts are round-tripped through four radix parsing cycles (bases
2, 10, 12, and 60) before threshold checks. These cycles verify the arithmetic
representation, not the underlying facts. Lexical matching can still miss
paraphrases, allow semantically false text with enough word overlap, or reject
relevant queries that use different vocabulary. This is a conservative filter,
not a factuality guarantee. The fourth otherwise-eligible request within
300 seconds is held. Base-60 also names the per-agent failure breaker threshold;
it is 60 consecutive failed generations/citation checks, not a radix-based
semantic judgment.

Retrieval and generation exceptions become audited holds
(`retrieval_error`/`generation_error`). The exact cache is populated only after
the overlap check passes. Cache versioning is the adapter's responsibility.
The audit log stores a decision reason, not the query, cache key, or a request
fingerprint. `Governor.verify_chain()` checks the stored entries for tampering.
The chain is checked every 60 governed requests; a failed check sets the global
restriction flag.

## Operator kill switch

The switch is implemented separately from the request governor. It restricts
new governed requests until an operator explicitly refreshes it:

```sh
python -m mathmesh_governor --db tasking-agent.sqlite3 pause
python -m mathmesh_governor --db tasking-agent.sqlite3 status
python -m mathmesh_governor --db tasking-agent.sqlite3 refresh
python -m mathmesh_governor --db tasking-agent.sqlite3 reset-agent --agent research-agent
```

`pause` and `refresh` are trusted operator actions, not an authenticated network
API. Restriction state is persisted in the same SQLite database. An agent is
also held after 60 consecutive generation or citation failures. The count is
cleared by a successful grounded generation; a tripped breaker requires the
operator `reset-agent` action above.

## Base conversion and workload sizing

`base_math.py` parses and converts integer numerals in bases 2, 10, 12, and 60.
Base 12 uses `A` and `B` for ten and eleven. Base 60 is written as colon-
separated decimal digits, e.g. `1:02:03` = 3723 decimal.

```python
from base_math import convert_integer, parse_integer

decimal_value = parse_integer("1:02:03", 60)
base_twelve = convert_integer("101101", 2, 12)
```

`workload_limits.py` implements the conservative buffer, parallel-task, and
task-size recommendations:

```sh
python workload_limits.py 2048 --json
```

These are recommendations for callers to apply to their own scheduler; the RAG
governor does not create or schedule background tasks.

## Limits

This lab control plane is not a production security system. N-gram overlap is
not a truth check, and the governor does not defend against prompt injection,
secrets in source data, or untrusted identity provisioning. SQLite and the
operator CLI are intended for a trusted, single-node deployment.

## Tests

```sh
python -m unittest discover -s tests -v
```
