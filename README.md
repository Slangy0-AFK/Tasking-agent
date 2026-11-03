# Tasking-agent

> **EXPERIMENTAL — TESTING ONLY. NOT PRODUCTION READY.**
>
> This is a control-plane prototype. Current validation consists of local,
> deterministic tests and fixtures for experimentation.

A small, single-node RAG control plane. The caller supplies `retrieve(query)`,
`generate(query, chunks)`, and `version()`; the deterministic governor applies
fixed gates and records every release or hold in a SQLite hash chain.

## What this prototype helps with

The prototype implements and tests these controls:

- **Request boundaries:** exact organization/scope allowlists, noise checks,
  rate limits, and fail-closed holds.
- **Source grounding:** query/source alignment and answer/chunk word-overlap
  checks to filter responses with insufficient overlap against supplied sources.
- **Tool and code-change gates:** unknown actions are denied; selected
  destructive action IDs are always held; allowlisted actions require approval
  by default. Code changes use a prepared patch, test that patch, require
  approval bound to its digest, and apply the same bytes.
- **Resource controls:** query/context limits, token-use estimates, exact-answer
  caching, precharged spend, request throttling, and a per-agent failure
  breaker can limit some cost and runaway-work patterns.
- **Operational traceability:** JSON/CSV audit reports cover governed and
  operator events, decision reasons, token totals, and hash-chain verification.
- **Numeric utilities:** base conversion and workload-limit calculations are
  tested as arithmetic utilities.

## Requirements

Python 3.10 or later. There are no third-party dependencies.

## Use the governor

```python
from governor import Governor

def count_tokens(text: str) -> int:
    # Replace with the tokenizer matching the model used by your adapter.
    return len(text.split())

def verify_host_approval(
    token: str,
    request_id: str,
    agent_id: str,
    action: str,
    organization_id: str,
    scope: str,
    request: str,
    evidence_sha256: str,
) -> bool:
    # Delegate to the host's authenticated, one-time approval service.
    return approval_service.verify(
        token, request_id, agent_id, action, organization_id,
        scope, request, evidence_sha256
    ) is True

governor = Governor(
    "tasking-agent.sqlite3",
    token_counter=count_tokens,
    max_query_tokens=512,
    max_context_tokens=2048,
    allowed_organizations=("example-org",),
    allowed_scopes=("tasking agent maintenance",),
    approval_verifier=verify_host_approval,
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
    approval="one-time-token-from-approval-service",
    prepare_change=prepare_change_in_isolated_worktree,
    inspect_code=inspect_relevant_code,
    run_tests=run_relevant_tests,
    apply=apply_code_change,
)
```

`inspect_code(scope, request)` must return the inspected file paths.
`prepare_change(scope, request, inspected_files)` must produce the exact patch
as bytes. `run_tests(scope, request, inspected_files, prepared_change)` must
test those exact bytes in an isolated worktree and return the literal `True`.
The approval verifier receives a SHA-256 digest of the patch; it must validate
a short-lived, single-use approval bound to the request ID, agent, action,
organization, scope, request text, and digest. `apply` receives the same patch
bytes. Empty inspection results, malformed patches, missing/invalid approval,
exceptions, or failed tests prevent application. The patch digest, inspected
paths, and test result are included in the audit record. The callbacks and
approval verifier remain trusted host components; the governor cannot prove
they inspect the entire repository, test the exact patch, or authenticate the
approver.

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
    approval_verifier=verify_host_approval,
)

result = governor.execute_action(
    "research-agent",
    "read_file",
    "Read tasking agent maintenance instructions",
    organization_id="example-org",
    scope="tasking agent maintenance",
    arguments={"path": "README.md"},
    approval="one-time-token-from-approval-service",
    execute=lambda arguments: host_read_file(arguments["path"]),
)
```

Denied actions are audited and their executor is not called. Successful actions
are precharged and audited as well. This is an enforcement point only when the
hosting application routes **all** agent tool calls through it; direct host
tool access, deceptive action callbacks, and actions outside the configured
IDs are not controlled by this library. The host must also authenticate the
organization, choose the correct scope, and map each action ID to its intended
operation. By default, every allowlisted action requires approval; an operator
may explicitly narrow `approval_required_actions`, but should only do so for
reviewed, read-only actions. The approval token is never written to the audit
log. Arguments must be JSON serializable and no larger than 16 KiB; the log
stores their digest, not their values.

The SQLite connections use WAL mode, a five-second busy timeout, and full
synchronous commits. Keep the database on a local filesystem; WAL is not
appropriate for network filesystems. These settings improve local durability
and contention handling but do not turn SQLite into a multi-node database.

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
API. Restriction state is persisted in the same SQLite database, and state
changes are recorded in the operator audit chain. An agent is also held after
60 consecutive generation or citation failures. The count is cleared by a
successful grounded generation; a tripped breaker requires the operator
`reset-agent` action above.

## Audit reporting

`Governor.audit_report()` returns a filtered, paginated report containing
governed release/hold events and operator pause, refresh, and breaker-reset
events. It includes decision reasons, event details, token totals, timestamps,
hash-chain values, and an overall `chain_valid` result:

```python
report = governor.audit_report(
    agent_id="research-agent",
    decision="hold",
    since=1760000000,
    limit=500,
    offset=0,
)
```

The operator CLI can print JSON or CSV:

```sh
python -m mathmesh_governor --db tasking-agent.sqlite3 audit-report --format json
python -m mathmesh_governor --db tasking-agent.sqlite3 audit-report --format csv --actor alice
```

Filters include agent, actor, request ID, decision (`release`, `hold`, or
`operator`), and Unix timestamp bounds. Reports include stored payload metadata,
but not full prompts, approval tokens, or raw action arguments; action and patch
argument digests are recorded instead. The report verifies both event chains.
The chain remains in the same SQLite database, and reports are not externally
signed or anchored.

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

## Tests

```sh
python -m unittest discover -s tests -v
```
