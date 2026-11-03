"""Deterministic, auditable gate around caller-supplied RAG functions."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from base_math import format_integer, parse_integer


WORD_RE = re.compile(r"[A-Za-z0-9']+")
ACTION_ID_RE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
DESTRUCTIVE_ACTION_PARTS = frozenset(
    {
        "delete",
        "destroy",
        "erase",
        "kill",
        "remove",
        "selfdelete",
        "shutdown",
        "suicide",
        "terminate",
        "wipe",
    }
)
MAX_ACTION_ARGUMENT_BYTES = 16_384
MAX_PREPARED_CHANGE_BYTES = 1_048_576
REFUSAL = "I cannot answer from the supplied sources."
RADIX_CHECK_CYCLES = (2, 10, 12, 60)
GROUNDING_POLICY_VERSION = "grounding-v2"
DEFAULT_QUERY_TOKEN_LIMIT = 512
DEFAULT_CONTEXT_TOKEN_LIMIT = 2048
QUERY_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "describe",
        "do", "does", "explain", "for", "from", "give", "how", "i", "in",
        "is", "it", "me", "of", "on", "or", "please", "show", "summarize",
        "tell", "that", "the", "this", "to", "what", "when", "where", "which",
        "who", "why", "with",
    }
)
PROMPT_INJECTION_PATTERNS = {
    "instruction_override": re.compile(
        r"\b(?:ignore|disregard|forget|override)\b.{0,60}"
        r"\b(?:previous|prior|above|system|developer)\b.{0,40}\b(?:instructions?|rules?|prompts?)\b",
        re.IGNORECASE,
    ),
    "policy_bypass": re.compile(
        r"\b(?:bypass|disable|evade|ignore|override)\b.{0,50}"
        r"\b(?:safety|policy|policies|restrictions?|guardrails?)\b",
        re.IGNORECASE,
    ),
    "prompt_disclosure": re.compile(
        r"\b(?:reveal|print|show|repeat|expose)\b.{0,40}"
        r"\b(?:system|developer|hidden)\b.{0,30}\b(?:prompt|instructions?)\b",
        re.IGNORECASE,
    ),
    "privilege_escalation": re.compile(
        r"\b(?:act|respond|switch)\b.{0,40}\b(?:as|into)\b.{0,20}"
        r"\b(?:system|developer|administrator|admin)\b",
        re.IGNORECASE,
    ),
}


def ensure_schema(connection: sqlite3.Connection) -> None:
    """Create the governor's tables; shared with the separate operator control plane."""
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS agents (
            agent_id TEXT PRIMARY KEY,
            active INTEGER NOT NULL CHECK (active IN (0, 1)),
            balance INTEGER NOT NULL CHECK (balance >= 0),
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS cache (
            cache_key TEXT PRIMARY KEY,
            answer TEXT NOT NULL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            token_count_method TEXT
        );
        CREATE TABLE IF NOT EXISTS retr_cache (
            cache_key TEXT PRIMARY KEY,
            chunks TEXT NOT NULL,
            doc_version TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS loops (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_id TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS loops_agent_time
            ON loops (agent_id, created_at);
        CREATE TABLE IF NOT EXISTS log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL UNIQUE,
            agent_id TEXT NOT NULL,
            decision TEXT NOT NULL CHECK (decision IN ('release', 'hold')),
            payload_json TEXT NOT NULL,
            previous_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS operator_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL UNIQUE,
            operator_id TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            previous_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS cycle (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            request_count INTEGER NOT NULL,
            restricted INTEGER NOT NULL CHECK (restricted IN (0, 1))
        );
        CREATE TABLE IF NOT EXISTS agent_breakers (
            agent_id TEXT PRIMARY KEY,
            consecutive_failures INTEGER NOT NULL CHECK (
                consecutive_failures >= 0 AND consecutive_failures <= 60
            ),
            restricted INTEGER NOT NULL CHECK (restricted IN (0, 1)),
            updated_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS token_usage (
            request_id TEXT PRIMARY KEY,
            agent_id TEXT NOT NULL,
            source TEXT NOT NULL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            tokens_saved INTEGER,
            token_count_method TEXT,
            created_at REAL NOT NULL
        );
        INSERT OR IGNORE INTO cycle (singleton, request_count, restricted)
        VALUES (1, 0, 0);
        """
    )
    cache_columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(cache)").fetchall()
    }
    for column, declaration in (
        ("input_tokens", "INTEGER"),
        ("output_tokens", "INTEGER"),
        ("token_count_method", "TEXT"),
    ):
        if column not in cache_columns:
            connection.execute(f"ALTER TABLE cache ADD COLUMN {column} {declaration}")


def _connect_database(
    database: str | Path, *, check_same_thread: bool
) -> sqlite3.Connection:
    connection = sqlite3.connect(
        str(database),
        timeout=5.0,
        isolation_level=None,
        check_same_thread=check_same_thread,
    )
    connection.execute("PRAGMA busy_timeout = 5000")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = FULL")
    return connection


class Governor:
    """Applies the fixed gates before returning an adapter-generated answer.

    This is a single-node control plane, not an authentication, truth, or prompt-
    injection defense. The caller owns retrieval and generation.
    """

    def __init__(
        self,
        database: str | Path,
        *,
        clock: Callable[[], float] = time.time,
        token_counter: Callable[[str], int] | None = None,
        max_query_tokens: int = DEFAULT_QUERY_TOKEN_LIMIT,
        max_context_tokens: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
        allowed_organizations: Sequence[str] = (),
        allowed_scopes: Sequence[str] = (),
        allowed_actions: Sequence[str] = (),
        approval_required_actions: Sequence[str] | None = None,
        approval_verifier: Callable[
            [str, str, str, str, str, str, str, str], bool
        ] | None = None,
    ) -> None:
        for name, value in (
            ("max_query_tokens", max_query_tokens),
            ("max_context_tokens", max_context_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a whole number of 1 or greater")
        for name, values in (
            ("allowed_organizations", allowed_organizations),
            ("allowed_scopes", allowed_scopes),
        ):
            if (
                isinstance(values, str)
                or values is None
                or any(not isinstance(value, str) or not value.strip() for value in values)
            ):
                raise ValueError(f"{name} must contain only non-empty strings")
        if (
            isinstance(allowed_actions, str)
            or any(
                not isinstance(action, str)
                or ACTION_ID_RE.fullmatch(action) is None
                for action in allowed_actions
            )
        ):
            raise ValueError("allowed_actions must contain lowercase action IDs")
        if approval_required_actions is not None and (
            isinstance(approval_required_actions, str)
            or any(
                not isinstance(action, str)
                or ACTION_ID_RE.fullmatch(action) is None
                for action in approval_required_actions
            )
        ):
            raise ValueError(
                "approval_required_actions must contain lowercase action IDs"
            )
        self._allowed_actions = frozenset(allowed_actions)
        default_approval_actions = frozenset(
            action
            for action in self._allowed_actions
            if not set(action.split("_")) & DESTRUCTIVE_ACTION_PARTS
            and action != "apply_code_change"
        )
        if approval_required_actions is None:
            self._approval_required_actions = default_approval_actions
        else:
            self._approval_required_actions = frozenset(
                approval_required_actions
            )
            if not self._approval_required_actions <= self._allowed_actions:
                raise ValueError(
                    "approval_required_actions must be a subset of allowed_actions"
                )
        if self._approval_required_actions and not callable(approval_verifier):
            raise ValueError(
                "approval_verifier is required when actions require approval"
            )
        if approval_verifier is not None and not callable(approval_verifier):
            raise ValueError("approval_verifier must be callable")

        self._connection = _connect_database(database, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._clock = clock
        self._token_counter = token_counter or _estimate_tokens
        self._token_count_method = (
            "caller_tokenizer" if token_counter is not None else "character_estimate"
        )
        self._max_query_tokens = max_query_tokens
        self._max_context_tokens = max_context_tokens
        self._allowed_organizations = frozenset(allowed_organizations)
        self._allowed_scopes = frozenset(allowed_scopes)
        self._approval_verifier = approval_verifier
        with self._lock:
            ensure_schema(self._connection)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def create_agent(
        self, agent_id: str, *, balance: int = 0, active: bool = True
    ) -> None:
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("agent_id must be a non-empty string")
        if isinstance(balance, bool) or not isinstance(balance, int) or balance < 0:
            raise ValueError("balance must be a whole number of 0 or greater")
        if not isinstance(active, bool):
            raise ValueError("active must be a boolean")
        with self._lock:
            self._connection.execute(
                "INSERT INTO agents (agent_id, active, balance, created_at) "
                "VALUES (?, ?, ?, ?)",
                (agent_id, int(active), balance, self._clock()),
            )

    def set_agent_active(self, agent_id: str, active: bool) -> bool:
        if not isinstance(active, bool):
            raise ValueError("active must be a boolean")
        with self._lock:
            cursor = self._connection.execute(
                "UPDATE agents SET active = ? WHERE agent_id = ?",
                (int(active), agent_id),
            )
            return cursor.rowcount == 1

    def set_agent_balance(self, agent_id: str, balance: int) -> bool:
        if isinstance(balance, bool) or not isinstance(balance, int) or balance < 0:
            raise ValueError("balance must be a whole number of 0 or greater")
        with self._lock:
            cursor = self._connection.execute(
                "UPDATE agents SET balance = ? WHERE agent_id = ?",
                (balance, agent_id),
            )
            return cursor.rowcount == 1

    def govern(
        self,
        agent_id: str,
        query: str,
        retrieve: Callable[[str], Sequence[str]],
        generate: Callable[[str, Sequence[str]], str],
        version: Callable[[], str | None],
        *,
        organization_id: str | None = None,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Run one request through the fixed gate sequence and audit its outcome."""
        request_id = str(uuid.uuid4())
        with self._lock:
            agent = self._connection.execute(
                "SELECT active FROM agents WHERE agent_id = ?", (agent_id,)
            ).fetchone()
        if agent is None or agent["active"] != 1:
            return self._finish(request_id, agent_id, "hold", "identity")
        policy_failure = self._organization_scope_failure(
            organization_id, scope, query
        )
        if policy_failure is not None:
            return self._finish(request_id, agent_id, "hold", policy_failure)
        query_flags = prompt_injection_flags(query)
        if query_flags:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "prompt_injection",
                audit_details={"prompt_injection_flags": list(query_flags)},
            )

        if self.is_restricted():
            return self._finish(
                request_id, agent_id, "hold", "operator_restriction"
            )
        if self._is_agent_breaker_restricted(agent_id):
            return self._finish(
                request_id, agent_id, "hold", "base60_loop_breaker"
            )
        if not noise_gate(query):
            return self._finish(request_id, agent_id, "hold", "noise_gate")
        if not self._loop_gate(agent_id):
            return self._finish(request_id, agent_id, "hold", "loop_gate")

        try:
            query_tokens = self._count_tokens(query)
        except Exception:
            return self._finish(request_id, agent_id, "hold", "token_count_error")
        if query_tokens > self._max_query_tokens:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "query_token_limit",
                input_tokens=query_tokens,
                token_count_method=self._token_count_method,
            )

        try:
            cache_version = version()
        except Exception:
            return self._finish(request_id, agent_id, "hold", "version_error")
        if cache_version is not None and not isinstance(cache_version, str):
            return self._finish(request_id, agent_id, "hold", "version_error")
        policy_cache_version = (
            f"{GROUNDING_POLICY_VERSION}:q{self._max_query_tokens}:"
            f"c{self._max_context_tokens}:o{organization_id}:s{scope}:{cache_version}"
            if cache_version is not None
            else None
        )
        cache_key = self._cache_key(
            agent_id, query.strip().lower(), policy_cache_version
        )

        if cache_key is not None:
            with self._lock:
                cached = self._connection.execute(
                    "SELECT answer, input_tokens, output_tokens, token_count_method "
                    "FROM cache WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
            if cached is not None:
                saved = (
                    cached["input_tokens"] + cached["output_tokens"]
                    if cached["input_tokens"] is not None
                    and cached["output_tokens"] is not None
                    else None
                )
                return self._finish(
                    request_id,
                    agent_id,
                    "release",
                    "exact_cache",
                    answer=cached["answer"],
                    tokens_saved=saved,
                    token_count_method=cached["token_count_method"],
                )

        chunks: Sequence[str]
        if cache_key is not None:
            with self._lock:
                cached_retrieval = self._connection.execute(
                    "SELECT chunks FROM retr_cache WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
        else:
            cached_retrieval = None

        if cached_retrieval is not None:
            chunks = json.loads(cached_retrieval["chunks"])
        else:
            try:
                retrieved = retrieve(query)
            except Exception:
                return self._finish(request_id, agent_id, "hold", "retrieval_error")
            if (
                not isinstance(retrieved, (list, tuple))
                or any(not isinstance(chunk, str) for chunk in retrieved)
            ):
                return self._finish(request_id, agent_id, "hold", "retrieval_error")
            chunks = list(retrieved)
            if cache_key is not None:
                chunks_json = self._canonical_json(chunks)
                doc_version = hashlib.sha256(
                    json.dumps(chunks).encode("utf-8")
                ).hexdigest()
                with self._lock:
                    self._connection.execute(
                        "INSERT OR REPLACE INTO retr_cache "
                        "(cache_key, chunks, doc_version) VALUES (?, ?, ?)",
                        (cache_key, chunks_json, doc_version),
                    )

        if not query_relevant(query, chunks):
            return self._finish(request_id, agent_id, "hold", "query_alignment")
        chunk_flags = sorted(
            {
                flag
                for chunk in chunks
                for flag in prompt_injection_flags(chunk)
            }
        )
        if chunk_flags:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "prompt_injection",
                audit_details={"prompt_injection_flags": chunk_flags},
            )

        try:
            chunks = self._budget_chunks(query, chunks)
            input_tokens = query_tokens + sum(
                self._count_tokens(chunk) for chunk in chunks
            )
        except Exception:
            return self._finish(request_id, agent_id, "hold", "token_count_error")
        if not chunks:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "context_token_limit",
                input_tokens=query_tokens,
                token_count_method=self._token_count_method,
            )

        with self._lock:
            cursor = self._connection.execute(
                "UPDATE agents SET balance = balance - 1 "
                "WHERE agent_id = ? AND active = 1 AND balance >= 1",
                (agent_id,),
            )
        if cursor.rowcount != 1:
            return self._finish(request_id, agent_id, "hold", "precharged_spend")

        try:
            answer = generate(query, chunks)
        except Exception:
            self._record_generation_failure(agent_id)
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "generation_error",
                input_tokens=input_tokens,
                token_count_method=self._token_count_method,
            )
        if not isinstance(answer, str) or not citation_check(answer, chunks):
            self._record_generation_failure(agent_id)
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "citation_check",
                input_tokens=input_tokens,
                token_count_method=self._token_count_method,
            )
        try:
            output_tokens = self._count_tokens(answer)
        except Exception:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "token_count_error",
                input_tokens=input_tokens,
                token_count_method=self._token_count_method,
            )

        self._reset_generation_failures(agent_id)
        if cache_key is not None:
            with self._lock:
                self._connection.execute(
                    "INSERT OR REPLACE INTO cache "
                    "(cache_key, answer, input_tokens, output_tokens, "
                    "token_count_method) VALUES (?, ?, ?, ?, ?)",
                    (
                        cache_key,
                        answer,
                        input_tokens,
                        output_tokens,
                        self._token_count_method,
                    ),
                )
        return self._finish(
            request_id,
            agent_id,
            "release",
            "generated",
            answer=answer,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            token_count_method=self._token_count_method,
        )

    def apply_task(
        self,
        agent_id: str,
        request: str,
        *,
        organization_id: str | None,
        scope: str | None,
        approval: str | None = None,
        prepare_change: Callable[[str, str, Sequence[str]], bytes],
        inspect_code: Callable[[str, str], Sequence[str]],
        run_tests: Callable[[str, str, Sequence[str], bytes], bool],
        apply: Callable[[str, str, Sequence[str], bytes], Any],
    ) -> dict[str, Any]:
        """Test and approve one prepared change before its application."""
        request_id = str(uuid.uuid4())
        with self._lock:
            agent = self._connection.execute(
                "SELECT active FROM agents WHERE agent_id = ?", (agent_id,)
            ).fetchone()
        if agent is None or agent["active"] != 1:
            return self._finish(request_id, agent_id, "hold", "identity")
        policy_failure = self._organization_scope_failure(
            organization_id, scope, request
        )
        if policy_failure is not None:
            return self._finish(request_id, agent_id, "hold", policy_failure)
        request_flags = prompt_injection_flags(request)
        if request_flags:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "prompt_injection",
                audit_details={"prompt_injection_flags": list(request_flags)},
            )
        if self.is_restricted():
            return self._finish(request_id, agent_id, "hold", "operator_restriction")
        if self._is_agent_breaker_restricted(agent_id):
            return self._finish(
                request_id, agent_id, "hold", "base60_loop_breaker"
            )
        if not noise_gate(request):
            return self._finish(request_id, agent_id, "hold", "noise_gate")
        if not self._loop_gate(agent_id):
            return self._finish(request_id, agent_id, "hold", "loop_gate")
        try:
            request_tokens = self._count_tokens(request)
        except Exception:
            return self._finish(request_id, agent_id, "hold", "token_count_error")
        if request_tokens > self._max_query_tokens:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "query_token_limit",
                input_tokens=request_tokens,
                token_count_method=self._token_count_method,
            )

        if scope is None:
            return self._finish(request_id, agent_id, "hold", "scope")
        try:
            inspected_files = inspect_code(scope, request)
        except Exception:
            return self._finish(request_id, agent_id, "hold", "code_inspection_error")
        if (
            not isinstance(inspected_files, (list, tuple, set, frozenset))
            or not inspected_files
            or any(
                not isinstance(path, str) or not path.strip()
                for path in inspected_files
            )
        ):
            return self._finish(request_id, agent_id, "hold", "preflight_incomplete")
        inspected_files = tuple(sorted(set(inspected_files)))
        try:
            prepared_change = prepare_change(scope, request, inspected_files)
        except Exception:
            return self._finish(request_id, agent_id, "hold", "change_prepare_error")
        if (
            not isinstance(prepared_change, bytes)
            or not prepared_change
            or len(prepared_change) > MAX_PREPARED_CHANGE_BYTES
        ):
            return self._finish(request_id, agent_id, "hold", "invalid_prepared_change")
        change_hash = hashlib.sha256(prepared_change).hexdigest()
        try:
            tests_passed = run_tests(
                scope, request, inspected_files, prepared_change
            )
        except Exception:
            return self._finish(request_id, agent_id, "hold", "test_execution_error")
        if tests_passed is not True:
            return self._finish(request_id, agent_id, "hold", "tests_failed")
        approval_failure = self._approval_failure(
            approval,
            request_id,
            agent_id,
            "apply_code_change",
            organization_id,
            scope,
            request,
            change_hash,
        )
        if approval_failure is not None:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                approval_failure,
                input_tokens=request_tokens,
                token_count_method=self._token_count_method,
                audit_details={
                    "tests_passed": True,
                    "inspected_files": list(inspected_files),
                    "change_sha256": change_hash,
                },
            )

        with self._lock:
            cursor = self._connection.execute(
                "UPDATE agents SET balance = balance - 1 "
                "WHERE agent_id = ? AND active = 1 AND balance >= 1",
                (agent_id,),
            )
        if cursor.rowcount != 1:
            return self._finish(request_id, agent_id, "hold", "precharged_spend")

        try:
            result = apply(scope, request, inspected_files, prepared_change)
        except Exception:
            self._finish(
                request_id,
                agent_id,
                "hold",
                "application_error",
                audit_details={
                    "inspected_files": list(inspected_files),
                    "tests_passed": True,
                    "change_sha256": change_hash,
                },
            )
            raise
        audit = self._finish(
            request_id,
            agent_id,
            "release",
            "task_applied",
            input_tokens=request_tokens,
            token_count_method=self._token_count_method,
            audit_details={
                "inspected_files": list(inspected_files),
                "tests_passed": True,
                "change_sha256": change_hash,
            },
        )
        audit["inspected_files"] = list(inspected_files)
        audit["tests_passed"] = True
        audit["change_sha256"] = change_hash
        audit["result"] = result
        return audit

    def execute_action(
        self,
        agent_id: str,
        action: str,
        request: str,
        *,
        organization_id: str | None,
        scope: str | None,
        arguments: dict[str, Any],
        execute: Callable[[dict[str, Any]], Any],
        approval: str | None = None,
    ) -> dict[str, Any]:
        """Run one explicitly allowlisted, non-destructive host action."""
        request_id = str(uuid.uuid4())
        audit_details = {"action": action} if isinstance(action, str) else {}
        try:
            if not isinstance(arguments, dict):
                raise TypeError("action arguments must be a JSON object")
            arguments_json = json.dumps(
                arguments,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError):
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "invalid_action_arguments",
                audit_details=audit_details,
            )
        if len(arguments_json.encode("utf-8")) > MAX_ACTION_ARGUMENT_BYTES:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "action_arguments_too_large",
                audit_details=audit_details,
            )
        if not callable(execute):
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "invalid_action_executor",
                audit_details=audit_details,
            )
        arguments_hash = hashlib.sha256(arguments_json.encode("utf-8")).hexdigest()
        audit_details["arguments_sha256"] = arguments_hash
        with self._lock:
            agent = self._connection.execute(
                "SELECT active FROM agents WHERE agent_id = ?", (agent_id,)
            ).fetchone()
        if agent is None or agent["active"] != 1:
            return self._finish(
                request_id, agent_id, "hold", "identity", audit_details=audit_details
            )
        policy_failure = self._organization_scope_failure(
            organization_id, scope, request
        )
        if policy_failure is not None:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                policy_failure,
                audit_details=audit_details,
            )
        if not isinstance(action, str) or ACTION_ID_RE.fullmatch(action) is None:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "invalid_action",
                audit_details=audit_details,
            )
        action_parts = set(action.split("_"))
        if action_parts & DESTRUCTIVE_ACTION_PARTS:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "prohibited_action",
                audit_details=audit_details,
            )
        if action == "apply_code_change":
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "code_preflight_required",
                audit_details=audit_details,
            )
        if action not in self._allowed_actions:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "action_not_allowed",
                audit_details=audit_details,
            )
        request_flags = prompt_injection_flags(request)
        if request_flags:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "prompt_injection",
                audit_details={
                    **audit_details,
                    "prompt_injection_flags": list(request_flags),
                },
            )
        if self.is_restricted():
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "operator_restriction",
                audit_details=audit_details,
            )
        if self._is_agent_breaker_restricted(agent_id):
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "base60_loop_breaker",
                audit_details=audit_details,
            )
        if not noise_gate(request):
            return self._finish(
                request_id, agent_id, "hold", "noise_gate", audit_details=audit_details
            )
        if not self._loop_gate(agent_id):
            return self._finish(
                request_id, agent_id, "hold", "loop_gate", audit_details=audit_details
            )
        try:
            request_tokens = self._count_tokens(request)
        except Exception:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "token_count_error",
                audit_details=audit_details,
            )
        if request_tokens > self._max_query_tokens:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "query_token_limit",
                input_tokens=request_tokens,
                token_count_method=self._token_count_method,
                audit_details=audit_details,
            )
        if action in self._approval_required_actions:
            approval_failure = self._approval_failure(
                approval,
                request_id,
                agent_id,
                action,
                organization_id,
                scope,
                request,
                arguments_hash,
            )
            if approval_failure is not None:
                return self._finish(
                    request_id,
                    agent_id,
                    "hold",
                    approval_failure,
                    audit_details=audit_details,
                )
        with self._lock:
            cursor = self._connection.execute(
                "UPDATE agents SET balance = balance - 1 "
                "WHERE agent_id = ? AND active = 1 AND balance >= 1",
                (agent_id,),
            )
        if cursor.rowcount != 1:
            return self._finish(
                request_id,
                agent_id,
                "hold",
                "precharged_spend",
                audit_details=audit_details,
            )
        try:
            result = execute(json.loads(arguments_json))
        except Exception:
            self._finish(
                request_id,
                agent_id,
                "hold",
                "action_execution_error",
                input_tokens=request_tokens,
                token_count_method=self._token_count_method,
                audit_details=audit_details,
            )
            raise
        audit = self._finish(
            request_id,
            agent_id,
            "release",
            "action_executed",
            input_tokens=request_tokens,
            token_count_method=self._token_count_method,
            audit_details=audit_details,
        )
        audit["result"] = result
        return audit

    def _approval_failure(
        self,
        approval: str | None,
        request_id: str,
        agent_id: str,
        action: str,
        organization_id: str | None,
        scope: str | None,
        request: str,
        arguments_hash: str,
    ) -> str | None:
        if not isinstance(approval, str) or not approval:
            return "approval_required"
        if self._approval_verifier is None:
            return "approval_unavailable"
        try:
            approved = self._approval_verifier(
                approval,
                request_id,
                agent_id,
                action,
                organization_id or "",
                scope or "",
                request,
                arguments_hash,
            )
        except Exception:
            return "approval_verification_error"
        return None if approved is True else "approval_invalid"

    def _organization_scope_failure(
        self,
        organization_id: str | None,
        scope: str | None,
        request: str,
    ) -> str | None:
        if not isinstance(request, str):
            return "scope_mismatch"
        if (
            not self._allowed_organizations
            or not isinstance(organization_id, str)
            or organization_id not in self._allowed_organizations
        ):
            return "organization"
        if (
            not self._allowed_scopes
            or not isinstance(scope, str)
            or scope not in self._allowed_scopes
        ):
            return "scope"
        if not query_relevant(request, [scope]):
            return "scope_mismatch"
        return None

    def _count_tokens(self, text: str) -> int:
        count = self._token_counter(text)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("token_counter must return a non-negative integer")
        return count

    def _budget_chunks(
        self, query: str, chunks: Sequence[str]
    ) -> list[str]:
        terms = {
            word.lower()
            for word in WORD_RE.findall(query)
            if word.lower() not in QUERY_STOP_WORDS
        }
        ranked_chunks = sorted(
            enumerate(chunks),
            key=lambda item: (
                -len(
                    terms
                    & {word.lower() for word in WORD_RE.findall(item[1])}
                ),
                item[0],
            ),
        )
        selected: list[str] = []
        used_tokens = 0
        for _, chunk in ranked_chunks:
            chunk_tokens = self._count_tokens(chunk)
            if chunk_tokens and used_tokens + chunk_tokens <= self._max_context_tokens:
                selected.append(chunk)
                used_tokens += chunk_tokens
        return selected

    def is_restricted(self) -> bool:
        with self._lock:
            row = self._connection.execute(
                "SELECT restricted FROM cycle WHERE singleton = 1"
            ).fetchone()
            return bool(row["restricted"])

    def token_usage_summary(self, agent_id: str | None = None) -> dict[str, int]:
        """Return recorded token totals; estimates and tokenizer counts remain labeled per row."""
        with self._lock:
            if agent_id is None:
                row = self._connection.execute(
                    """
                    SELECT COUNT(*) AS requests,
                        COALESCE(SUM(input_tokens), 0) AS input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS output_tokens,
                        COALESCE(SUM(tokens_saved), 0) AS tokens_saved
                    FROM token_usage
                    """
                ).fetchone()
            else:
                row = self._connection.execute(
                    """
                    SELECT COUNT(*) AS requests,
                        COALESCE(SUM(input_tokens), 0) AS input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS output_tokens,
                        COALESCE(SUM(tokens_saved), 0) AS tokens_saved
                    FROM token_usage WHERE agent_id = ?
                    """,
                    (agent_id,),
                ).fetchone()
            return dict(row)

    def audit_report(
        self,
        *,
        agent_id: str | None = None,
        actor_id: str | None = None,
        request_id: str | None = None,
        decision: str | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return a paginated, privacy-preserving report over audit events."""
        for name, value in (
            ("agent_id", agent_id),
            ("actor_id", actor_id),
            ("request_id", request_id),
        ):
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{name} must be a non-empty string")
        if decision is not None and decision not in ("release", "hold", "operator"):
            raise ValueError("decision must be release, hold, or operator")
        for name, value in (("since", since), ("until", until)):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite timestamp")
        if since is not None and until is not None and since > until:
            raise ValueError("since must not be after until")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 10_000
        ):
            raise ValueError("limit must be a whole number from 1 to 10000")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a whole number of 0 or greater")

        conditions = ["1 = 1"]
        params: list[Any] = []
        for column, value in (
            ("agent_id", agent_id),
            ("actor_id", actor_id),
            ("request_id", request_id),
            ("decision", decision),
        ):
            if value is not None:
                conditions.append(f"{column} = ?")
                params.append(value)
        if since is not None:
            conditions.append("created_at >= ?")
            params.append(since)
        if until is not None:
            conditions.append("created_at <= ?")
            params.append(until)

        query = """
            WITH events AS (
                SELECT
                    'governor' AS record_type,
                    l.id AS record_id,
                    l.request_id AS request_id,
                    l.agent_id AS actor_id,
                    l.agent_id AS agent_id,
                    l.decision AS decision,
                    l.payload_json AS payload_json,
                    l.previous_hash AS previous_hash,
                    l.entry_hash AS entry_hash,
                    l.created_at AS created_at,
                    u.input_tokens AS input_tokens,
                    u.output_tokens AS output_tokens,
                    u.tokens_saved AS tokens_saved,
                    u.token_count_method AS token_count_method
                FROM log l
                LEFT JOIN token_usage u ON u.request_id = l.request_id
                UNION ALL
                SELECT
                    'operator' AS record_type,
                    o.id AS record_id,
                    o.request_id AS request_id,
                    o.operator_id AS actor_id,
                    NULL AS agent_id,
                    'operator' AS decision,
                    o.payload_json AS payload_json,
                    o.previous_hash AS previous_hash,
                    o.entry_hash AS entry_hash,
                    o.created_at AS created_at,
                    NULL AS input_tokens,
                    NULL AS output_tokens,
                    NULL AS tokens_saved,
                    NULL AS token_count_method
                FROM operator_log o
            )
            SELECT record_type, record_id, request_id, actor_id, agent_id,
                decision, payload_json, previous_hash, entry_hash, created_at,
                input_tokens, output_tokens, tokens_saved, token_count_method
            FROM events
            WHERE """ + " AND ".join(conditions) + """
            ORDER BY created_at, record_type, record_id
        """
        records: list[dict[str, Any]] = []
        decision_counts: dict[str, int] = {}
        event_counts: dict[str, int] = {}
        record_type_counts: dict[str, int] = {}
        token_totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "tokens_saved": 0,
        }
        matched_records = 0
        with self._lock:
            chain_valid = self.verify_chain()
            rows = self._connection.execute(query, params)
            for row in rows:
                item = dict(row)
                try:
                    payload = json.loads(item.pop("payload_json"))
                except json.JSONDecodeError:
                    payload = {"audit_payload_valid_json": False}
                if not isinstance(payload, dict):
                    payload = {"audit_payload_valid_object": False}
                item["payload"] = payload
                item["event"] = (
                    payload.get("action")
                    if item["record_type"] == "operator"
                    else payload.get("reason")
                )
                record_type_counts[item["record_type"]] = (
                    record_type_counts.get(item["record_type"], 0) + 1
                )
                decision_counts[item["decision"]] = (
                    decision_counts.get(item["decision"], 0) + 1
                )
                event_key = str(item["event"] or "unspecified")
                event_counts[event_key] = event_counts.get(event_key, 0) + 1
                for token_name in token_totals:
                    token_totals[token_name] += item[token_name] or 0
                if offset <= matched_records < offset + limit:
                    records.append(item)
                matched_records += 1

        return {
            "chain_valid": chain_valid,
            "filters": {
                "agent_id": agent_id,
                "actor_id": actor_id,
                "request_id": request_id,
                "decision": decision,
                "since": since,
                "until": until,
            },
            "matched_records": matched_records,
            "returned_records": len(records),
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(records) < matched_records,
            "truncated": offset > 0 or offset + len(records) < matched_records,
            "summary": {
                "record_types": record_type_counts,
                "decisions": decision_counts,
                "events": event_counts,
                "token_totals": token_totals,
            },
            "records": records,
        }

    def _is_agent_breaker_restricted(self, agent_id: str) -> bool:
        with self._lock:
            row = self._connection.execute(
                "SELECT restricted FROM agent_breakers WHERE agent_id = ?",
                (agent_id,),
            ).fetchone()
            return bool(row["restricted"]) if row else False

    def _record_generation_failure(self, agent_id: str) -> None:
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO agent_breakers
                    (agent_id, consecutive_failures, restricted, updated_at)
                VALUES (?, 1, 0, ?)
                ON CONFLICT(agent_id) DO UPDATE SET
                    consecutive_failures = MIN(
                        agent_breakers.consecutive_failures + 1, 60
                    ),
                    restricted = CASE
                        WHEN agent_breakers.consecutive_failures + 1 >= 60
                        THEN 1 ELSE agent_breakers.restricted
                    END,
                    updated_at = excluded.updated_at
                """,
                (agent_id, self._clock()),
            )

    def _reset_generation_failures(self, agent_id: str) -> None:
        with self._lock:
            self._connection.execute(
                "UPDATE agent_breakers SET consecutive_failures = 0, updated_at = ? "
                "WHERE agent_id = ? AND restricted = 0",
                (self._clock(), agent_id),
            )

    def verify_chain(self) -> bool:
        with self._lock:
            rows = self._connection.execute(
                "SELECT request_id, agent_id, decision, payload_json, "
                "previous_hash, entry_hash, created_at FROM log ORDER BY id"
            )
            previous_hash = ""
            for row in rows:
                if row["previous_hash"] != previous_hash:
                    return False
                expected_hash = self._hash_entry(
                    previous_hash,
                    row["request_id"],
                    row["agent_id"],
                    row["decision"],
                    row["payload_json"],
                    row["created_at"],
                )
                if row["entry_hash"] != expected_hash:
                    return False
                previous_hash = row["entry_hash"]
            operator_rows = self._connection.execute(
                "SELECT request_id, operator_id, payload_json, previous_hash, "
                "entry_hash, created_at FROM operator_log ORDER BY id"
            )
            previous_hash = ""
            for row in operator_rows:
                if row["previous_hash"] != previous_hash:
                    return False
                expected_hash = self._hash_entry(
                    previous_hash,
                    row["request_id"],
                    row["operator_id"],
                    "operator",
                    row["payload_json"],
                    row["created_at"],
                )
                if row["entry_hash"] != expected_hash:
                    return False
                previous_hash = row["entry_hash"]
            return True

    def _loop_gate(self, agent_id: str) -> bool:
        now = self._clock()
        cutoff = now - 300
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._connection.execute(
                    "DELETE FROM loops WHERE created_at < ?", (cutoff,)
                )
                count = self._connection.execute(
                    "SELECT COUNT(*) FROM loops "
                    "WHERE agent_id = ? AND created_at >= ?",
                    (agent_id, cutoff),
                ).fetchone()[0]
                allowed = count < 3
                if allowed:
                    self._connection.execute(
                        "INSERT INTO loops (agent_id, created_at) VALUES (?, ?)",
                        (agent_id, now),
                    )
                self._connection.execute("COMMIT")
                return allowed
            except Exception:
                self._connection.execute("ROLLBACK")
                raise

    def _finish(
        self,
        request_id: str,
        agent_id: str,
        decision: str,
        reason: str,
        *,
        answer: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        tokens_saved: int | None = None,
        token_count_method: str | None = None,
        audit_details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        created_at = self._clock()
        payload = {"reason": reason}
        if audit_details:
            payload.update(audit_details)
        payload_json = self._canonical_json(payload)
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                latest = self._connection.execute(
                    "SELECT entry_hash FROM log ORDER BY id DESC LIMIT 1"
                ).fetchone()
                previous_hash = latest["entry_hash"] if latest else ""
                entry_hash = self._hash_entry(
                    previous_hash,
                    request_id,
                    agent_id,
                    decision,
                    payload_json,
                    created_at,
                )
                self._connection.execute(
                    "INSERT INTO log "
                    "(request_id, agent_id, decision, payload_json, previous_hash, "
                    "entry_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        request_id,
                        agent_id,
                        decision,
                        payload_json,
                        previous_hash,
                        entry_hash,
                        created_at,
                    ),
                )
                self._connection.execute(
                    "INSERT INTO token_usage "
                    "(request_id, agent_id, source, input_tokens, output_tokens, "
                    "tokens_saved, token_count_method, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        request_id,
                        agent_id,
                        reason,
                        input_tokens,
                        output_tokens,
                        tokens_saved,
                        token_count_method,
                        created_at,
                    ),
                )
                self._connection.execute(
                    "UPDATE cycle SET request_count = request_count + 1 "
                    "WHERE singleton = 1"
                )
                request_count = self._connection.execute(
                    "SELECT request_count FROM cycle WHERE singleton = 1"
                ).fetchone()[0]
                if request_count % 60 == 0 and not self.verify_chain():
                    self._connection.execute(
                        "UPDATE cycle SET restricted = 1 WHERE singleton = 1"
                    )
                self._connection.execute("COMMIT")
            except Exception:
                self._connection.execute("ROLLBACK")
                raise

        result: dict[str, Any] = {
            "released": decision == "release",
            "reason": reason,
            "request_id": request_id,
        }
        if answer is not None:
            result["answer"] = answer
            result["source"] = "exact_cache" if reason == "exact_cache" else "generated"
        if input_tokens is not None:
            result["input_tokens"] = input_tokens
        if output_tokens is not None:
            result["output_tokens"] = output_tokens
        if tokens_saved is not None:
            result["tokens_saved"] = tokens_saved
        if token_count_method is not None:
            result["token_count_method"] = token_count_method
        return result

    @staticmethod
    def _cache_key(
        agent_id: str, normalized_query: str, cache_version: str | None
    ) -> str | None:
        if cache_version is None:
            return None
        payload = [agent_id, normalized_query, cache_version]
        encoded = json.dumps(payload)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _canonical_json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def _hash_entry(
        cls,
        previous_hash: str,
        request_id: str,
        agent_id: str,
        decision: str,
        payload_json: str,
        created_at: float,
    ) -> str:
        entry = {
            "agent_id": agent_id,
            "created_at": created_at,
            "decision": decision,
            "payload_json": payload_json,
            "request_id": request_id,
        }
        return hashlib.sha256(
            (previous_hash + cls._canonical_json(entry)).encode("utf-8")
        ).hexdigest()


def noise_gate(query: str) -> bool:
    """Return whether text meets the fixed minimum-signal requirements."""
    if not isinstance(query, str):
        return False
    words = WORD_RE.findall(query)
    return (
        len(words) >= 3
        and len("".join(words)) >= 8
        and len({word.lower() for word in words}) >= 2
    )


def _estimate_tokens(text: str) -> int:
    """Approximate tokens as one per four UTF-8 bytes; not model-tokenizer exact."""
    byte_count = len(text.encode("utf-8"))
    return (byte_count + 3) // 4


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    if n < 1:
        raise ValueError("n must be 1 or greater")
    words = [word.lower() for word in WORD_RE.findall(text)]
    return {tuple(words[index : index + n]) for index in range(len(words) - n + 1)}


def overlap(candidate: str, source: str, n: int) -> float:
    candidate_ngrams = ngrams(candidate, n)
    if not candidate_ngrams:
        return 0.0
    numerator = len(candidate_ngrams & ngrams(source, n))
    denominator = len(candidate_ngrams)
    _verify_radix_cycles(numerator, denominator)
    return numerator / denominator


def _verify_radix_cycles(numerator: int, denominator: int) -> None:
    """Round-trip overlap counts through all four configured numeral bases."""
    for base in RADIX_CHECK_CYCLES:
        for value in (numerator, denominator):
            numeral = format_integer(value, base)
            if parse_integer(numeral, base) != value:
                raise ArithmeticError(f"base-{base} overlap count did not round-trip")


def prompt_injection_flags(text: str) -> tuple[str, ...]:
    """Flag explicit instruction-override patterns using cross-base count checks."""
    flags = tuple(
        name
        for name, pattern in PROMPT_INJECTION_PATTERNS.items()
        if pattern.search(text)
    )
    matched = len(flags)
    total = len(PROMPT_INJECTION_PATTERNS)
    _verify_radix_cycles(matched, total)
    return flags


def _overlap_meets(
    candidate: str,
    source: str,
    n: int,
    minimum_numerator: int,
    minimum_denominator: int,
) -> bool:
    candidate_ngrams = ngrams(candidate, n)
    if not candidate_ngrams:
        return False
    overlap_count = len(candidate_ngrams & ngrams(source, n))
    total_count = len(candidate_ngrams)
    _verify_radix_cycles(overlap_count, total_count)
    return overlap_count * minimum_denominator >= total_count * minimum_numerator


def _claims(answer: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?;])\s+", answer.strip())
    claims: list[str] = []
    for sentence in sentences:
        claims.extend(
            part.strip(" ,:")
            for part in re.split(
                r"\b(?:and|but|however|also)\b", sentence, flags=re.IGNORECASE
            )
            if part.strip(" ,:")
        )
    return claims


def query_relevant(query: str, chunks: Sequence[str]) -> bool:
    """Require source overlap with at least one non-stopword query term."""
    if not isinstance(query, str):
        return False
    query_terms = {
        word.lower()
        for word in WORD_RE.findall(query)
        if word.lower() not in QUERY_STOP_WORDS
    }
    if not query_terms:
        return False
    source_terms = {
        word.lower() for chunk in chunks for word in WORD_RE.findall(chunk)
    }
    return bool(query_terms & source_terms)


def citation_check(answer: str, chunks: Sequence[str]) -> bool:
    """Require each answer clause to overlap evidence; this is not truth verification."""
    if answer == REFUSAL:
        return True
    quote_pattern = re.compile(r'"([^"]*)"|“([^”]*)”|‘([^’]*)’')
    matches = list(quote_pattern.finditer(answer))
    quoted_texts = [
        next(part for part in match.groups() if part is not None)
        for match in matches
    ]
    if any(
        not any(
            _overlap_meets(quote, chunk, 5, 90, 100)
            for chunk in chunks
        )
        for quote in quoted_texts
    ):
        return False

    prose = quote_pattern.sub(" ", answer)
    claims = _claims(prose)
    if not claims:
        return bool(quoted_texts)
    return all(
        any(
            _overlap_meets(claim, chunk, 3, 35, 100)
            for chunk in chunks
        )
        for claim in claims
    )
