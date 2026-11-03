"""Operator-side kill switch for the SQLite governor."""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from governor import Governor, _connect_database, ensure_schema


class MathMeshGovernor:
    """Controls the persisted global restriction flag for a governor database."""

    def __init__(self, database: str | Path) -> None:
        self._database = database
        self._connection = _connect_database(database, check_same_thread=True)
        self._connection.row_factory = sqlite3.Row
        ensure_schema(self._connection)

    def pause(self, operator_id: str = "local-operator") -> None:
        """Stop new governed requests from passing the operator-restriction gate."""
        self._run_operator_change(
            operator_id,
            "pause",
            {"restricted": True},
            lambda: self._connection.execute(
                "UPDATE cycle SET restricted = 1 WHERE singleton = 1"
            ),
        )

    def refresh(self, operator_id: str = "local-operator") -> None:
        """Operator action to clear the global restriction flag."""
        self._run_operator_change(
            operator_id,
            "refresh",
            {"restricted": False},
            lambda: self._connection.execute(
                "UPDATE cycle SET restricted = 0 WHERE singleton = 1"
            ),
        )

    def reset_agent_breaker(
        self, agent_id: str, operator_id: str = "local-operator"
    ) -> bool:
        """Operator action to clear one agent's Base-60 failure breaker."""
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        self._validate_operator_id(operator_id)
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            cursor = self._connection.execute(
                """
                UPDATE agent_breakers
                SET consecutive_failures = 0, restricted = 0, updated_at = ?
                WHERE agent_id = ?
                """,
                (time.time(), agent_id),
            )
            result = cursor.rowcount == 1
            self._append_operator_event(
                operator_id,
                "reset_agent_breaker",
                {"target_agent_id": agent_id, "reset": result},
            )
            self._connection.execute("COMMIT")
        except Exception:
            self._connection.execute("ROLLBACK")
            raise
        return result

    def _run_operator_change(
        self,
        operator_id: str,
        action: str,
        details: dict[str, Any],
        change: Callable[[], Any],
    ) -> None:
        self._validate_operator_id(operator_id)
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            change()
            self._append_operator_event(operator_id, action, details)
            self._connection.execute("COMMIT")
        except Exception:
            self._connection.execute("ROLLBACK")
            raise

    def _append_operator_event(
        self, operator_id: str, action: str, details: dict[str, Any]
    ) -> None:
        request_id = str(uuid.uuid4())
        created_at = time.time()
        payload_json = Governor._canonical_json({"action": action, **details})
        latest = self._connection.execute(
            "SELECT entry_hash FROM operator_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
        previous_hash = latest["entry_hash"] if latest else ""
        entry_hash = Governor._hash_entry(
            previous_hash,
            request_id,
            operator_id,
            "operator",
            payload_json,
            created_at,
        )
        self._connection.execute(
            "INSERT INTO operator_log "
            "(request_id, operator_id, payload_json, previous_hash, entry_hash, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                request_id,
                operator_id,
                payload_json,
                previous_hash,
                entry_hash,
                created_at,
            ),
        )

    @staticmethod
    def _validate_operator_id(operator_id: str) -> None:
        if (
            not isinstance(operator_id, str)
            or not operator_id.strip()
            or len(operator_id) > 256
            or "\n" in operator_id
            or "\r" in operator_id
        ):
            raise ValueError("operator_id must be a non-empty single-line string")

    def is_restricted(self) -> bool:
        row = self._connection.execute(
            "SELECT restricted FROM cycle WHERE singleton = 1"
        ).fetchone()
        return bool(row[0])

    def audit_report(self, **filters: Any) -> dict[str, Any]:
        auditor = Governor(self._database)
        try:
            return auditor.audit_report(**filters)
        finally:
            auditor.close()

    def close(self) -> None:
        self._connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Control the Tasking-agent kill switch.")
    parser.add_argument("--db", default="tasking-agent.sqlite3", help="SQLite database path")
    parser.add_argument(
        "action",
        choices=("pause", "refresh", "status", "reset-agent", "audit-report"),
    )
    parser.add_argument("--agent", help="agent ID for reset-agent")
    parser.add_argument("--operator", default=getpass.getuser())
    parser.add_argument("--actor", help="filter audit report by actor ID")
    parser.add_argument("--request-id", help="filter audit report by request ID")
    parser.add_argument(
        "--decision", choices=("release", "hold", "operator")
    )
    parser.add_argument("--since", type=float, help="start timestamp (Unix seconds)")
    parser.add_argument("--until", type=float, help="end timestamp (Unix seconds)")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    args = parser.parse_args()

    control = MathMeshGovernor(args.db)
    try:
        if args.action == "pause":
            control.pause(args.operator)
            print("Governor paused.")
        elif args.action == "refresh":
            control.refresh(args.operator)
            print("Governor restriction cleared.")
        elif args.action == "reset-agent":
            if not args.agent:
                parser.error("--agent is required with reset-agent")
            if not control.reset_agent_breaker(args.agent, args.operator):
                parser.error(f"no failure breaker exists for agent {args.agent!r}")
            print(f"Base-60 failure breaker reset for {args.agent}.")
        elif args.action == "audit-report":
            report = control.audit_report(
                agent_id=args.agent,
                actor_id=args.actor,
                request_id=args.request_id,
                decision=args.decision,
                since=args.since,
                until=args.until,
                limit=args.limit,
                offset=args.offset,
            )
            if args.format == "json":
                print(json.dumps(report, indent=2))
            else:
                _write_csv_report(report)
        else:
            print("restricted" if control.is_restricted() else "active")
    finally:
        control.close()


def _write_csv_report(report: dict[str, Any]) -> None:
    print(
        f"chain_valid={report['chain_valid']} "
        f"matched_records={report['matched_records']} "
        f"returned_records={report['returned_records']}",
        file=sys.stderr,
    )
    fields = (
        "record_type",
        "record_id",
        "request_id",
        "actor_id",
        "agent_id",
        "decision",
        "event",
        "created_at",
        "input_tokens",
        "output_tokens",
        "tokens_saved",
        "token_count_method",
        "payload",
        "previous_hash",
        "entry_hash",
        "chain_valid",
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    for record in report["records"]:
        row = dict(record)
        row["payload"] = json.dumps(row["payload"], sort_keys=True)
        row["chain_valid"] = report["chain_valid"]
        writer.writerow(row)


if __name__ == "__main__":
    main()
