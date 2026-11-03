"""Operator-side kill switch for the SQLite governor."""

from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path

from governor import ensure_schema


class MathMeshGovernor:
    """Controls the persisted global restriction flag for a governor database."""

    def __init__(self, database: str | Path) -> None:
        self._connection = sqlite3.connect(str(database), isolation_level=None)
        ensure_schema(self._connection)

    def pause(self) -> None:
        """Stop new governed requests from passing the operator-restriction gate."""
        self._connection.execute(
            "UPDATE cycle SET restricted = 1 WHERE singleton = 1"
        )

    def refresh(self) -> None:
        """Operator action to clear the global restriction flag."""
        self._connection.execute(
            "UPDATE cycle SET restricted = 0 WHERE singleton = 1"
        )

    def reset_agent_breaker(self, agent_id: str) -> bool:
        """Operator action to clear one agent's Base-60 failure breaker."""
        cursor = self._connection.execute(
            """
            UPDATE agent_breakers
            SET consecutive_failures = 0, restricted = 0, updated_at = ?
            WHERE agent_id = ?
            """,
            (time.time(), agent_id),
        )
        return cursor.rowcount == 1

    def is_restricted(self) -> bool:
        row = self._connection.execute(
            "SELECT restricted FROM cycle WHERE singleton = 1"
        ).fetchone()
        return bool(row[0])

    def close(self) -> None:
        self._connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Control the Tasking-agent kill switch.")
    parser.add_argument("--db", default="tasking-agent.sqlite3", help="SQLite database path")
    parser.add_argument(
        "action", choices=("pause", "refresh", "status", "reset-agent")
    )
    parser.add_argument("--agent", help="agent ID for reset-agent")
    args = parser.parse_args()

    control = MathMeshGovernor(args.db)
    try:
        if args.action == "pause":
            control.pause()
            print("Governor paused.")
        elif args.action == "refresh":
            control.refresh()
            print("Governor restriction cleared.")
        elif args.action == "reset-agent":
            if not args.agent:
                parser.error("--agent is required with reset-agent")
            if not control.reset_agent_breaker(args.agent):
                parser.error(f"no failure breaker exists for agent {args.agent!r}")
            print(f"Base-60 failure breaker reset for {args.agent}.")
        else:
            print("restricted" if control.is_restricted() else "active")
    finally:
        control.close()


if __name__ == "__main__":
    main()
