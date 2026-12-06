"""Cross-process serialization for one broker order ledger."""
from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


@contextmanager
def broker_strategy_lock(db_path: str | Path, *, timeout=5):
    lock_path = Path(str(Path(db_path).resolve()) + ".strategy-lock.db")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(lock_path, timeout=timeout, isolation_level=None)) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
            yield
            db.commit()
        except Exception:
            db.rollback()
            raise
