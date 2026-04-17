import json
import os
from pathlib import Path

import aiosqlite

DB_PATH = Path(os.getenv("DB_PATH", "data/ocr_history.db"))


async def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS ocr_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                target_language TEXT NOT NULL,
                block_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        await db.commit()


async def save_ocr_run(*, filename: str, mime_type: str, target_language: str, block_count: int, metadata: dict) -> None:
    metadata_json = json.dumps(metadata, ensure_ascii=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO ocr_history (filename, mime_type, target_language, block_count, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (filename, mime_type, target_language, block_count, metadata_json),
        )
        await db.commit()


async def fetch_history(limit: int = 20) -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            """
            SELECT id, filename, mime_type, target_language, block_count, metadata_json, created_at
            FROM ocr_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = await cursor.fetchall()

    return [dict(row) for row in rows]
