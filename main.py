"""FastAPI application for the Customer Support Ticket Triage system."""

from __future__ import annotations

import asyncio
import io
import os
import re
import socket
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from database import (
    get_stats,
    get_tickets,
    init_db,
    insert_ticket,
    insert_tickets_batch,
    update_ticket_reply,
)
from llm_service import TicketInput, triage_ticket

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
SAMPLE_CSV_PATH = DATA_DIR / "sample_tickets.csv"

CSV_CONCURRENCY_LIMIT = 5


class ReplyUpdatePayload(BaseModel):
    drafted_reply: str = Field(..., min_length=1, max_length=2000)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Customer Support Ticket Triage API",
    description="LLM-powered ticket classification, prioritization, routing, and reply drafting.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _derive_ticket_ref(
    ticket_id: Optional[str], subject: Optional[str], body: str
) -> str:
    """Normalize an explicit ticket ID or extract/generate a clean reference."""
    if ticket_id:
        cleaned = ticket_id.strip()
        if cleaned.isdigit():
            return f"#{cleaned}"
        return cleaned if cleaned.startswith("#") else cleaned

    combined = f"{subject or ''} {body}"
    match = re.search(
        r"(?:order\s*#|ticket\s*#|#)\s*([A-Za-z0-9-]{3,12})",
        combined,
        re.IGNORECASE,
    )
    if match:
        return f"#{match.group(1)}"

    return f"#T-{uuid.uuid4().hex[:5].upper()}"


async def _triage_one_with_semaphore(
    ticket: TicketInput, semaphore: asyncio.Semaphore
) -> dict[str, Any]:
    """Run synchronous LLM triage in a worker thread guarded by a semaphore."""
    async with semaphore:
        result = await asyncio.to_thread(triage_ticket, ticket)
    return {
        "ticket_ref": _derive_ticket_ref(ticket.ticket_id, ticket.subject, ticket.body),
        "subject": ticket.subject,
        "body": ticket.body,
        "category": result.category,
        "priority": result.priority,
        "sentiment": result.sentiment,
        "team": result.team,
        "drafted_reply": result.drafted_reply,
    }


async def _process_batch(tickets: list[TicketInput]) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(CSV_CONCURRENCY_LIMIT)
    tasks = [_triage_one_with_semaphore(t, semaphore) for t in tickets]
    triaged_rows = await asyncio.gather(*tasks)
    return insert_tickets_batch(triaged_rows)


@app.get("/")
async def serve_frontend() -> FileResponse:
    """Serve the single-page Ticket Triage Assistant frontend."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(index_path)


@app.post("/api/triage/single")
async def triage_single_ticket(payload: TicketInput) -> dict[str, Any]:
    """Triage a single support ticket, persist to SQLite, and return the saved record."""
    try:
        result = await asyncio.to_thread(triage_ticket, payload)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM triage error: {exc}") from exc

    record = insert_ticket(
        {
            "ticket_ref": _derive_ticket_ref(
                payload.ticket_id, payload.subject, payload.body
            ),
            "subject": payload.subject,
            "body": payload.body,
            "category": result.category,
            "priority": result.priority,
            "sentiment": result.sentiment,
            "team": result.team,
            "drafted_reply": result.drafted_reply,
        }
    )
    return record


def _parse_csv_tickets(raw_bytes: bytes) -> list[TicketInput]:
    """Parse and validate CSV rows into TicketInput objects."""
    if not raw_bytes.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    try:
        df = pd.read_csv(io.StringIO(decoded), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

    df.columns = [str(col).strip().lower() for col in df.columns]
    if "body" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail="CSV must include a 'body' column (expected columns: id, subject, body).",
        )

    tickets: list[TicketInput] = []
    for idx, row in df.iterrows():
        raw_body = str(row.get("body", "")).strip()
        if not raw_body:
            continue

        raw_id = str(row.get("id", "") or row.get("ticket_id", "")).strip() or None
        raw_subject = str(row.get("subject", "")).strip() or None

        try:
            tickets.append(
                TicketInput(ticket_id=raw_id, subject=raw_subject, body=raw_body)
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Row {idx + 2} validation failed: {exc.errors()[0]['msg']}",
            ) from exc

    if not tickets:
        raise HTTPException(
            status_code=400, detail="No non-empty ticket rows found in CSV."
        )
    return tickets


@app.post("/api/triage/csv")
async def triage_csv_tickets(file: UploadFile = File(...)) -> dict[str, Any]:
    """Accept a CSV upload, triage rows concurrently (max 5), and persist to SQLite."""
    if file.filename and not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    raw_bytes = await file.read()
    tickets = _parse_csv_tickets(raw_bytes)

    try:
        saved = await _process_batch(tickets)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Batch triage failed: {exc}") from exc

    return {"count": len(saved), "tickets": saved}


@app.post("/api/load-samples")
async def load_sample_tickets() -> dict[str, Any]:
    """Load 5 diverse sample tickets from data/sample_tickets.csv and triage them."""
    if not SAMPLE_CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="data/sample_tickets.csv not found. Run 'python generate_data.py' first.",
        )

    df = pd.read_csv(SAMPLE_CSV_PATH, dtype=str, keep_default_na=False)
    df.columns = [str(col).strip().lower() for col in df.columns]
    if "body" not in df.columns or df.empty:
        raise HTTPException(status_code=500, detail="sample_tickets.csv is invalid.")

    # Pick 5 diverse tickets across industries if available
    indices = [0, 5, 12, 20, 28] if len(df) >= 29 else list(range(min(5, len(df))))
    subset = df.iloc[indices]

    tickets: list[TicketInput] = []
    for _, row in subset.iterrows():
        raw_body = str(row.get("body", "")).strip()
        if not raw_body:
            continue
        tickets.append(
            TicketInput(
                ticket_id=str(row.get("id", "")).strip() or None,
                subject=str(row.get("subject", "")).strip() or None,
                body=raw_body,
            )
        )

    try:
        saved = await _process_batch(tickets)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Sample triage failed: {exc}") from exc

    return {"count": len(saved), "tickets": saved}


@app.get("/api/tickets")
async def list_tickets(
    category: Optional[str] = Query(default=None),
    priority: Optional[str] = Query(default=None),
    team: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    """Return stored tickets filtered by optional category, priority, and team."""
    tickets = get_tickets(
        category=category or None,
        priority=priority or None,
        team=team or None,
    )
    return {"count": len(tickets), "tickets": tickets}


@app.get("/api/stats")
async def fetch_stats() -> dict[str, Any]:
    """Return aggregate ticket counts grouped by category and priority."""
    return get_stats()


@app.patch("/api/tickets/{ticket_id}/reply")
async def save_edited_reply(
    ticket_id: int, payload: ReplyUpdatePayload
) -> dict[str, Any]:
    """Persist manual edits made to a ticket's drafted reply."""
    updated = update_ticket_reply(ticket_id, payload.drafted_reply.strip())
    if not updated:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    return updated


def _find_available_port(preferred: int = 8000) -> int:
    """Return preferred port if free, otherwise the next available port up to +20."""
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


if __name__ == "__main__":
    import uvicorn

    requested_port = int(os.getenv("PORT", "8000"))
    chosen_port = _find_available_port(requested_port)
    if chosen_port != requested_port:
        print(
            f"Port {requested_port} is already in use; starting on http://127.0.0.1:{chosen_port} instead."
        )
    else:
        print(f"Starting server at http://127.0.0.1:{chosen_port}")
    uvicorn.run(app, host="127.0.0.1", port=chosen_port)
