"""
main.py — FastAPI REST API for the AI Calendar & Scheduling Agent.

Endpoints
---------
GET  /health                       — health check
POST /agent/run                    — run the agent with a natural-language message
GET  /events?start=...&end=...     — list events directly (no agent)
POST /events                       — create an event directly (no agent)
GET  /events/{event_id}            — get a single event
DELETE /events/{event_id}          — delete an event
POST /events/free-slots            — find free time slots
"""

from __future__ import annotations

import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agent import build_agent, run_agent
from calendar_service import CalendarService, CalendarServiceError
from models import (
    AgentRequest,
    AgentResponse,
    CalendarEvent,
    CreateEventRequest,
    FreeSlotsRequest,
    FreeSlotsResponse,
    HealthResponse,
)

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ─── App State ─────────────────────────────────────────────────────────────────

calendar_service: CalendarService | None = None
agent = None
calendar_connected = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise services on startup, clean up on shutdown."""
    global calendar_service, agent, calendar_connected

    logger.info("🚀  Starting AI Calendar Agent API…")

    calendar_service = CalendarService(
        default_timezone=os.getenv("DEFAULT_TIMEZONE", "Asia/Kolkata"),
        default_calendar_id=os.getenv("DEFAULT_CALENDAR_ID", "primary"),
    )

    # Try to authenticate eagerly (will prompt OAuth if credentials exist)
    try:
        calendar_service._get_service()
        calendar_connected = True
        logger.info("✅  Google Calendar connected.")
    except Exception as e:
        logger.warning("⚠️  Google Calendar not connected: %s", e)
        calendar_connected = False

    agent = build_agent(calendar_service)
    logger.info("🤖  LangChain agent ready.")

    yield  # App runs here

    logger.info("👋  Shutting down.")


# ─── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Calendar & Scheduling Agent",
    description=(
        "A headless REST API powered by LangChain + Claude that lets you manage "
        "Google Calendar using natural language."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Exception handler ─────────────────────────────────────────────────────────

@app.exception_handler(CalendarServiceError)
async def calendar_error_handler(_, exc: CalendarServiceError):
    return JSONResponse(status_code=502, content={"detail": str(exc)})


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Meta"])
async def health():
    """Health check — confirms the API is up and whether Calendar is connected."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        calendar_connected=calendar_connected,
    )


# ── Agent ──────────────────────────────────────────────────────────────────────

@app.post("/agent/run", response_model=AgentResponse, tags=["Agent"])
async def agent_run(req: AgentRequest):
    """
    Send a natural-language instruction to the AI agent.

    The agent decides which calendar operations to perform and returns a
    plain-English summary along with any events it created or fetched.

    **Examples**
    - `"Schedule a 1-hour design review with alice@acme.com on Friday at 3pm"`
    - `"What meetings do I have tomorrow?"`
    - `"Find me a free 30-minute slot on Thursday"`
    - `"Cancel the 2pm meeting today"`
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialised.")

    session_id = req.session_id or str(uuid.uuid4())

    result = await run_agent(
        agent=agent,
        message=req.message,
        calendar_id=req.calendar_id,
        session_id=session_id,
    )

    return AgentResponse(
        success=result["error"] is None,
        reply=result["reply"],
        actions_taken=result["actions_taken"],
        events=[CalendarEvent(**e) for e in result["events"] if "id" in e],
        session_id=session_id,
        error=result.get("error"),
    )


# ── Direct calendar endpoints (bypass agent) ───────────────────────────────────

@app.get("/events", response_model=list[CalendarEvent], tags=["Events"])
async def list_events_endpoint(
    start: datetime = Query(..., description="Start of range (ISO 8601)"),
    end: datetime = Query(..., description="End of range (ISO 8601)"),
    calendar_id: str | None = Query(default=None),
    max_results: int = Query(default=20, ge=1, le=250),
):
    """List events in a date/time range — no AI involved."""
    events = calendar_service.list_events(
        start=start, end=end, calendar_id=calendar_id, max_results=max_results
    )
    return [CalendarEvent(**e) for e in events]


@app.post("/events", response_model=CalendarEvent, status_code=201, tags=["Events"])
async def create_event_endpoint(req: CreateEventRequest):
    """Create a calendar event directly (no agent)."""
    event = calendar_service.create_event(
        title=req.title,
        start=req.start,
        end=req.end,
        description=req.description,
        attendees=req.attendees,
        location=req.location,
        calendar_id=req.calendar_id,
    )
    return CalendarEvent(**event)


@app.get("/events/{event_id}", response_model=CalendarEvent, tags=["Events"])
async def get_event_endpoint(event_id: str, calendar_id: str | None = None):
    """Fetch a single event by ID."""
    event = calendar_service.get_event(event_id=event_id, calendar_id=calendar_id)
    return CalendarEvent(**event)


@app.delete("/events/{event_id}", tags=["Events"])
async def delete_event_endpoint(event_id: str, calendar_id: str | None = None):
    """Delete an event by ID."""
    calendar_service.delete_event(event_id=event_id, calendar_id=calendar_id)
    return {"deleted": event_id}


@app.post("/events/free-slots", response_model=FreeSlotsResponse, tags=["Events"])
async def free_slots_endpoint(req: FreeSlotsRequest):
    """Find free time slots on a given date."""
    slots = calendar_service.find_free_slots(
        date=req.date,
        duration_minutes=req.duration_minutes,
        calendar_id=req.calendar_id,
        timezone=req.timezone,
    )
    return FreeSlotsResponse(
        slots=slots,
        date=req.date,
        duration_minutes=req.duration_minutes,
    )


# ─── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=True,
        log_level="info",
    )
