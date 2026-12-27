"""Owner-accessible advisory Squad seats. Passport metadata is retained for compatibility; advisory execution is independent of the optional registry."""
import logging
from typing import Literal
from uuid import uuid4

import anthropic as anthropic_sdk
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.api.deps import CurrentUser
from app.core.ai import get_anthropic_client
from app.core.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/s-squad", tags=["s-squad"])

# Existing seat identities; Passport IDs are legacy metadata, not a prerequisite.
SEATS = {
    "team-lead": ("S-PASS-4C7A130D9E1D", "planning", "Squad Lead: plan, route, coordinate, and escalate."),
    "business-strategy": ("S-PASS-1FD06ADB440F", "business_planning", "Business Strategist: produce commercial analysis and plans."),
    "research-intelligence": ("S-PASS-80E975F13E6E", "research", "Research Specialist: verify sources and synthesize findings."),
    "operations-delivery": ("S-PASS-4ABE7EB12961", "delivery", "Operations Specialist: plan and coordinate delivery."),
    "product-design": ("S-PASS-2413537589E8", "product_design", "Product Designer: design journeys and prototypes."),
    "content-communications": ("S-PASS-D50FDA4B3C21", "content", "Communications Specialist: develop content and presentations."),
    "engineering-integration": ("S-PASS-80B4C0CA4EB0", "software", "Engineering Specialist: design software and integrations."),
    "qa-evidence": ("S-PASS-EB7EC4B664A7", "quality_assurance", "QA Specialist: review evidence, risks, and acceptance criteria."),
    "scribe-progress": ("S-PASS-FBCCF33CEB0E", "progress_tracking", "Scribe: track progress, decisions, evidence, and handoffs."),
}


class SquadRequest(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    context: str = Field(default="", max_length=8000)
    action_id: str = Field(min_length=1, max_length=120)
    secondary_validation: bool = False


class SquadSeat(BaseModel):
    seat_id: str
    passport_id: str
    status: str


class SquadResult(BaseModel):
    seat_id: str
    passport_id: str
    receipt_id: str
    answer: str
    mode: Literal["advisory"] = "advisory"


def owner_only(user: CurrentUser) -> None:
    if not user.is_superuser:
        raise HTTPException(status_code=403, detail="Owner access required")


@router.get("/seats", response_model=list[SquadSeat])
async def list_squad_seats(current_user: CurrentUser) -> list[SquadSeat]:
    owner_only(current_user)
    status = "configured" if settings.ANTHROPIC_API_KEY else "provider_not_configured"
    return [SquadSeat(seat_id=seat_id, passport_id=passport_id, status=status)
            for seat_id, (passport_id, _, _) in SEATS.items()]


@router.post("/{seat_id}/run", response_model=SquadResult)
async def run_squad_seat(
    seat_id: str, body: SquadRequest, current_user: CurrentUser
) -> SquadResult:
    owner_only(current_user)
    seat = SEATS.get(seat_id)
    if seat is None:
        raise HTTPException(status_code=404, detail="Squad seat not found")
    passport_id, _, role = seat
    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(status_code=503, detail="AI service not configured")
    system = (
        f"You are the Squad {seat_id} seat under the agency. {role} "
        "Operate only within the authorized task and supplied context. "
        "This API gives you no external tools: do not claim to have changed data, "
        "deployed, sent messages, or completed a task in another system. "
        "State evidence and remaining actions precisely."
    )
    try:
        message = await get_anthropic_client().messages.create(
            model=settings.COUNCIL_MODEL,
            max_tokens=1600,
            system=system,
            messages=[{"role": "user", "content": f"Task: {body.task}\nContext: {body.context or '(none)'}"}],
        )
    except anthropic_sdk.RateLimitError:
        raise HTTPException(status_code=429, detail="AI service rate limit reached")
    except anthropic_sdk.APIError:
        logger.exception("Squad model unavailable for seat %s", seat_id)
        raise HTTPException(status_code=502, detail="AI service unavailable")
    answer = "\n".join(
        block.text for block in message.content
        if isinstance(block, anthropic_sdk.types.TextBlock)
    ).strip()
    if not answer:
        raise HTTPException(status_code=502, detail="AI returned no text")
    return SquadResult(
        seat_id=seat_id, passport_id=passport_id,
        receipt_id=f"advisory-{uuid4()}", answer=answer,
    )
