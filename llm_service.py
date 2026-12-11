"""LLM triage service with strict Pydantic validation and automatic retry."""

from __future__ import annotations

import json
import os
import re
from typing import Literal, Optional

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI
from pydantic import BaseModel, Field, ValidationError, field_validator

load_dotenv(override=True)

CategoryType = Literal["Billing", "Bug report", "Account", "Order/Delivery", "Other"]
PriorityType = Literal["P1", "P2", "P3", "P4"]
SentimentType = Literal["Angry", "Frustrated", "Neutral", "Positive"]
TeamType = Literal[
    "Payments team",
    "Engineering",
    "Account Support",
    "Operations",
    "General Support",
]


class TicketInput(BaseModel):
    """Incoming support ticket payload enforced to <= 2,000 body characters."""

    ticket_id: Optional[str] = Field(default=None, max_length=64)
    subject: Optional[str] = Field(default=None, max_length=250)
    body: str = Field(..., min_length=1, max_length=2000)

    @field_validator("body")
    @classmethod
    def validate_body_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Ticket body must not be empty.")
        if len(cleaned) > 2000:
            raise ValueError("Ticket body must not exceed 2,000 characters.")
        return cleaned

    @field_validator("subject", "ticket_id")
    @classmethod
    def strip_optional_text(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class TriageResult(BaseModel):
    """Strict structured output expected from the LLM triage classifier."""

    category: CategoryType
    priority: PriorityType
    sentiment: SentimentType
    team: TeamType
    drafted_reply: str = Field(..., min_length=10, max_length=1500)

    @field_validator("drafted_reply")
    @classmethod
    def validate_reply(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("drafted_reply must be a helpful, non-empty response.")
        return cleaned


SYSTEM_PROMPT = """You are an expert Customer Support Ticket Triage engine serving fast food delivery, e-commerce, and fintech companies.
Analyze the ticket and return ONLY a valid JSON object matching this exact schema (no markdown, no explanation, no extra keys):

{
  "category": "Billing" | "Bug report" | "Account" | "Order/Delivery" | "Other",
  "priority": "P1" | "P2" | "P3" | "P4",
  "sentiment": "Angry" | "Frustrated" | "Neutral" | "Positive",
  "team": "Payments team" | "Engineering" | "Account Support" | "Operations" | "General Support",
  "drafted_reply": "<concise, empathetic, actionable first reply in 2-4 sentences>"
}

Classification rules:
1. category & team alignment:
   - "Billing" -> "Payments team": duplicate/double charges, unauthorized card charges, failed refunds, wrong invoice/tax, promo discount not deducted, payment failure with money debited, subscription cancellation billing.
   - "Bug report" -> "Engineering": app crashes, error codes (500/404), broken checkout/submit buttons, UI glitches, OTP/push notification system failures, API or sync errors.
   - "Account" -> "Account Support": locked account, password/2FA reset, KYC/ID verification stuck, email/phone update, account closure, suspected account takeover or suspicious login.
   - "Order/Delivery" -> "Operations": missing/wrong/cold food items, late delivery, courier no-show, damaged package, wrong delivery address, tracking stuck in transit.
   - "Other" -> "General Support": general inquiries, store hours, feature suggestions, partnership requests, compliments/feedback.

2. priority rubric (follow strictly; do not over-escalate):
   - "P1": ONLY system-wide outage (e.g. checkout 500 for all users), active account takeover / unauthorized transfer in progress right now, or severe food allergen/medical emergency. Never use P1 for a single billing charge dispute.
   - "P2": High urgency — double charge or unauthorized recurring charge needing refund, ATM debited without cash, active food/order missing or wrong right now, locked out after phone/2FA change, or app crash blocking checkout.
   - "P3": Medium — standard refund status check, promo code adjustment, damaged non-perishable e-commerce item replacement, delayed parcel, KYC pending review, forgot-password email issue, or non-blocking bug (e.g., delayed push notifications).
   - "P4": Low — cosmetic UI glitch where everything still works, general how-to question, feature request, store hours inquiry, or positive feedback/compliment.

3. sentiment:
   - "Angry": hostile, caps/exclamation marks, threats to cancel/dispute/report.
   - "Frustrated": annoyed, stressed, disappointed, urgent inconvenience without hostility.
   - "Neutral": calm, factual request or question.
   - "Positive": praise, compliment, polite appreciation.

4. drafted_reply:
   - Empathetic, concise (2-4 sentences), actionable first reply tailored to the ticket details.
   - Mention concrete next steps (e.g., flagging duplicate charge for refund within 1 business day, escalating to engineering, verifying tracking/resending item). Do not use bracketed placeholders like [Name]."""


def get_llm_config() -> tuple[str, str, str]:
    """Read and validate LLM configuration from environment variables."""
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1").strip()
    model = (os.getenv("LLM_MODEL") or "openai/gpt-oss-120b").strip()

    if not api_key or api_key == "your_key_here":
        raise RuntimeError(
            "LLM_API_KEY is not configured. Copy .env.example to .env and set a valid API key."
        )
    return api_key, base_url, model


def _extract_json_payload(raw_text: str) -> str:
    """Strip markdown fences or surrounding prose to isolate the JSON object."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _build_user_prompt(ticket: TicketInput) -> str:
    parts = []
    if ticket.ticket_id:
        parts.append(f"Ticket ID: {ticket.ticket_id}")
    if ticket.subject:
        parts.append(f"Subject: {ticket.subject}")
    parts.append(f"Body:\n{ticket.body}")
    return "\n".join(parts)


def triage_ticket(ticket: TicketInput, max_retries: int = 3) -> TriageResult:
    """Classify, prioritize, route, and draft a reply with up to 3 validation retries."""
    api_key, base_url, model = get_llm_config()
    client = OpenAI(api_key=api_key, base_url=base_url)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(ticket)},
    ]

    last_error: Optional[Exception] = None
    use_json_mode = True

    for attempt in range(1, max_retries + 1):
        raw_content = ""
        try:
            kwargs: dict = {
                "model": model,
                "messages": messages,
                "temperature": 0.1,
            }
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            try:
                response = client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                if use_json_mode and "response_format" in str(exc).lower():
                    use_json_mode = False
                    kwargs.pop("response_format", None)
                    response = client.chat.completions.create(**kwargs)
                else:
                    raise

            raw_content = (response.choices[0].message.content or "").strip()
            if not raw_content:
                raise ValueError("Model returned an empty response.")

            cleaned_json = _extract_json_payload(raw_content)
            return TriageResult.model_validate_json(cleaned_json)

        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break

            if raw_content:
                messages.append({"role": "assistant", "content": raw_content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous output failed strict JSON/Pydantic validation with error:\n"
                        f"{exc}\n\n"
                        "Return ONLY a valid JSON object matching the exact keys and allowed literal values: "
                        "category (Billing|Bug report|Account|Order/Delivery|Other), "
                        "priority (P1|P2|P3|P4), "
                        "sentiment (Angry|Frustrated|Neutral|Positive), "
                        "team (Payments team|Engineering|Account Support|Operations|General Support), "
                        "and drafted_reply (string)."
                    ),
                }
            )

    raise RuntimeError(
        f"LLM triage failed after {max_retries} attempts: {last_error}"
    )
