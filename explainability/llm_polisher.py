"""Optional non-blocking async LLM compliance note polisher."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import List, Optional

import httpx
from sqlalchemy.orm import Session, sessionmaker

from db.models import Explanation

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class AsyncCompliancePolisher:
    """Polishes deterministic template compliance notes asynchronously in background tasks.

    This class is strictly decoupled from the synchronous scoring path so that
    external LLM latency or outages never impact the <100 ms decision SLA.
    """

    def __init__(
        self,
        enabled: bool,
        api_key: Optional[str],
        model: str = "gemini-2.5-flash",
        timeout_seconds: float = 5.0,
    ) -> None:
        self.enabled = bool(enabled and api_key)
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def polish_note(
        self,
        decision: str,
        fraud_probability: float,
        reasons: List[str],
        raw_note: str,
    ) -> Optional[str]:
        """Request a concise, audit-ready compliance summary from the Gemini API."""
        if not self.enabled or not self.api_key:
            return None

        prompt = (
            "Rewrite the following automated bank card fraud compliance alert into 1-2 clear, "
            "factual sentences for a financial compliance officer. Preserve every number exactly "
            "and do not invent any facts.\n\n"
            f"Decision: {decision.upper()} (Probability: {fraud_probability:.2%})\n"
            f"Signals: {'; '.join(reasons)}\n"
            f"Draft: {raw_note}"
        )

        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 180},
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    url,
                    params={"key": self.api_key},
                    json=payload,
                )
                response.raise_for_status()
                body = response.json()
                candidates = body.get("candidates", [])
                if not candidates:
                    return None
                parts = candidates[0].get("content", {}).get("parts", [])
                if not parts:
                    return None
                polished = str(parts[0].get("text", "")).strip()
                return polished or None
        except Exception as exc:
            logger.warning("Async LLM compliance polishing failed (non-fatal): %s", exc)
            return None

    async def polish_and_persist(
        self,
        tx_id: str,
        decision: str,
        fraud_probability: float,
        reasons: List[str],
        raw_note: str,
        session_factory: sessionmaker[Session],
    ) -> None:
        """Background-task entrypoint: polish note and update PostgreSQL explanation row."""
        polished = await self.polish_note(
            decision=decision,
            fraud_probability=fraud_probability,
            reasons=reasons,
            raw_note=raw_note,
        )
        if not polished:
            return

        session = session_factory()
        try:
            record = session.get(Explanation, tx_id)
            if record is not None:
                record.llm_polished_note = polished
                record.polished_at = datetime.now(timezone.utc)
                session.commit()
        except Exception as exc:
            session.rollback()
            logger.warning("Failed to persist LLM polished note for %s: %s", tx_id, exc)
        finally:
            session.close()
