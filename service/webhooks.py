from __future__ import annotations

import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def post_webhook(
    webhook_url: str,
    payload: dict[str, Any],
    *,
    webhook_secret: str | None = None,
    timeout_seconds: float = 10.0,
    max_attempts: int = 3,
    terminal_event: bool = False,
) -> bool:
    """Post webhook payload with retries and exponential backoff."""
    headers = {"Content-Type": "application/json"}
    if webhook_secret:
        headers["X-Axion-Webhook-Secret"] = webhook_secret

    last_error = "unknown error"

    for attempt in range(1, max_attempts + 1):
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                response = client.post(webhook_url, headers=headers, json=payload)
            if 200 <= response.status_code < 300:
                logger.info(
                    "Webhook sent (attempt=%s, status=%s, job_id=%s, event=%s)",
                    attempt,
                    response.status_code,
                    payload.get("job_id"),
                    payload.get("status"),
                )
                return True

            body = (response.text or "")[:500]
            last_error = f"http {response.status_code}: {body}"
            logger.warning(
                "Webhook failed (attempt=%s/%s, job_id=%s, event=%s): %s",
                attempt,
                max_attempts,
                payload.get("job_id"),
                payload.get("status"),
                last_error,
            )
        except httpx.HTTPError as exc:
            last_error = f"{exc.__class__.__name__}: {exc}"
            logger.warning(
                "Webhook error (attempt=%s/%s, job_id=%s, event=%s): %s",
                attempt,
                max_attempts,
                payload.get("job_id"),
                payload.get("status"),
                last_error,
            )

        if attempt < max_attempts:
            time.sleep(2 ** (attempt - 1))

    if terminal_event:
        logger.error(
            "Terminal webhook delivery failed after retries (job_id=%s, event=%s): %s",
            payload.get("job_id"),
            payload.get("status"),
            last_error,
        )
    else:
        logger.warning(
            "Milestone webhook delivery failed after retries (job_id=%s, event=%s): %s",
            payload.get("job_id"),
            payload.get("status"),
            last_error,
        )
    return False

