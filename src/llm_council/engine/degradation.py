"""
Graceful Degradation for LLM Council.

Implements runtime failure handling and degradation policies to keep
council runs alive when individual providers fail.

Uses error classification from providers.base to determine appropriate
actions for different failure types.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from typing import Any

from llm_council.providers.base import (
    NON_RETRYABLE_ERRORS,
    ErrorType,
    classify_provider_error,
    get_billing_help_url,
    provider_error_chain,
)

logger = logging.getLogger(__name__)


class ProviderSlotBusyError(TimeoutError):
    """The local slot wait expired before a provider adapter could start."""


class DegradationAction(str, Enum):
    """Actions to take when a provider fails."""

    CONTINUE = "continue"  # Proceed without this provider
    RETRY = "retry"  # Retry with exponential backoff
    FALLBACK = "fallback"  # Use fallback provider
    ABORT = "abort"  # Abort the entire run
    SKIP = "skip"  # Skip this provider for current phase only


@dataclass
class FailureEvent:
    """Record of a provider failure."""

    provider: str
    phase: str  # drafts, critique, synthesis
    error_type: ErrorType
    error_message: str
    action_taken: DegradationAction
    retry_count: int = 0
    fallback_provider: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "provider": self.provider,
            "phase": self.phase,
            "error_type": self.error_type.value,
            "error_message": self.error_message[:200],
            "action_taken": self.action_taken.value,
            "retry_count": self.retry_count,
            "fallback_provider": self.fallback_provider,
            "timestamp": self.timestamp,
        }


@dataclass
class DegradationDecision:
    """Decision made by the degradation policy."""

    action: DegradationAction
    reason: str
    retry_delay_ms: int = 0
    fallback_provider: str | None = None
    billing_url: str | None = None
    should_log: bool = True


@dataclass
class DegradationReport:
    """Summary of degradation events during a council run."""

    failures: list[FailureEvent] = field(default_factory=list)
    total_retries: int = 0
    providers_skipped: list[str] = field(default_factory=list)
    fallbacks_used: list[str] = field(default_factory=list)
    aborted: bool = False

    def add_failure(self, event: FailureEvent) -> None:
        """Record a failure event."""
        self.failures.append(event)
        if event.action_taken == DegradationAction.RETRY:
            self.total_retries += 1
        elif event.action_taken == DegradationAction.SKIP:
            if event.provider not in self.providers_skipped:
                self.providers_skipped.append(event.provider)
        elif event.action_taken == DegradationAction.FALLBACK:
            if event.fallback_provider and event.fallback_provider not in self.fallbacks_used:
                self.fallbacks_used.append(event.fallback_provider)
        elif event.action_taken == DegradationAction.ABORT:
            self.aborted = True

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "failures": [f.to_dict() for f in self.failures],
            "total_retries": self.total_retries,
            "providers_skipped": self.providers_skipped,
            "fallbacks_used": self.fallbacks_used,
            "aborted": self.aborted,
        }


def _retry_after_ms(error: Exception | str) -> int:
    """Parse an HTTP delay or date without retaining response headers."""
    for cause in provider_error_chain(error):
        headers = getattr(getattr(cause, "response", None), "headers", None)
        value = headers.get("Retry-After") if headers else None
        if isinstance(value, str):
            break
    else:
        return 0
    value = value.strip()
    if value.isascii() and value.isdecimal():
        # Bound conversion of untrusted header text. Nine digits already exceed our cap.
        return int((value.lstrip("0") or "0")[:9]) * 1000
    try:
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            return 0
        return max(0, math.ceil((when.timestamp() - time.time()) * 1000))
    except (TypeError, ValueError, OverflowError, OSError):
        return 0


class DegradationPolicy:
    """Policy engine for handling provider failures.

    Determines appropriate actions based on error type, retry count,
    and available fallback options.
    """

    # Default retry limits
    MAX_RETRIES = 2
    BASE_RETRY_DELAY_MS = 1000  # 1 second
    MAX_RETRY_DELAY_MS = 10000  # 10 seconds

    def __init__(
        self,
        max_retries: int = MAX_RETRIES,
        fallback_providers: dict[str, str] | None = None,
        min_providers_required: int = 1,
        abort_on_all_failures: bool = True,
    ) -> None:
        """Initialize the degradation policy.

        Args:
            max_retries: Maximum retries per provider
            fallback_providers: Dict of provider -> fallback_provider
            min_providers_required: Minimum providers needed to continue
            abort_on_all_failures: Abort if all providers fail
        """
        self._max_retries = max_retries
        self._fallbacks = fallback_providers or {}
        self._min_providers = min_providers_required
        self._abort_on_all_failures = abort_on_all_failures
        self._retry_counts: dict[str, int] = {}
        self._report = DegradationReport()

    def reset(self) -> None:
        """Reset state for a new run."""
        self._retry_counts.clear()
        self._report = DegradationReport()

    def get_report(self) -> DegradationReport:
        """Get the current degradation report."""
        return self._report

    def decide(
        self,
        provider: str,
        error: Exception | str,
        phase: str,
        remaining_providers: int,
        retry_delay_budget_seconds: float | None = None,
    ) -> DegradationDecision:
        """Decide how to handle a provider failure.

        Args:
            provider: Name of the failed provider
            error: The exception or error message
            phase: Current phase (drafts, critique, synthesis)
            remaining_providers: Number of other providers still available
            retry_delay_budget_seconds: Seconds available for retry backoff, if bounded

        Returns:
            DegradationDecision with action and details
        """
        error_text = str(error)
        error_type = classify_provider_error(error)

        # Track retry count
        retry_key = f"{provider}:{phase}"
        current_retries = self._retry_counts.get(retry_key, 0)

        # Determine action based on error type and context
        decision = self._determine_action(
            provider=provider,
            error_type=error_type,
            error_text=error_text,
            phase=phase,
            current_retries=current_retries,
            remaining_providers=remaining_providers,
        )
        if decision.action == DegradationAction.RETRY:
            delay = decision.retry_delay_ms
            jittered = min(self.MAX_RETRY_DELAY_MS, delay + random.randint(0, delay // 4))
            decision.retry_delay_ms = max(jittered, _retry_after_ms(error))
            if decision.retry_delay_ms > self.MAX_RETRY_DELAY_MS or (
                retry_delay_budget_seconds is not None
                and decision.retry_delay_ms / 1000 >= retry_delay_budget_seconds
            ):
                decision = DegradationDecision(
                    action=DegradationAction.SKIP,
                    reason="Provider backoff exceeds the retry budget",
                )

        # Record the failure event
        event = FailureEvent(
            provider=provider,
            phase=phase,
            error_type=error_type,
            error_message=error_text,
            action_taken=decision.action,
            retry_count=current_retries,
            fallback_provider=decision.fallback_provider,
        )
        self._report.add_failure(event)

        # Update retry count if retrying
        if decision.action == DegradationAction.RETRY:
            self._retry_counts[retry_key] = current_retries + 1

        if decision.should_log and isinstance(error, ProviderSlotBusyError):
            logger.warning(
                "Provider %s did not start in %s: local slot busy; no request was sent "
                "(provider_busy, action=%s)",
                provider,
                phase,
                decision.action.value,
            )
        elif decision.should_log:
            logger.warning(
                "Provider %s failed in %s: %s (action=%s)",
                provider,
                phase,
                error_type.value,
                decision.action.value,
            )

        return decision

    def _determine_action(
        self,
        provider: str,
        error_type: ErrorType,
        error_text: str,
        phase: str,
        current_retries: int,
        remaining_providers: int,
    ) -> DegradationDecision:
        """Determine the appropriate action for a failure."""

        # Non-retryable errors - skip or abort immediately
        if error_type in NON_RETRYABLE_ERRORS:
            billing_url = None
            if error_type == ErrorType.BILLING:
                billing_url = get_billing_help_url(provider)
                reason = f"Billing error: check {billing_url}"
            elif error_type == ErrorType.AUTH:
                reason = f"Authentication error: check API key for {provider}"
            else:
                reason = f"Non-retryable error: {error_type.value}"

            # Check for fallback
            if provider in self._fallbacks:
                return DegradationDecision(
                    action=DegradationAction.FALLBACK,
                    reason=reason,
                    fallback_provider=self._fallbacks[provider],
                    billing_url=billing_url,
                )

            # If no remaining providers and this is critical phase, abort
            if remaining_providers == 0 and phase in ("critique", "synthesis"):
                return DegradationDecision(
                    action=DegradationAction.ABORT,
                    reason=f"Critical failure in {phase}: {reason}",
                    billing_url=billing_url,
                )

            # Otherwise skip this provider
            return DegradationDecision(
                action=DegradationAction.SKIP,
                reason=reason,
                billing_url=billing_url,
            )

        # Retryable errors - check retry limit
        if error_type in (ErrorType.RATE_LIMIT, ErrorType.TIMEOUT, ErrorType.NETWORK):
            if current_retries < self._max_retries:
                # Calculate exponential backoff delay
                delay = min(
                    self.BASE_RETRY_DELAY_MS * (2**current_retries),
                    self.MAX_RETRY_DELAY_MS,
                )
                return DegradationDecision(
                    action=DegradationAction.RETRY,
                    reason=f"Retryable error ({error_type.value}), attempt {current_retries + 1}",
                    retry_delay_ms=delay,
                )

        # Model unavailable - try fallback or skip
        if error_type == ErrorType.MODEL_UNAVAILABLE:
            if provider in self._fallbacks:
                return DegradationDecision(
                    action=DegradationAction.FALLBACK,
                    reason="Model unavailable, using fallback",
                    fallback_provider=self._fallbacks[provider],
                )
            return DegradationDecision(
                action=DegradationAction.SKIP,
                reason="Model unavailable, no fallback configured",
            )

        # Max retries exceeded
        if current_retries >= self._max_retries:
            if provider in self._fallbacks:
                return DegradationDecision(
                    action=DegradationAction.FALLBACK,
                    reason=f"Max retries ({self._max_retries}) exceeded, using fallback",
                    fallback_provider=self._fallbacks[provider],
                )

            if remaining_providers == 0:
                if phase in ("critique", "synthesis"):
                    return DegradationDecision(
                        action=DegradationAction.ABORT,
                        reason=f"All providers exhausted in {phase}",
                    )
                elif self._abort_on_all_failures:
                    return DegradationDecision(
                        action=DegradationAction.ABORT,
                        reason="All providers exhausted",
                    )

            return DegradationDecision(
                action=DegradationAction.SKIP,
                reason=f"Max retries exceeded for {provider}",
            )

        # Unknown errors get one retry before falling through to continue/skip.
        # CLI providers and transient API issues often produce unrecognized error
        # messages that are still worth retrying once.
        if error_type == ErrorType.UNKNOWN and current_retries < min(self._max_retries, 1):
            return DegradationDecision(
                action=DegradationAction.RETRY,
                reason=f"Unknown error, retrying once (attempt {current_retries + 1})",
                retry_delay_ms=self.BASE_RETRY_DELAY_MS,
            )

        # Default: continue without this provider
        if remaining_providers >= self._min_providers:
            return DegradationDecision(
                action=DegradationAction.CONTINUE,
                reason=f"Continuing with {remaining_providers} remaining provider(s)",
            )

        # Not enough providers remaining
        if self._abort_on_all_failures:
            return DegradationDecision(
                action=DegradationAction.ABORT,
                reason=f"Below minimum required providers ({self._min_providers})",
            )

        return DegradationDecision(
            action=DegradationAction.CONTINUE,
            reason="Continuing with degraded capacity",
        )


def create_default_policy(
    max_retries: int = 2,
    fallback_providers: dict[str, str] | None = None,
) -> DegradationPolicy:
    """Create a degradation policy with sensible defaults.

    Args:
        max_retries: Maximum retry attempts per provider
        fallback_providers: Optional fallback mapping

    Returns:
        Configured DegradationPolicy
    """
    return DegradationPolicy(
        max_retries=max_retries,
        fallback_providers=fallback_providers or {},
        min_providers_required=1,
        abort_on_all_failures=True,
    )


__all__ = [
    "DegradationAction",
    "DegradationDecision",
    "DegradationPolicy",
    "DegradationReport",
    "FailureEvent",
    "create_default_policy",
]
