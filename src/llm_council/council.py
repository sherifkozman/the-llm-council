"""
Council - Main facade class for LLM Council.

Provides a simple interface for running multi-LLM council tasks.
"""

from __future__ import annotations

from typing import Any

from llm_council.engine.orchestrator import (
    CostEstimate,
    CouncilResult,
    Orchestrator,
    OrchestratorConfig,
    _CouncilRunCancelled,
)
from llm_council.protocol.types import CouncilConfig


class Council:
    """Multi-LLM Council Framework.

    Orchestrates multiple LLM backends to enable adversarial debate,
    cross-validation, and structured decision-making.

    Example:
        ```python
        council = Council(providers=["openrouter"])
        result = await council.run(
            task="Build a login page with OAuth",
            subagent="drafter"
        )
        print(result.output)
        ```
    """

    def __init__(
        self,
        providers: list[str] | None = None,
        config: CouncilConfig | None = None,
    ) -> None:
        """Initialize the Council.

        Args:
            providers: List of provider names to use. Defaults to ["openrouter"].
            config: Optional configuration override.
        """
        self._providers = providers or (config.providers if config else ["openrouter"])
        self.config = (
            config.model_copy(update={"providers": self._providers})
            if config
            else CouncilConfig(providers=self._providers)
        )
        self._orchestrator = self._build_orchestrator(self.config)

    def _build_orchestrator_config(self, config: CouncilConfig) -> OrchestratorConfig:
        """Convert CouncilConfig to OrchestratorConfig."""

        return OrchestratorConfig(
            timeout=config.timeout,
            max_provider_calls=config.max_provider_calls,
            overall_timeout=config.overall_timeout,
            prompt_cache_auto=config.prompt_cache_auto,
            cost_per_1k_input=dict(config.cost_per_1k_input),
            cost_per_1k_output=dict(config.cost_per_1k_output),
            max_retries=config.max_retries,
            enable_artifacts=config.enable_artifact_store,
            enable_health_check=config.enable_health_check,
            enable_graceful_degradation=config.enable_graceful_degradation,
            models=config.models,
            provider_configs=config.provider_configs,
            system_context=config.system_context,
            context_metadata=dict(config.context_metadata),
            mode=config.mode,
            model_pack=config.model_pack,
            model_overrides=dict(config.model_overrides),
            reasoning_profile=config.reasoning_profile,
            execution_profile=config.execution_profile,
            budget_class=config.budget_class,
            required_capabilities=list(config.required_capabilities),
            disable_local_evidence=config.disable_local_evidence,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            runtime_profile=config.runtime_profile,
            output_schema=config.output_schema,
        )

    def _build_orchestrator(self, config: CouncilConfig) -> Orchestrator:
        """Create an orchestrator instance from CouncilConfig."""

        return Orchestrator(
            providers=config.providers,
            config=self._build_orchestrator_config(config),
        )

    async def run(
        self,
        task: str,
        subagent: str = "router",
        *,
        follow_router: bool | None = None,
    ) -> CouncilResult:
        """Run a council task.

        Args:
            task: The task description.
            subagent: Subagent type (router, planner, researcher, drafter, critic, synthesizer).
            follow_router: When true, execute the router recommendation after a router run.

        Returns:
            CouncilResult with the result.
        """
        effective_follow_router = (
            follow_router if follow_router is not None else self.config.follow_router
        )
        if effective_follow_router and subagent != "router":
            raise ValueError("follow_router can only be used when subagent='router'")

        if effective_follow_router and (
            self.config.max_provider_calls is not None or self.config.overall_timeout is not None
        ):
            raise ValueError(
                "Run limits require a single subagent. Select the target without --route."
            )
        initial_result = await self._orchestrator.run(task=task, subagent=subagent)
        if not effective_follow_router:
            return initial_result

        return await self._run_router_follow_up(task, initial_result)

    async def _run_router_follow_up(self, task: str, router_result: CouncilResult) -> CouncilResult:
        """Run the subagent selected by the router, if the router result is usable."""

        if not router_result.success or not isinstance(router_result.output, dict):
            return router_result

        routed_subagent = router_result.output.get("subagent_to_run")
        routed_mode = router_result.output.get("mode")

        if not isinstance(routed_subagent, str) or routed_subagent in ("", "router"):
            return router_result

        routed_mode_value = routed_mode if isinstance(routed_mode, str) else None
        routing_model_pack = router_result.output.get("model_pack")
        routing_execution_profile = router_result.output.get("execution_profile")
        routing_budget_class = router_result.output.get("budget_class")
        routing_required_capabilities = router_result.output.get("required_capabilities")

        routed_config = self.config.model_copy(
            update={
                "mode": routed_mode_value,
                "model_pack": routing_model_pack if isinstance(routing_model_pack, str) else None,
                "execution_profile": (
                    routing_execution_profile
                    if isinstance(routing_execution_profile, str)
                    else None
                ),
                "budget_class": routing_budget_class
                if isinstance(routing_budget_class, str)
                else None,
                "required_capabilities": [
                    capability
                    for capability in routing_required_capabilities
                    if isinstance(capability, str)
                ]
                if isinstance(routing_required_capabilities, list)
                else [],
            }
        )
        routed_orchestrator = self._build_orchestrator(routed_config)
        cancellation: _CouncilRunCancelled | None = None
        try:
            routed_result = await routed_orchestrator.run(task=task, subagent=routed_subagent)
        except _CouncilRunCancelled as exc:
            routed_result = exc.result
            cancellation = exc

        routed_result.cost_estimate = _combine_cost_estimates(
            router_result.cost_estimate, routed_result.cost_estimate
        )
        if routed_result.execution_plan is None:
            routed_result.execution_plan = {}
        child_status = routed_result.execution_status
        routed_result.execution_plan["routed_execution_status"] = child_status
        routed_result.execution_plan["routed_via_router"] = True
        routed_result.execution_plan["routing_subagent"] = routed_subagent
        routed_result.execution_plan["routing_mode"] = routed_mode_value
        routed_result.execution_plan["routing_model_pack"] = routing_model_pack
        routed_result.execution_plan["routing_execution_profile"] = routing_execution_profile
        routed_result.execution_plan["routing_budget_class"] = routing_budget_class
        routed_result.execution_plan["routing_required_capabilities"] = (
            routing_required_capabilities
        )

        routed_result.routed = True
        routed_result.routing_decision = dict(router_result.output)
        routed_result.routing_execution_plan = {
            **dict(router_result.execution_plan or {}),
            "execution_status": router_result.execution_status,
            "run_id": router_result.run_id,
            "provider_errors": router_result.provider_errors,
            "degradation_report": router_result.degradation_report,
        }
        if router_result.execution_status == "degraded" and routed_result.success:
            if not routed_result.execution_plan.get("degraded_output"):
                routed_result.execution_plan["degraded_output"] = {"source": "routing"}
            routed_result.execution_plan.setdefault("degradation_notes", []).append(
                "Routing was degraded; inspect routing_execution_plan before accepting the result."
            )
            routed_result = CouncilResult.model_validate(routed_result.model_dump())
            if routed_result.execution_status != child_status:
                # The returned child ID is also the final workflow handle. Keep
                # the child's own status above while finalizing aggregate coverage.
                routed_orchestrator._finish_run(routed_result)
        if cancellation is not None:
            cancellation.result = routed_result
            raise cancellation
        return routed_result

    async def doctor(self) -> dict[str, Any]:
        """Check provider availability.

        Returns:
            Dict mapping provider names to their health status.
        """
        return await self._orchestrator.doctor()

    @property
    def providers(self) -> list[str]:
        """Get the list of configured providers."""
        return self.config.providers

    @classmethod
    def available_subagents(cls) -> list[str]:
        """Get list of accepted subagent identifiers, including compatibility aliases."""
        return [
            "router",
            "planner",
            "assessor",
            "researcher",
            "drafter",
            "architect",
            "implementer",
            "critic",
            "reviewer",
            "test-designer",
            "synthesizer",
            "shipper",
            "red-team",
        ]


def _combine_cost_estimates(
    first: CostEstimate | None, second: CostEstimate | None
) -> CostEstimate:
    """Combine router and child usage without inventing missing stage costs."""
    stages = [item for item in (first, second) if item is not None]

    def merge(field: str) -> dict[str, int]:
        combined: dict[str, int] = {}
        for item in stages:
            for key, value in getattr(item, field).items():
                combined[key] = combined.get(key, 0) + value
        return combined

    reasons = [reason for item in stages for reason in item.incomplete_reasons]
    if len(stages) != 2:
        reasons.append("Router or child usage unavailable")
    amounts = [item.reported_usage_estimate_usd for item in stages]
    return CostEstimate(
        provider_calls=merge("provider_calls"),
        started_provider_calls=merge("started_provider_calls"),
        provider_input_tokens=merge("provider_input_tokens"),
        provider_output_tokens=merge("provider_output_tokens"),
        provider_usage_verified={
            provider: len(stages) == 2
            and all(
                item.provider_usage_verified.get(provider, False)
                for item in stages
                if provider in item.provider_calls or provider in item.started_provider_calls
            )
            for provider in set(merge("provider_calls")) | set(merge("started_provider_calls"))
        },
        tokens=sum(item.tokens for item in stages),
        total_input_tokens=sum(item.total_input_tokens for item in stages),
        total_output_tokens=sum(item.total_output_tokens for item in stages),
        estimated_cost_usd=None,
        reported_usage_estimate_usd=sum(a for a in amounts if a is not None)
        if len(stages) == 2 and all(a is not None for a in amounts)
        else None,
        incomplete_reasons=reasons,
    )
