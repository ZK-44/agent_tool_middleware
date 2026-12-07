"""FastAPI application factory and async lifespan wiring."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from tool_governance import __version__
from tool_governance.api import (
    guardrail_router,
    health_router,
    hitl_router,
    proxy_router,
    registry_router,
    router_api_router,
    session_router,
)
from tool_governance.config import AppSettings, load_settings
from tool_governance.core.executor import (
    AuditReportStore,
    GovernanceProxyService,
    SandboxedToolExecutor,
    ToolHandlerFn,
)
from tool_governance.core.guardrail import (
    GuardrailService,
    HITLManager,
    IntentAnchoredTrajectoryJudge,
    JudgeModelBackend,
    Tier1RuleEngine,
    UnconfiguredJudgeBackend,
)
from tool_governance.core.registry import (
    SchemaCanonicalizer,
    StaticRiskClassifier,
    ToolRegistryService,
)
from tool_governance.core.router import DebiasedRouterService
from tool_governance.core.session import SessionManager
from tool_governance.infra import (
    SQLiteToolStore,
    build_embedding_client,
    build_llm_client,
    configure_logging,
    get_audit_logger,
)


def create_app(
    settings: AppSettings | None = None,
    *,
    judge_backend: JudgeModelBackend | None = None,
    tool_handlers: dict[str, ToolHandlerFn] | None = None,
) -> FastAPI:
    """Create and configure the Tool-Governance Middleware FastAPI application."""
    cfg = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(level=cfg.log_level, json_output=cfg.log_json)
        audit_logger = get_audit_logger()

        cleaner_llm = build_llm_client(cfg.cleaner_llm)
        main_llm = build_llm_client(cfg.main_llm)
        judge_llm = build_llm_client(cfg.judge_llm)
        embedder = build_embedding_client(cfg.embedding)
        store = SQLiteToolStore(cfg.registry.db_path)

        canonicalizer = SchemaCanonicalizer(llm_client=cleaner_llm)
        risk_classifier = StaticRiskClassifier(overrides=cfg.registry.risk_overrides)
        registry_service = ToolRegistryService(
            store=store,
            canonicalizer=canonicalizer,
            risk_classifier=risk_classifier,
            embedder=embedder,
            audit_logger=audit_logger,
        )
        router_service = DebiasedRouterService(
            registry=registry_service,
            config=cfg.router,
            main_llm=main_llm,
            audit_logger=audit_logger,
        )
        session_manager = SessionManager(audit_logger=audit_logger)
        hitl_manager = HITLManager(
            session_manager=session_manager,
            audit_logger=audit_logger,
        )
        trajectory_judge = IntentAnchoredTrajectoryJudge(
            backend=judge_backend or UnconfiguredJudgeBackend(),
            hitl_manager=hitl_manager,
            config=cfg.guardrail,
            audit_logger=audit_logger,
        )
        guardrail_service = GuardrailService(
            session_manager=session_manager,
            tier1_engine=Tier1RuleEngine(),
            tier2_judge=trajectory_judge.evaluate,
            audit_logger=audit_logger,
        )
        executor = SandboxedToolExecutor()
        for tid, handler in (tool_handlers or {}).items():
            executor.register_handler(tid, handler)
        audit_store = AuditReportStore()
        proxy_service = GovernanceProxyService(
            registry=registry_service,
            router=router_service,
            sessions=session_manager,
            guardrail=guardrail_service,
            hitl=hitl_manager,
            executor=executor,
            audit_store=audit_store,
        )

        app.state.settings = cfg
        app.state.audit_logger = audit_logger
        app.state.main_llm = main_llm
        app.state.cleaner_llm = cleaner_llm
        app.state.judge_llm = judge_llm
        app.state.embedder = embedder
        app.state.tool_store = store
        app.state.registry_service = registry_service
        app.state.router_service = router_service
        app.state.session_manager = session_manager
        app.state.hitl_manager = hitl_manager
        app.state.trajectory_judge = trajectory_judge
        app.state.guardrail_service = guardrail_service
        app.state.executor = executor
        app.state.audit_store = audit_store
        app.state.proxy_service = proxy_service

        audit_logger.emit("service_started", version=__version__, environment=cfg.environment)
        try:
            yield
        finally:
            await cleaner_llm.aclose()
            await main_llm.aclose()
            await judge_llm.aclose()
            await embedder.aclose()
            store.close()
            audit_logger.emit("service_stopped")

    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(registry_router)
    app.include_router(router_api_router)
    app.include_router(session_router)
    app.include_router(guardrail_router)
    app.include_router(hitl_router)
    app.include_router(proxy_router)
    return app


app = create_app()
