# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## 0.11.1

- Raise the default output allowance for OpenRouter GLM 5.3 with high
  reasoning to 16,000 tokens per phase. Reasoning can consume the entire
  allowance before a visible answer. This change can increase cost and
  latency. Explicit limits and the bounded profile still take precedence.
- Require OpenAI Python SDK 1.58.0 or later for the OpenAI extra. Earlier
  versions cannot send both `max_completion_tokens` and `reasoning_effort`.
- Refresh the repository dependency lock. Existing installations keep their
  installed versions until upgraded.
- Check minimum-direct, latest-compatible and locked dependencies across
  Python 3.10–3.12 on Linux, macOS and Windows. The matrix requires the
  selected synthetic provider and CLI parser tests to pass.
- HTTPX 0.29.0 remains affected by CVE-2026-142228 and CVE-2026-142229.
  On Python 3.10, OpenAI and Anthropic still resolve to HTTPX2 2.14.0,
  which lacks the fixes in HTTPX2 2.18.0 and 2.18.2. The lock uses HTTPX2
  2.18.4 on Python 3.11 and later.

## 0.10.0

- Add the opt-in Antigravity CLI provider for supplementary Google drafts
  using existing Google Cloud ADC.

## 0.9.6

- Require Pydantic 2.14.4 or newer. This includes the fixes for
  CVE-2026-133429 and CVE-2026-133424.
- Require websockets 17.4 or newer in the Google provider extras on Python
  3.11 and later to address GHSA-6m5v-9gmr-5665. Python 3.10 retains its
  existing Google SDK and websockets resolution.

## 0.9.5

- Ask built-in reviewers to put key findings and test recommendations first
  so they can survive draft compaction during critique and synthesis.

## 0.9.4

- Report a busy local Vertex slot as a skip before dispatch. Retain the
  degraded review result and expose the failure category in the attempt record.
- Document how callers can distinguish a usable degraded verdict from a failed
  run or an unmet review gate.

## 0.9.3

- Limit Vertex AI slot waits to five seconds per attempt. Keep queue wait,
  generation and retries within one request deadline. Report a busy local
  slot separately from deadline expiry and allow other providers to continue.
- Include verified reasoning and visible output counts in the diagnostic when
  a token-capped response returns no usable text.
- Qualify Codex 0.170.0 shared ChatGPT login for exact macOS ARM and Linux
  x86-64 inventories and tested request contexts.

## 0.9.2 - 2026-11-15

- Qualify shared ChatGPT login for the exact Codex 0.169.0 macOS ARM and
  Linux x86-64 inventories and tested request contexts. Other builds and
  contexts remain fail-closed.

## 0.9.1 - 2026-11-15

- Recognize Python 3.10 asyncio timeouts when deciding synthesis fallback.
- Allow a higher default output budget for high-reasoning GLM 5.2 on OpenRouter;
  explicit limits and the bounded runtime profile remain in effect.
- Add the synthetically qualified Linux x86-64 Codex 0.167.2 shared-login
  record. Other Linux builds and contexts still fail closed.

- Enable schema-constrained output for Gemini 4 Hydrogen on Gemini and Vertex,
  and apply the Gemini 4 reasoning output allowance while preserving explicit limits.
- Update the locked OpenAI Python SDK from 3.46.0 to 3.50.0 and Anthropic SDK
  from 2.6.0 to 2.8.0; direct SDK wire tests cover Python 3.10 and 3.12.
- Update the locked Typer version from 0.28.0 to 0.29.1 and Google Auth from
  2.62.1 to 2.62.2; CLI and provider tests cover Python 3.10 and 3.12.
- Require Node.js 26.13.1 or newer within the 26.x line for native CLI
  qualification CI, incorporating the November 2026 security fixes.
- Codex ChatGPT authentication uses the native selected login home instead of
  copying refreshable credentials. This path requires a qualified Codex
  0.167.0 or 0.167.2 build and matching compatibility record; other versions
  fail closed. Native global instructions are included and native rules are not
  explicitly suppressed, while user config is ignored for generation. A
  same-workspace login change can select a different current user.
- Codex ChatGPT sessions no longer include raw CLI stdout in response metadata
  or raw CLI error details in failures, because tokens can rotate after the
  initial redaction snapshot. Safe error categories remain available.
- Cost reporting: `cost_estimate.estimated_cost_usd` is now nullable and is
  currently null for new runs because complete billing data is unavailable.
  Clients must check for null before formatting or arithmetic. The optional
  `reported_usage_estimate_usd` is a flat-rate approximation for normalized
  reported tokens, not a provider bill. It can omit charges and usage. The
  configured rates are supplied through `CouncilConfig`; existing saved results
  retain their previous values. Source usage is verified only when provider
  counters are sufficiently complete; otherwise the scoped estimate is unknown.
- Correct Codex cached-input double counting, preserve Claude Code cache
  creation usage, and retain terminal stream usage when providers supply it.
- Reject impossible cache-read counters instead of reporting false cache hits,
  retain explicit zero readings, and recognize OpenRouter's nested cache writes.
- Add an explicit default-off automatic prompt-cache control to Council and its
  CLI; provider capability decisions and cache observations remain visible.
- Skip the alternate inline-schema synthesis retry after provider timeout;
  timeout alone does not establish a schema incompatibility.
- Distinguish timeouts before a provider call starts from upstream timeouts,
  and record local queue or scheduling wait separately from cancellation cleanup.
- In planning and security modes, distinguish sourced requirements and reachable
  control flow from model assumptions and drafts.
- Evaluation reports now distinguish degraded runs and incomplete case coverage.

## [0.8.11] - 2026-11-12

### Fixed
- Preserve supported reasoning and structured output for current OpenAI models,
  and omit sampling parameters that conflict with reasoning.
- Support Gemini 4 Argon and Carbon structured outputs, reject unsupported thinking
  settings, and give their reasoning requests a larger default output allowance.
- Retain full review evidence when it fits the provider budget and record bounded
  provider finish and token usage details for diagnosing empty responses.

### Changed
- Update the Google Gen AI SDK lock where compatible with the Python version.

See the [0.8.11 release notes](docs/releases/0.8.11.md) for scope and limits.

## [0.8.10] - 2026-11-07

### Changed
- Align the packaged skill, plugin metadata and current release references with
  the 0.8.10 package. Keep Codex 0.167.0 qualification evidence linked to 0.8.9.

See the [0.8.10 release notes](docs/releases/0.8.10.md) for scope and limits.

## [0.8.9] - 2026-11-07

### Added
- Qualify Codex CLI 0.167.0 npm builds for the six macOS, Linux and Windows
  ARM64/x86-64 platforms and add the tested request contexts to the record.

### Fixed
- Adapt direct Anthropic and Vertex Anthropic requests to supported SDK
  signatures and model/API constraints. The Anthropic SDK minimum is 0.87.0.
  Requests omit incompatible temperature options while preserving supported
  reasoning, structured output and Vertex request behavior.
- Keep Gemini API requests on `v1beta` by default across Google GenAI SDK
  versions, while honoring `GOOGLE_GENAI_API_VERSION` overrides.

### Changed
- Refresh the dependency lock to current compatible releases, including
  Pydantic 2.14.3 and Python-marker-specific Google GenAI versions.

See the [0.8.9 release notes](docs/releases/0.8.9.md) for verification scope
and limitations.

## [0.8.8] - 2026-10-29

### Added
- Qualify npm Codex CLI 0.166.0 on macOS, Linux and Windows for ARM64 and
  x86-64. The macOS ARM64 entry also covers a verified common Homebrew/npm
  snapshot; Intel Homebrew remains unverified for this build.

## [0.8.7] - 2026-10-29

### Fixed
- Resolve official npm and pnpm Codex launchers to their native platform binary
  before record verification, without executing JavaScript or shell launchers.
- Restore native Windows admission, PE executable validation, private runtime
  copying, isolated user paths and read-only snapshot cleanup, including a
  one-second bound for transient sharing locks. Existing Windows
  direct-child termination and the same-user trust boundary are unchanged.
- Explain that an admission failure can be a missing build, model, authentication,
  reasoning or output context instead of reporting every failure as changed files.

### Added
- Native CI qualification on macOS, Linux and Windows for ARM64 and x86-64,
  using synthetic credentials, loopback responses and unsolicited tool-call tests.
- Qualified Codex 0.165.0 records for all six platform/architecture combinations,
  plus Linux x86-64 Codex 0.162.1. They cover `gpt-6.1-sol`, default/high
  reasoning, text/JSON schema, ChatGPT and the supported API-key routes.

No runtime dependencies or authentication configuration changed. See the
[release verification matrix](docs/releases/0.8.7.md) for evidence and limits.

## [0.8.6] - 2026-10-29

### Changed
- Report incomplete Codex temporary-runtime cleanup when the request otherwise
  succeeds, including when its caller is handling an unrelated exception.
- When Council has no selected Codex model, Council uses the model from
  the selected Codex configuration. If neither selects a model, it requests an
  explicit selection; it does not substitute a hardcoded model.
- Codex now uses a separately maintained compatibility record and a
  verified private runtime copy instead of an exact-version generation gate.
  Each build and request context must be independently qualified. Unknown or
  changed builds, expired records and unavailable records fail closed. The
  initial record covers macOS arm64 with ChatGPT authentication and selected
  models and reasoning modes; other previously usable contexts fail closed.

### Fixed
- Capture Claude CLI help with a bounded terminal stream and bounded pipe
  fallback, so help truncated by pipe buffering does not incorrectly report
  missing controls. Required permission values must still be advertised;
  missing or incomplete controls fail closed.
- Raise the Google GenAI minimum to 1.52.0 for the Gemini, Google and Vertex
  extras. Raise the Pydantic, PyYAML and Typer minimums to 2.10.6, 6.0.1 and
  0.20.1 respectively, and update lockfile requirement metadata.

### Testing and limitations
- Exercise OpenAI, Anthropic, OpenRouter, Gemini and Vertex SDK request and
  response paths with synthetic in-memory transports and credentials.
- Codex CLI builds require independent qualification before their contexts can be
  admitted by the separately maintained compatibility record.

See [the release record](docs/releases/0.8.6.md) for evidence and limitations.

## [0.8.5] - 2026-10-23

### Security
- Automatic evidence searches no longer follow file or search-root symlinks to
  content outside the selected repository. Reads validate containment and use
  descriptor-relative, no-follow opens for every component, including replacements
  between discovery and reading. Only regular files are read; unsupported platforms
  skip automatic file-content searches with a warning rather than use an unsafe fallback.
- Published requirements now enforce AnyIO >=4.14.2 and certifi >=2026.10.19;
  Google/Gemini/Vertex extras enforce urllib3 >=2.8.0. The lock integrates the
  corresponding dependency updates and resolves AnyIO 4.15.1, certifi 2026.10.23,
  urllib3 2.8.0 and the required typing-extensions 4.16.0 update.
- In-repository links and source anchors remain supported. Explicit `--files`
  selection is unchanged. This is not a general filesystem sandbox.

See [the release record](docs/releases/0.8.5.md) for evidence and limitations.

## [0.8.4] - 2026-10-09

See [the release record](docs/releases/0.8.4.md) for scope and verification.

### Fixed
- Claude CLI no longer rejects routine updates because their exact build is
  absent from a hardcoded list. Admission checks required option definitions
  on every request, with auth-route and optional-effort awareness, within the
  existing deadline. Missing controls fail before prompt dispatch; isolation,
  managed-policy checks and terminal validation are not relaxed.
- Claude doctor/compiler metadata distinguish capability advertisement from
  authentication, generation and native behavioral proof. Codex's version policy
  is unchanged. Current docs and the shipped skill explain the separate policies.

## [0.8.3] - 2026-10-06

Tested candidate, not a publication or global-install claim. See
[the release record](docs/releases/0.8.3.md) for exact proof and limitations.

### Reporting Repair Scope
- Resolve omitted models from instantiated adapter defaults before capability
  compilation through an optional, non-abstract `resolve_model` hook. The hook
  is backward compatible, does not re-read the environment or change defaults,
  and preserves explicit model choices. Attempt metadata distinguishes
  `adapter_resolved_model` from requested and reported models; resolution is not
  explicit selection or provider confirmation.
- Restore schema forwarding for OpenAI's `gpt-5.4` default. Existing policy still
  forwards reasoning controls only for o-series models, not `gpt-5.4`; the
  capability matrix is unchanged and o-series controls have regression coverage.
- Add a built-in-reviewer prompt boundary that treats bounded prepared-coverage
  metadata as data, not source evidence. Security/custom schemas are unchanged;
  no task-intent detector or semantic regex filter. Public result schemas are
  unchanged; the optional adapter hook above is additive.
- Remove the prose-manufacturing reviewer fallback and its exclusive helpers.
  Schema-validation exhaustion fails while preserving drafts, critique and errors;
  invalid raw synthesis is artifact-only if storage succeeds. Exception-triggered
  fallback to an existing schema-valid JSON draft remains degraded, not proof
  of semantic truth.
- Admit exact Codex 0.160.1 with version-specific tool controls that preserve
  authentication, selected model and reasoning effort. The unchanged `gpt-5.4`
  default is absent from its tested catalog; an explicit supported model is
  required. This is not universal model or future-version support.
- Use `execution_status` across JSON, Markdown and console; a legacy success
  boolean does not establish full review coverage or correct findings.
- Separate file ingestion from delivered source coverage and downstream draft
  compaction, including profile 0 and submitted versus unsent candidates. Only
  submitted evidence cuts count toward compaction-based degradation. Keep
  pipeline limitations separate from findings about the reviewed source.
- Account for executed retries and synthesis attempts, including failed calls
  before fallback, excluding queued requests that never start the adapter;
  retain completed evidence on handled cancellation.
- Preserve phase/provider artifact occurrences and expose persistence errors.
  Hard-killed `running` ledger rows are not liveness proof and are not repaired
  automatically.
- Distinguish Council runtime identity, selected native executable/version and
  requested model for CLI and library callers; do not label the requested model
  provider-confirmed. Persist allowlisted `started`/`settled` execution manifests;
  the settled snapshot precedes ledger finalization. Hard kills may retain only
  the start snapshot, not later native identity; no heartbeat or repair is added.
- Reject provider-prefixed `provider:model` mappings while preserving official
  slash namespaces and colon suffixes in literal model IDs.
- Update shipped skill, command and plugin target to 0.8.3. Document approved
  exact-version uv tool reinstalls that replace the executable and stored pin,
  rather than treating isolated test installs as global upgrades.

### Verification Boundary
- Full source suite: 1,237 passed, 52 opt-in skipped, 84% coverage. Dev-only
  CI-equivalent suite: 1,222 passed, 67 skipped, including 15 additional optional
  SDK skips. Isolated installed-v5 regressions: 155 passed; source byte-identical.
- Contained native checks: 34/34 cases on Codex 0.160.1 with configured
  `gpt-6.1-sol`, 34/34 on Codex 0.149.1, and 23 unchanged Claude native cases.
  Codex 0.153.3 retains historical native evidence and synthetic coverage, with
  no fresh native matrix.
- Final v5 API attribution acceptance passed with one OpenAI synthesis and
  restored `gpt-5.4` schema forwarding; reasoning remains dropped by existing
  policy. Partial source/draft coverage was truthfully degraded, not a full review.
- Claude's explicit-model v4 caller passed. The original Codex v4 caller failed
  to read its completed result; a later read-only correction passed without a
  Council rerun or full caller re-pass. Hermes remains deferred. Copied-contract
  tests do not certify an installed plugin. Publication/global-install receipts
  remain separate from this candidate verification.

## [0.8.2] - 2026-10-06

### Fixed
- Native CLI compatibility admits separately verified releases instead of one
  exact version: Codex 0.149.1 and 0.153.3; Claude Code 2.1.288 through 2.1.292.
  Errors and doctor identify the executable/version. Unknown updates still fail
  closed; no unverified range or isolation bypass is introduced. (#64)
- Synthesis compaction retains draft findings even when full source context is
  omitted. Requests that cannot fit the provider budget are not sent. Reviews
  cannot accept an explicit zero-files result when files were supplied, or
  manufacture an approving fallback without findings. (#63)
- Mixed chunked and whole-file drafts preserve downstream context containment;
  a whole-file peer cannot restore the raw source after a chunked peer. (#63)
- Downstream evidence-size metadata counts retained material, not omitted raw
  context. Exception diagnostics respect suppressed/redacted context and stop
  safely when a cause chain contains a cycle.
- Empty and whitespace-only generations fail with `empty_response`, provider,
  phase, sanitized finish reason, and tool-call presence. They are not retried as
  transport errors. All-empty drafts stop before critique and synthesis, including
  when graceful degradation is disabled. (#65, #67)
- Chunked drafts honor an explicit `--max-tokens` value instead of silently
  reducing it to the 900-token default chunk cap. This allows a caller to raise
  an insufficient output budget without changing models or reasoning. (#67)
- Vertex preserves function-call metadata without executing calls or treating
  thought text as answers. OpenRouter preserves empty-response stop metadata.
  Deep doctor probes no longer report an empty response as successful. (#65, #67)
- OpenRouter no longer treats JSON found in reasoning fields as a final answer,
  including structured-output requests with empty final content. (#67)

### Changed
- `--timeout` accepts 10 through 3600 seconds per provider attempt. The default
  remains 120 seconds; bounded-profile caps and finite cancellation cleanup stay
  unchanged. This is not a whole-workflow deadline. (#66)
- Existing per-file truncation metadata also appears as structured
  `degradation_report.context_warnings`. File caps remain 50,000 characters per
  file and 200,000 total; truncated reviews remain degraded. (#66)
- Shipped skill and command guidance requires 0.8.2 and explains partial context,
  empty responses, per-attempt budgets, and the limits of doctor probes.

## [0.8.1] - 2026-10-05

### Fixed
- CLI provider adapters distinguish terminal completion from intermediate text
  and structured errors. Codex preserves system instructions in its native
  instruction channel instead of dropping them.
- Provider attempt deadlines include queue wait and subprocess discovery.
  Cancellation no longer leaves an abandoned waiter that can later take a slot.
- Codex and Claude request waits preserve cancellation when subprocess startup
  or generation completes concurrently, including on Python 3.10. Cleanup keeps
  its separate finite allowance and cannot turn cancellation into a successful
  provider response.
- Native model-capacity and overload responses use the existing transient retry
  policy instead of being misclassified as permanently unavailable models.
  Retry limits and permanent auth, billing and unsupported-model handling remain
  unchanged.
- Native response metadata such as `fallback_credit` no longer turns an
  authentication or rate-limit failure into a false billing error.
- Whole-file reviews no longer imply degraded execution solely because the
  default local Git-diff collector has no diff. Missing explicitly requested
  caller/router capabilities still make execution degraded; pending evidence
  remains inspectable and completion does not certify evidence sufficiency.
- Default-mode critique can omit the full output-schema dump before shortening
  drafts further when the first prompt exceeds its provider budget. Reference
  material and final schema handling are unchanged; metadata and a warning expose
  the omission rather than implying equivalent schema-specific critique.
- Explicit missing or entirely skipped reference files fail before provider
  calls. Partial truncation remains visible and marks the result degraded.

### Added
- An additive `execution_status` result field: `completed`, `degraded`, `failed`,
  or `cancelled`. A review verdict such as `request_changes` is not an execution
  failure. Callers must inspect status and diagnostics, not only exit code.
- A portable invocation contract for Codex, Claude Code, Hermes and generic
  subprocess callers, including executable identity and full result capture.

### Changed
- Failed runs now exit 1; parser errors remain 2 and handled SIGINT/SIGTERM use
  130/143. Valid degraded results retain exit 0 with `success: true`.
- JSON runs separate diagnostics from stdout. Result files are written atomically;
  explicit Markdown file output remains supported. JSON dry runs are labelled
  `kind: plan` and `execution_status: not_executed`.
- Native CLI request controls require a verified CLI contract. Reasoning mappings
  record supported effort or explicitly uncontrolled behavior; omission does not
  establish that native reasoning is off.
- Claude and Codex CLI compilation explicitly records that `max_tokens` is not
  an enforced whole-generation output limit. Request deadlines remain separate
  from token limits; API provider mappings are unchanged.

## [0.8.0] - 2026-07-22

### Fixed
- Windows: CLI provider adapters (Claude Code, Codex, Gemini) no longer hit
  the ~32KB `CreateProcess` command-line cap on large prompts. Prompts travel
  via stdin instead of argv — piped directly for Claude Code and Gemini, via a
  scoped temp file for Codex (which streams stdout itself). (#54, thanks
  @GalGreenfield)
- Codex CLI adapter surfaces `turn.failed` events instead of returning empty
  success: Codex exits 0 when the server rejects a request (e.g. an
  unsupported model), and both the streaming and batch result paths previously
  keyed failure off the exit code alone. (#42, thanks @beysa)
- OpenRouter structured output strips JSON-Schema number-range keywords
  (`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`,
  `multipleOf`, `$schema`) that some routed providers reject with a 400,
  which could kill whole runs with "Below minimum required providers". (#55)
- Claude Code CLI adapter authenticates again on subscription/keychain and
  Vertex machines: `--bare` (which restricts auth to `ANTHROPIC_API_KEY`) is
  now passed only when that key is set, with equivalent isolation flags
  otherwise, and the subprocess env allowlist keeps `USER`/`LOGNAME` (and
  Windows `USERNAME`/`USERPROFILE`/`APPDATA`/`LOCALAPPDATA`) plus OAuth-token
  and Vertex variables the CLI needs to resolve credentials.
- Gemini CLI adapter no longer fails headless runs with "not running in a
  trusted directory": the isolated `GEMINI_CLI_HOME` has no trust store, so
  the adapter passes `--skip-trust` (tool use remains gated by
  `--approval-mode`).
- `llm_council.__init__` resolves `tomllib` via `sys.version_info` instead of
  `try/except`, fixing mypy inconsistencies across interpreter versions.

### Security
- CLI subprocesses no longer run from the caller's working directory. The
  Gemini CLI runs from its empty isolated home (so `--skip-trust` can never
  trust a directory carrying a malicious project `.gemini/` config whose MCP
  servers would spawn at startup), and the Claude Code CLI runs from an empty
  scratch directory (so `CLAUDE.md` auto-discovery cannot inject
  attacker-controlled context on the non-`--bare` path).

### Removed
- Dead code flagged by vulture across engine, providers, registry, storage,
  and subagents modules. This drops previously importable but unused public
  symbols from the published package: `FAST_MODEL`, `REASONING_MODEL`,
  `CODE_MODEL`, `CRITIC_MODEL` (providers.openrouter), `AGENT_CLASSES`,
  `create_agent` (registry.base_agent), `cleanup_old_artifacts`
  (storage.artifacts), `Summarizer.get_total_tokens_saved`, and
  `ModelOverrides.get_for_provider`. Import them from your own code if you
  relied on them; they had no in-repo callers.

### Changed
- CI/publish pipeline moved to `actions/checkout@v7`,
  `actions/upload-artifact@v7`, `actions/download-artifact@v8`, and
  `codecov/codecov-action@v7`; dev lockfile picked up pygments 2.20.0,
  idna 3.15, pytest 9.0.3, and pyasn1 0.6.4.
- Repository housekeeping: agent tooling rules documented in `AGENTS.md`;
  internal planning files are no longer tracked.

### Thanks
- @GalGreenfield for finding and fixing the Windows command-line-length
  failure across all three CLI adapters (#54).
- @beysa for root-causing the silent `turn.failed` empty-success bug in the
  Codex adapter (#42).
- @ahmedmelhady7 for the task-adaptive-protocol exploration (#36) — closed
  for now, but the direction and the classifier test discipline informed the
  roadmap discussion.

## [0.7.18] - 2026-06-10

### Added
- Cross-provider prompt-cache support with provider-specific behavior instead
  of a false universal cache switch.
- Anthropic automatic prompt-cache controls, OpenRouter route-gated
  `cache_control`, OpenAI cache telemetry parsing, and Gemini/Vertex
  cached-content lifecycle support.
- Gemini API and Vertex Gemini cached-content lifecycle handling for create,
  TTL refresh, expiry recreation, best-effort cleanup, billing warnings, and
  response metadata.
- Streaming cached-content cleanup support with a final metadata-only response
  chunk on successful streams.
- Live proof for OpenRouter, Gemini API, and Vertex Gemini non-streaming cache
  paths, plus regression tests for streaming cleanup and partial-output expiry
  behavior.

### Changed
- Provider documentation now describes cache request controls separately from
  observed cache telemetry and live-proof status.
- Packaged council skill and development guide now target `0.7.18`.

### Fixed
- Streaming cached-content requests no longer bypass cleanup.
- Streaming cached-content expiry retry is suppressed after partial output has
  already been yielded, avoiding duplicated or concatenated streamed content.
- Created cached-content resources are cleaned up on generation failure when
  `delete_after=True`.

## [0.7.17] - 2026-06-01

### Added
- `council run --format <json|markdown>` (alias `md`) renders council results as clean, human-readable Markdown — status heading, Output/Errors, Critique, Metrics, and Routing sections — honored for both stdout and `--output` file writes. Precedence: `--format` > `--json` > config `output_format`; default behavior (rich panel) is unchanged and `--json` now maps to `--format json`.

### Changed
- Refreshed `CLAUDE.md` to v0.7.17: documented the new `--format` option, corrected the version header, and replaced stale issue references with current state.

## [0.7.16] - 2026-04-09

### Fixed
- Bounded review draft chunking now comes from a centralized provider budget policy instead of provider-name heuristics, with explicit execution metadata for strategy, estimates, envelopes, and chunk reasons
- Review-mode markdown file context is now sliced into heading-aware evidence packs with anchored source metadata, instead of relying only on first-byte truncation
- Downstream critique and synthesis phases now consume normalized chunk findings and quoted evidence excerpts instead of silently replaying the full raw file bundle after chunked drafts
- OpenRouter bounded `critic --mode review` runs now skip impossible over-budget critique calls and return a conservative reviewer fallback object when repeated synthesis responses fail JSON validation

### Changed
- Added large-review observability to the execution plan, including truncation warnings, slicing metadata, per-phase prompt sizing, and bounded prompt-compaction decisions
- Updated the OpenRouter quickstart, packaged skill metadata, and Claude plugin version for the `0.7.16` release

## [0.7.15] - 2026-04-08

### Fixed
- Added provider-aware request compilation across all current providers so generic council options are transformed, downgraded, or dropped explicitly per provider/model instead of relying on scattered adapter-only behavior
- OpenRouter deep doctor now preserves upstream HTTP payload text and only reports a configured-model migration hint when the probe failure actually signals model deprecation
- Source-tree version detection now prefers the checkout version instead of leaking a previously installed wheel version into `PYTHONPATH=src` runs

### Changed
- Refreshed the packaged OpenRouter quickstart, council skill, and Claude plugin metadata to the `0.7.15` release surface

## [0.7.14] - 2026-04-07

### Fixed
- CLI config loading now expands `${ENV_VAR}` placeholders before YAML parsing and forwards `api_key` into provider constructor kwargs, so documented provider config entries actually work
- OpenRouter `qwen/qwen3-max-thinking` synthesis now succeeds in council runs when configured through `config.yaml`, including the local-source planner smoke test with config-only credentials/model selection
- OpenRouter structured-output requests now skip provider-specific `reasoning_effort`, which avoids Qwen returning schema payloads in unstable reasoning-only fields during synthesis

### Changed
- OpenRouter docs now use `OPENROUTER_MODEL`, document runtime `--models` overrides, and clarify config-file environment expansion versus provider env fallbacks

### Added
- Regression tests for provider config env expansion, single-provider `--models` override on OpenRouter, structured-output reasoning fallback precedence, and OpenRouter request-body handling for structured-output reasoning suppression

## [0.7.13] - 2026-04-06

### Fixed
- Single-model `--models` flag now correctly overrides the model for all providers instead of being silently ignored (only multi-model >1 was handled)
- Updated default OpenRouter model from retired `qwen/qwen3.6-plus-preview:free` to `qwen/qwen3.6-plus:free`

## [0.7.12] - 2026-04-02

### Fixed
- SSL read timeouts (`_ssl.c`) and incomplete operations now classified as retryable network errors instead of unknown
- CLI `run` command now flushes stdout/stderr on exit so piped consumers (`tee`, `head`) see EOF promptly

## [0.7.11] - 2026-04-02

### Fixed
- Anthropic adaptive thinking must not include `budget_tokens` — the parameter is only valid for `thinking.type=enabled`, not `adaptive`
- Schema fallback now catches `"compiled grammar is too large"` errors in addition to the existing patterns

## [0.7.10] - 2026-04-02

### Fixed
- Anthropic provider now uses `thinking.type=adaptive` instead of deprecated `thinking.type=enabled` for claude-4.x models
- Anthropic structured output schema normalization now promotes all properties to `required`, staying under the 24-optional-parameter grammar compilation limit
- Orchestrator `asyncio.wait_for` now uses the provider-specific bounded timeout instead of the global 120s config timeout — bounded caps are actually enforced
- Provider call-slot lock wait time is now subtracted from the asyncio timeout budget so lock contention doesn't silently extend request duration
- OpenAI provider default client timeout raised from 15s to 60s to prevent SDK-level timeouts before the orchestrator's own timeout fires

- Unknown errors now get one retry before falling through to continue/skip, so transient CLI and API errors are not silently dropped
- Server error patterns (500, 502, 503, overloaded) are now classified as retryable network errors instead of unknown

### Changed
- Updated Claude plugin metadata, council skill, and docs to v0.7.10

## [0.7.9] - 2026-04-01

### Changed
- Refreshed the packaged README, docs, Claude plugin metadata, and council skill to the `0.7.9` release surface

### Fixed
- Codex CLI doctor now preserves the ambient Codex runtime environment and reports real login status instead of false healthy results from an over-sanitized subprocess env
- Codex CLI generation now streams JSONL events incrementally and can return as soon as a completed answer arrives, instead of waiting only on subprocess shutdown
- Nested Codex runs now fail fast after `turn.started` if no answer ever arrives, which avoids burning the entire request timeout on known stalled subprocesses

## [0.7.8] - 2026-04-01

### Changed
- Refreshed the packaged README, docs, Claude plugin metadata, and council skill to the `0.7.8` release surface

### Fixed
- Codex CLI subprocess runs now execute under an isolated temporary `HOME` with only Codex auth files copied in, so nested council runs do not inherit the parent Codex agent's MCP tools, plugins, or skills
- Codex CLI parsing now consumes `--json` output for agent messages and usage metadata, and it preserves stdout-only JSONL error payloads instead of assuming meaningful failures always land on stderr
- Codex structured-output requests now normalize nested object schemas to the stricter validation contract enforced by the current Codex CLI
- Orchestrator regression tests now match the bounded runtime timeout caps and single-retry budget introduced in `e0e7320`

## [0.7.7] - 2026-03-31

### Fixed
- Increased bounded runtime timeout caps across all providers to prevent degradation from provider lock contention and API latency
- Bounded retry budget raised from 0 to 1 so transient timeouts get one retry instead of immediate skip
- Added `openrouter` to bounded timeout caps (was falling through to the minimal default)
- Added `codex-cli` and `claude-code` aliases to bounded timeout caps
- Fixed pre-existing line-length lint violations in orchestrator

## [0.7.6] - 2026-03-31

### Fixed
- Anthropic provider now forces `temperature=1` when extended thinking is enabled
- Anthropic provider now ensures `max_tokens` exceeds `budget_tokens` for extended thinking

## [0.7.5] - 2026-03-28

### Changed
- tightened provider/model wording in the README and direct-API quickstart so API providers, model families, and CLI providers are named explicitly
- reframed CLI provider docs around local CLI tooling and CLI-managed auth instead of implying those flows are inherently offline
- refreshed the direct-API pricing table to current March 2026 provider pricing and updated the Gemini fast-model reference to `Gemini 3 Flash Preview`

## [0.7.4] - 2026-03-28

### Changed
- renamed the direct Google Gemini API surface to `gemini` and the Gemini CLI surface to `gemini-cli`, while keeping `google` as a compatibility alias
- refreshed packaged docs, skills, and Claude plugin metadata to the current provider naming and `0.7.4` package version
- Vertex Gemini now defaults to the `global` location instead of the stale `us-central1` default
- large bounded review runs now expose preflight timing, prompt metrics, provider-specific timeout caps, and provider queue wait data

### Fixed
- Claude Code CLI parsing now handles list-style JSON envelopes from the CLI instead of assuming a single dict payload
- Codex CLI handling now follows the current headless contract and better preserves real stderr causes when calls fail
- Gemini CLI auth now respects the CLI's configured auth mode and avoids overriding it from council
- same-provider council calls are throttled across concurrent processes to reduce timeout cascades during overlapping doctor and review runs

### Known Issues
- `gemini-cli` deep doctor now passes on the local Vertex-authenticated setup, but review-mode smoke remains unstable and can overrun timeout budgets or return empty non-JSON output under council orchestration

## [0.7.2] - 2026-03-28

### Changed
- Codex CLI provider now defaults to `gpt-5.4` so ChatGPT-authenticated local Codex installs work without extra model config
- bounded runtime gives Codex longer per-phase request caps for planner-style council runs that exceed the generic 15s draft timeout
- Codex quickstart docs now note the compatibility default and when to opt into `*-codex` variants explicitly

### Fixed
- Codex CLI provider now rewrites incompatible `*-codex` model names when local login status shows `Logged in using ChatGPT`
- Codex CLI error reporting now preserves the meaningful trailing `ERROR:` lines instead of truncating the banner and hiding the real cause
- provider error classification no longer treats generic `invalid_request_error` responses as auth failures by default

## [0.7.1] - 2026-03-27

### Changed
- aligned public docs and shipped skills to the canonical `drafter` / `critic` / `planner` surface
- added canonical repo-shipped subagent docs for `drafter`, `critic`, and `synthesizer`
- refreshed quickstart examples to use current provider names and mode-aware commands

## [0.7.0] - 2026-03-27

### Added
- Mode-aware runtime wiring across `Council` and `Orchestrator`
  - runtime `mode`, `runtime_profile`, `reasoning_profile`, `temperature`, `max_tokens`, and output-schema overrides now flow into execution
  - execution plans now expose effective mode, schema, model pack, providers, phase budgets, and degradation details
- Routed handoff support
  - `council run router ... --route` can now continue into the router-selected subagent and mode
  - routed runs can carry model-pack, execution-profile, budget-class, and capability recommendations into the follow-up run
- Capability-aware execution baseline
  - capability planning and execution-profile selection added to the runtime
  - initial packs include `repo-analysis`, `docs-research`, `planning-assess`, `diff-review`, `security-code-audit`, and `red-team-recon`
- Deterministic evaluation tooling
  - new `council eval`, `council eval-compare`, and `council eval-import-pr` commands
  - public runtime baseline dataset under `evals/runtime-baseline.yaml`
- Deep doctor support
  - `council doctor --deep` now distinguishes installed/configured providers from providers that can answer a trivial non-interactive prompt

### Changed
- Canonical CLI provider names are now `codex`, `gemini`, and `claude`, with legacy aliases preserved for compatibility
- Public docs now describe the current runtime surface, local-only eval import boundary, and routed execution behavior
- Bounded runtime request caps were recalibrated to better match real review workloads

### Fixed
- Explicit user-selected providers and configured models now take precedence over subagent defaults
- Auto-fallback now stays limited to the default unhealthy path instead of overriding explicit user provider choices
- CLI provider timeout settlement now kills the full subprocess tree instead of hanging on timed-out children
- Gemini CLI approval-mode handling updated to current CLI behavior
- OpenAI timeout and provider error reporting now preserve the underlying cause chain for easier diagnosis
- Bounded review prompts are slimmer and no longer force schema-heavy draft/critique instructions

## [0.6.4] - 2026-03-26

### Added
- `claude-code` provider — wraps Claude Code CLI for agent-to-agent delegation (#37)
  - Uses `--bare` mode to prevent recursion when council runs inside Claude Code
  - Parses structured JSON output from `--output-format json`
  - `claude` alias resolves to `claude-code` in provider registry
- CLI providers are no longer deprecated — useful for agent delegation workflows

### Fixed
- Import order (E402) in `codex.py` and `gemini.py` CLI providers
- Removed deprecation warnings from `codex-cli` and `gemini-cli` providers

## [0.6.3] - 2026-03-26

### Added
- `--files/-f` is now repeatable: `-f file1.py -f file2.py` works alongside comma-separated `--files a.py,b.py`
- `vertex` accepted as alias for `vertex-ai` in provider registry (#38)

### Changed
- File context limits increased: 50KB per file (was 20KB), 200KB total (was 60KB)

## [0.6.2] - 2026-03-18

### Added
- `--files/-f` flag on `council run` — comma-separated file paths injected as context (20KB/file, 60KB total)
- Documented all v0.6.0+ CLI flags in README (--timeout, --temperature, --files, --context, etc.)

### Fixed
- `council version` now reads from `importlib.metadata` instead of a hardcoded string (#35)
- `council doctor` no longer emits `RuntimeError: Event loop is closed` — health checks run in parallel via `asyncio.gather`
- Remaining stale `gpt-5.2` references updated to `gpt-5.4` in docstrings and codex CLI provider
- ASCII art banner in README updated from GPT5.2 to GPT5.4

## [0.6.1] - 2026-03-17

### Changed
- Updated default models to March 2026 generation:
  - Anthropic: claude-opus-4-6, claude-sonnet-4-6, claude-haiku-4-5
  - OpenAI: gpt-5.4, gpt-5.4-codex, gpt-5.4-mini
  - Vertex AI: claude-opus-4-6@20260301, claude-sonnet-4-6@20260301
- Updated skills/council/SKILL.md to v0.6.0 subagent names and modes
- Refreshed all documentation examples with current model names

## [0.6.0] - 2026-03-14

### Fixed
- **Config wiring** (#26): `providers[].default_model` in config.yaml is now forwarded to provider constructors via the registry
- **Doctor output** (#28): `council doctor` shows configured models instead of hardcoded defaults
- **Gemini model name** (#30): Updated default from `gemini-3-pro-preview` to `gemini-3.1-pro-preview`
- **Context injection** (#31): `--context`/`--system` content now reaches all three prompt phases (draft, critique, synthesis)

### Added
- **Per-provider env var model override** (#27): `OPENAI_MODEL`, `ANTHROPIC_MODEL`, `GOOGLE_MODEL`, `OPENROUTER_MODEL` — consistent fallback across all providers
- **Config output_format** (#29): Set `output_format: json` in config defaults to avoid passing `--json` on every invocation
- **Provider configs in CouncilConfig**: New `provider_configs` field for per-provider constructor kwargs via Python API

### Changed
- **Prompt quality improvements**: Router examples updated to v0.5.0 agent names; synthesizer prompt generalized beyond release notes; planner deduplicated; drafter/critic gain schema awareness and anti-hallucination instructions
- **Router prompt streamlined**: Removed heavyweight Council Deliberation Protocol from fast classifier

### Security
- **Context injection hardened**: User-provided `--context` content wrapped in `<reference_material>` XML delimiters and framed as reference data, not instructions — mitigates prompt injection

## [0.5.3] - 2026-01-03

### Fixed
- **Provider Token Handling**: Fixed validation error when LLM APIs return `None` for token counts (#22)
  - Applied defensive `or 0` fallback to all providers (google, vertex, anthropic, openai, openrouter)
  - Prevents Pydantic validation errors with `GenerateResponse.usage` field

## [0.5.2] - 2026-01-02

### Added
- **CLI Flags Enhancement**: 21 new CLI flags for improved usability and scripting

  **Global flags:**
  - `--version / -V` - Show version and exit
  - `--quiet / -q` - Suppress non-essential output
  - `--debug` - Enable debug logging
  - `--config / -c` - Custom config file path
  - `--no-color` - Disable colored output

  **`council run` flags:**
  - `--timeout / -t` - Request timeout in seconds
  - `--temperature` - Model temperature (0.0-2.0)
  - `--max-tokens` - Max output tokens
  - `--input / -i` - Read task from file (or `-` for stdin)
  - `--output / -o` - Write output to file
  - `--dry-run` - Show what would run without executing
  - `--context / --system` - System prompt injection
  - `--schema` - Custom output schema file

  **`council doctor` flags:**
  - `--json` - Output as JSON for scripting
  - `--provider` - Check specific provider only

  **`council config` flags:**
  - `--path` - Show config file path
  - `--validate` - Validate configuration file
  - `--get KEY` - Get config value by key (dot notation)
  - `--set KEY VALUE` - Set config value
  - `--edit` - Open config in $EDITOR

- **CouncilConfig fields**: Added `temperature`, `max_tokens`, `system_context`, `output_schema` fields

### Security
- Path validation for `--config` flag (prevents path traversal)
- Task length limit (100KB max) to prevent resource exhaustion
- Editor command validation for `--edit` flag

## [0.5.1] - 2026-01-02

### Changed
- **Gemini model upgrade**: Default model updated to `gemini-3-pro-preview` across all providers (Google, Vertex AI)
- **Router schema updated**: Now returns v0.5.0 agent names (`drafter`, `critic`) with `mode` field

### Added
- **Model pack expansion**: Added `CODE_COMPLEX` and `GROUNDED` packs to `ModelPack` enum
- **YAML-to-enum mapping**: New `YAML_TO_MODEL_PACK` dict and `resolve_model_pack()` function
  - Maps YAML strings (`fast_generator`, `deep_reasoner`, etc.) to `ModelPack` enum values
- **Subagent model pack resolution**: New functions in `subagents/__init__.py`:
  - `get_model_pack(config, mode)` - Resolve ModelPack from subagent config
  - `get_model_for_subagent(config, mode)` - Get OpenRouter model ID for subagent
  - `get_mode_config(config, mode)` - Get mode-specific configuration
- **New tests**: 7 new tests for model pack resolution in `test_multi_model.py`

### Deprecated
- **CLI providers deprecated**: `codex-cli` and `gemini-cli` providers now emit `DeprecationWarning` on instantiation
  - Use `openai` provider instead of `codex-cli`
  - Use `google` provider instead of `gemini-cli`
  - CLI providers will be removed in v1.0

## [0.5.0] - 2025-12-25

### Changed
- **Agent Consolidation: 10 → 6 Core Agents** (Council V2)
  - **drafter**: Unified generation agent with modes (`--mode impl|arch|test`)
    - Replaces: `implementer`, `architect`, `test-designer`
  - **critic**: Unified evaluation agent with modes (`--mode review|security`)
    - Replaces: `reviewer`, `red-team`
  - **planner**: Decision and planning agent with modes (`--mode plan|assess`)
    - Replaces: `assessor` (planner already existed)
  - **synthesizer**: Final output synthesis (replaces `shipper`)
  - **researcher**: Unchanged - technical research
  - **router**: Unchanged - task classification

- **CLI Enhancements**
  - New `--mode` flag for agent mode selection
  - Backwards-compatible alias resolution (old names still work with deprecation warning)
  - Simplified CLI by moving `--timeout`, `--max-retries`, `--no-degradation`, `--health-check` to config file
  - Config-based defaults via `~/.config/llm-council/config.yaml`

- **Enhanced Prompt Protocol**
  - All subagent YAML files now include "Council Deliberation Protocol" instructions
  - Promotes cross-model synthesis awareness and critique responsiveness
  - Improved output quality through multi-perspective reasoning

### Added
- **Registry Module** (`src/llm_council/registry/`)
  - `ToolRegistry`: Declarative tool registration for agent tool use
  - `BaseAgent`: Thin base class for building custom agents
  - Foundation for future MCP integration and tool orchestration

### Deprecated
- **Legacy agent names** (will be removed in v1.0):
  - `implementer` → use `drafter --mode impl`
  - `architect` → use `drafter --mode arch`
  - `test-designer` → use `drafter --mode test`
  - `reviewer` → use `critic --mode review`
  - `red-team` → use `critic --mode security`
  - `assessor` → use `planner --mode assess`
  - `shipper` → use `synthesizer`

## [0.4.13] - 2025-12-24

### Fixed
- **Fixed researcher schema for cross-provider compatibility**
  - `performance_benchmarks` now uses array of objects instead of `additionalProperties`
  - OpenAI structured outputs require explicit `properties` - cannot use empty properties with `additionalProperties`
  - Removed unsupported `"format": "uri"` from URL field (OpenAI only supports: date-time, time, date, duration, email, hostname, ipv4, ipv6, uuid)
  - Schema now works with OpenAI, Gemini, Anthropic, and all other providers
  - Tested against real providers to confirm fix

## [0.4.12] - 2025-12-24

### Fixed
- **CI lint and type check fixes**
  - Fixed ruff import sorting in `vertex.py` (I001)
  - Fixed ruff formatting in `main.py`
  - Fixed mypy type annotation in `_load_config_defaults()`

## [0.4.11] - 2025-12-24

### Changed
- **Increased max timeout from 600s to 900s (15 min)**
  - Complex subagents like `red-team` can now use longer timeouts
  - Fixes validation error when using `--timeout 660` or higher

## [0.4.10] - 2025-12-24

### Fixed
- **CLI now reads `defaults.providers` from config file** (fixes #19)
  - Previously, `council run` always defaulted to `["openrouter"]` when `--providers` flag was not passed
  - Now reads `defaults.providers` from `~/.config/llm-council/config.yaml`
  - Fallback chain: CLI flag → config file → `["openrouter"]`
  - Updated default config template to include `providers` under `defaults` section
  - Example config:
    ```yaml
    defaults:
      providers:
        - openai
        - anthropic
    ```

## [0.4.9] - 2025-12-23

### Added
- **Vertex AI provider** - Enterprise access to Gemini and Claude via Google Cloud
  - **Gemini support**: Uses `google-genai` SDK (region: us-central1)
    - Env vars: `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `VERTEX_AI_MODEL`
  - **Claude support**: Uses `anthropic[vertex]` SDK (region: global)
    - Env vars: `ANTHROPIC_VERTEX_PROJECT_ID`, `CLOUD_ML_REGION`, `ANTHROPIC_MODEL`
  - Install: `pip install the-llm-council[vertex]` (includes both SDKs)
  - Automatic model routing based on model prefix (claude-* vs gemini-*)
  - Two authentication methods (equally supported):
    - **ADC**: `gcloud auth application-default login`
    - **Service Account**: `GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json`
  - Usage: `council run architect "Design a cache" --providers vertex-ai`
  - Live tested: doctor, generation, streaming, structured output for both Gemini and Claude

## [0.4.8] - 2025-12-23

### Added
- **Vertex AI provider (Gemini only)** - Initial Vertex AI support for Gemini models

## [0.4.7] - 2025-12-23

### Fixed
- **Complex subagents failing with "Empty synthesis response"** (fixes #17)
  - **Root cause**: OpenAI structured output returns empty text when JSON is truncated due to token limit
  - Complex schemas (architect, planner, red-team) need 3000-5000+ tokens, but default was 2000
  - When `max_tokens` is too low and `finish_reason: length`, OpenAI returns empty content
  - **Fix**: Increased default token limits:
    - `max_synthesis_tokens`: 2000 → 8000
    - `max_draft_tokens`: 2000 → 4000
    - `max_critique_tokens`: 1200 → 2000
  - All subagents now work with OpenAI and Google providers

## [0.4.6] - 2025-12-23

### Changed
- **Google provider: Migrated to new google-genai SDK**
  - Replaced deprecated `google-generativeai` package with new `google-genai>=1.0`
  - Complete rewrite of `GoogleProvider` using new SDK patterns:
    - `genai.Client(api_key=...)` instead of `genai.configure()`
    - `client.aio.models.generate_content()` for async generation
    - `config={}` parameter instead of `generation_config`
  - Default model updated to `gemini-2.0-flash`
  - Fixed streaming implementation for new SDK async pattern

## [0.4.5] - 2025-12-23

### Fixed
- **Google provider: "title" property incorrectly stripped from schemas** (Issue #18)
  - `_strip_schema_meta_fields()` was stripping `title` everywhere, including when it's a property name
  - Fix: Only strip `title` as a schema meta field, preserve it when inside `properties`
  - Example: `{"properties": {"title": {"type": "string"}}}` now correctly keeps the "title" property
  - Fixes red-team schema failing with "required[1]: property is not defined" error

## [0.4.4] - 2025-12-23

### Changed
- **CI: Bump GitHub Actions to Node 24 versions**
  - `actions/checkout`: v4 → v6
  - `actions/setup-python`: v5 → v6
  - `astral-sh/setup-uv`: v4 → v7
  - Improved CI performance with Node 24 runtime

## [0.4.3] - 2025-12-22

### Fixed
- **OpenAI/OpenRouter: Strict mode requires additionalProperties: false** (fixes #17)
  - OpenAI strict mode requires ALL object schemas to have `additionalProperties: false`
  - Updated `_make_schema_strict_compatible()` in both providers to:
    - Strip existing `additionalProperties` field from input schema
    - Add `additionalProperties: false` to all object types
    - Recursively process nested objects and arrays of objects
  - Prevents "additionalProperties is required" validation errors

### Documentation
- Added **Default Reasoning Tiers** table to README documenting v0.4.0 reasoning defaults per subagent

## [0.4.2] - 2025-12-22

### Fixed
- **Missing logger import in all providers** (fixes CI failure)
  - Added `import logging` and `logger = logging.getLogger(__name__)` to OpenAI, Google, and Anthropic providers
  - Reasoning warnings now log correctly without `NameError`

## [0.4.1] - 2025-12-22

### Fixed
- **Missing logger import in OpenAI and Google providers**
  - Partial fix - Anthropic provider also needed the logger import

## [0.4.0] - 2025-12-22

### Added
- **Extended reasoning config for all subagents** (implements #16)
  - **High reasoning** (architect, assessor, planner, reviewer): `effort: high`, `budget_tokens: 16384`, `thinking_level: high`
  - **Medium reasoning** (implementer, researcher): `effort: medium`, `budget_tokens: 8192`, `thinking_level: medium`
  - **No reasoning** (router, shipper, test-designer): `enabled: false` for fast tasks
  - All configs are optional with sensible defaults for quick installation

## [0.3.1] - 2025-12-22

### Fixed
- **OpenAI provider: GPT-5.x and o-series require max_completion_tokens** (fixes #13)
  - New models return 400 error with `max_tokens` parameter
  - Added `MAX_COMPLETION_TOKENS_PREFIXES` to detect affected models
  - Automatically uses `max_completion_tokens` for gpt-5.x and o-series

- **Google provider: Schema field 'minItems' not supported** (fixes #14)
  - Added `minItems`, `maxItems`, `uniqueItems` to stripped schema fields
  - Fixes failures with complex schemas (e.g., red-team) on Google provider

- **Google provider: Suppress ALTS gRPC warnings** (fixes #12)
  - Set `GRPC_VERBOSITY=ERROR` at module load to suppress noisy warnings
  - Warnings are harmless but cluttered output when running outside GCP

## [0.3.0] - 2025-12-22

### Added
- **Per-subagent provider, model, and reasoning budget configuration** (implements #11)
  - New YAML fields: `providers`, `models`, `reasoning` for fine-grained control
  - `providers.preferred`, `providers.fallback`, `providers.exclude` for provider selection
  - `models.<provider>` for per-provider model overrides
  - `reasoning.enabled`, `reasoning.effort`, `reasoning.budget_tokens`, `reasoning.thinking_level`
  - `ReasoningConfig` class in `providers/base.py` for provider-agnostic reasoning configuration
  - Pydantic validation models: `ProviderPreferences`, `ModelOverrides`, `ReasoningBudget`
  - Helper functions: `get_provider_preferences()`, `get_model_overrides()`, `get_reasoning_budget()`

- **Reasoning/thinking API support for all major providers**
  - OpenAI: `reasoning_effort` parameter for o-series models (o1, o3, o4-mini)
  - Anthropic: `thinking` block with `budget_tokens` for extended thinking
  - Google: `thinking_config` with `thinking_level` (Gemini 3.x) or `thinking_budget` (Gemini 2.5)
  - OpenRouter: Pass-through support for underlying provider reasoning APIs

### Changed
- **Updated default models to December 2025 releases**
  - OpenAI: `gpt-5.1` (was `gpt-4o`)
  - Anthropic: `claude-opus-4-5` (was `claude-3-5-sonnet-20241022`)
  - Google: `gemini-3-flash-preview` (was `gemini-2.0-flash-exp`)
  - OpenRouter model packs updated to match

- **red-team subagent now uses extended reasoning by default**
  - `reasoning.enabled: true` with `effort: high`, `budget_tokens: 32768`, `thinking_level: high`
  - Uses o3-mini for OpenAI, claude-opus-4-5 for Anthropic

### Fixed
- **Token budget validation and warnings** (post-review security fixes)
  - Added maximum limit on `budget_tokens` (1024-128000) to prevent cost explosion
  - Anthropic: Use beta API for extended thinking, log warning when budget clamped
  - Google: Log warning when `thinking_budget` capped at provider maximum (24576)
  - OpenAI: Default `reasoning_effort` to "medium" when enabled but not specified
  - OpenAI: Warn and fallback when "none" effort used with o-series models
  - OpenAI: Warn when reasoning requested for non-reasoning models

## [0.2.3] - 2025-12-22

### Fixed
- **Google provider: Strip all unsupported schema fields** (fixes #10)
  - Google's `protos.Schema` only accepts: `type`, `properties`, `required`, `items`, `enum`, `description`
  - Now strips: `title`, `additionalProperties`, `default`, `examples`, `minLength`, `maxLength`, `minimum`, `maximum`, `pattern`, `format`
  - Recursive stripping for nested schemas

## [0.2.2] - 2025-12-22

### Fixed
- **Schema compatibility issues with OpenAI strict mode and Google** (fixes #9)
  - OpenAI/OpenRouter: Transform schemas to make ALL properties required (strict mode requirement)
  - Google: Strip `$schema` meta field which Google's SDK doesn't accept
  - Anthropic: Strip `$schema` meta field for consistency
  - All transformations are recursive for nested object schemas

## [0.2.1] - 2025-12-22

### Added
- **Agent Skills plugin** for cross-platform IDE integration (Claude Code, OpenAI Codex, Cursor, VS Code)
  - `.claude-plugin/plugin.json` and `marketplace.json` for Claude Code marketplace
  - `skills/council/SKILL.md` with comprehensive configuration reference
  - 10 subagent reference files with JSON output examples (`skills/council/subagents/*.md`)
  - `/council` slash command (`commands/council.md`)
- `cleanup_stale_runs()` method in `ArtifactStore` to mark orphaned runs as timed out
- Stale run cleanup tests

### Security
- Added security notes to skill docs (API key handling, data sensitivity, skill integrity)
- Version pinning requirement (`>=0.2.0`) in skill prerequisites

### Documentation
- **Provider development guide** updated with comprehensive structured output documentation
  - `StructuredOutputConfig` class usage and examples
  - Provider-specific API format transformations (OpenAI, Anthropic, Google)
  - Model capability checking patterns with prefix-based matching
  - Complete implementation checklist for new providers

### Fixed
- **Structured output format for all providers** (fixes #8)
  - OpenAI/OpenRouter: Fixed `response_format` to use correct `json_schema` wrapper format
  - Anthropic: Added `output_format` support with beta header (`structured-outputs-2025-11-13`)
  - Google: Added `response_schema` support in `generation_config`
  - Added `StructuredOutputConfig` for provider-agnostic structured output configuration
  - Model-specific capability checks for each provider family
  - OpenAI: Added GPT-5.x family support (gpt-5.1, gpt-5.2, gpt-5.1-codex, gpt-5.2-codex)
  - Google: Added Gemini 2.x/3.x pro and flash model support, including Gemini 3 preview family

### Changed
- Updated ruff config to ignore pre-existing lint patterns (E402, F401, B904, SIM102, SIM105)
- Configured mypy to ignore optional provider packages (anthropic, openai, google)
- Applied ruff formatting across entire codebase

## [0.2.0] - 2025-12-20

### Added
- Multi-model council via OpenRouter (single API key for 100+ models)
- Direct API support for Anthropic, OpenAI, and Google providers
- 10 specialized subagents: router, planner, assessor, researcher, architect, implementer, reviewer, test-designer, shipper, red-team
- Adversarial critique and synthesis workflow
- Graceful degradation when providers fail
- Artifact storage with SQLite-backed ledger
- Tiered summarization (GIST, FINDINGS, ACTIONS, RATIONALE, AUDIT)
- CLI tooling: `council run`, `council doctor`, `council config`
- Trusted publishing to PyPI and TestPyPI via GitHub Actions

### Security
- Path traversal protection in artifact store
- Content-addressed deduplication

## [0.1.0] - 2025-12-19

### Added
- Initial release with core council functionality
- Basic provider adapters
- JSON schema validation for subagent outputs

[Unreleased]: https://github.com/sherifkozman/the-llm-council/compare/v0.8.10...HEAD
[0.8.10]: https://github.com/sherifkozman/the-llm-council/compare/v0.8.9...v0.8.10
[0.8.9]: https://github.com/sherifkozman/the-llm-council/compare/v0.8.8...v0.8.9
[0.8.8]: https://github.com/sherifkozman/the-llm-council/compare/v0.8.7...v0.8.8
[0.8.7]: https://github.com/sherifkozman/the-llm-council/compare/v0.8.6...v0.8.7
[0.8.6]: https://github.com/sherifkozman/the-llm-council/compare/v0.8.5...v0.8.6
[0.8.3]: https://github.com/sherifkozman/the-llm-council/compare/v0.8.2...v0.8.3
[0.8.2]: https://github.com/sherifkozman/the-llm-council/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/sherifkozman/the-llm-council/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.18...v0.8.0
[0.7.18]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.17...v0.7.18
[0.7.17]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.16...v0.7.17
[0.7.16]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.15...v0.7.16
[0.7.15]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.14...v0.7.15
[0.7.14]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.13...v0.7.14
[0.7.13]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.12...v0.7.13
[0.7.12]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.11...v0.7.12
[0.7.11]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.10...v0.7.11
[0.7.10]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.9...v0.7.10
[0.7.9]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.8...v0.7.9
[0.7.8]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.7...v0.7.8
[0.7.7]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.6...v0.7.7
[0.7.6]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.5...v0.7.6
[0.7.5]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.4...v0.7.5
[0.7.4]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.2...v0.7.4
[0.7.2]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/sherifkozman/the-llm-council/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/sherifkozman/the-llm-council/compare/v0.6.4...v0.7.0
[0.6.4]: https://github.com/sherifkozman/the-llm-council/compare/v0.6.3...v0.6.4
[0.6.3]: https://github.com/sherifkozman/the-llm-council/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/sherifkozman/the-llm-council/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/sherifkozman/the-llm-council/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/sherifkozman/the-llm-council/compare/v0.5.3...v0.6.0
[0.5.3]: https://github.com/sherifkozman/the-llm-council/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/sherifkozman/the-llm-council/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/sherifkozman/the-llm-council/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.13...v0.5.0
[0.4.13]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.12...v0.4.13
[0.4.12]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.11...v0.4.12
[0.4.11]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.10...v0.4.11
[0.4.10]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.9...v0.4.10
[0.4.9]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.8...v0.4.9
[0.4.8]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.7...v0.4.8
[0.4.7]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.6...v0.4.7
[0.4.6]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.5...v0.4.6
[0.4.5]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/sherifkozman/the-llm-council/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/sherifkozman/the-llm-council/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/sherifkozman/the-llm-council/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/sherifkozman/the-llm-council/compare/v0.2.3...v0.3.0
[0.2.3]: https://github.com/sherifkozman/the-llm-council/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/sherifkozman/the-llm-council/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/sherifkozman/the-llm-council/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/sherifkozman/the-llm-council/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sherifkozman/the-llm-council/releases/tag/v0.1.0
