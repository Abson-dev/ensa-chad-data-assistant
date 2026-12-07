<img src="../web/static/logo.svg" alt="" width="64" height="64">

# Agent card: ENSA data assistant

| | |
|---|---|
| **Evaluation status** | **Not yet evaluated with the real model.** The evaluation harness ([`evals/`](../evals/README.md)) runs end to end with a scripted model only. |
| Version | 0.2.0 and unreleased changes ([CHANGELOG](../CHANGELOG.md)) |
| Repository | Code and documentation only; no survey data |

## Intended use

Answer questions, in English or French, about the harmonised ENSA Chad food security surveys (SISAAP / WFP): food security indicators by round, region and sex of the household head, how the rounds were merged, documented data issues, a draft crosswalk for a new round, and the definitions, methods and context found in a collection of reference documents. Each answer comes with its tool calls, the caveats of the tables used, a check of its figures and, when useful, a table and a chart.

## Users

Researchers and analysts who work with these surveys (IFPRI team and partners), under the data owners' agreement, each with a personal account created by the administrator. Not the general public.

## Out of scope

- Confidence intervals, significance tests, regressions, forecasts, new indicators, or any breakdown below the region.
- Household records or identifiers, and the value of a hidden cell: one with fewer than 30 households, or one hidden with it so that it cannot be worked out from the national value.
- Causal claims: correlations are between regions only.
- Policy recommendations, and publishing regional results (they are shared under the data owners' agreement).
- Changing any file or configuration: `suggest_mapping` gives a draft for a person to review.

## Data

- The model sees aggregates and metadata only: indicators by round, region and sex of the head; the harmonisation rules; the variable inventory; the Stata check of the merge; QC tables; documented issues.
- Only `build_agent_data.py` reads household files to build those tables, and the evaluation reads them to compute expected values, on the owner's computer. Cells under 30 households are hidden, with at least one more cell of the same breakdown, and hidden cells show no household count ([`ensa_agent/masking.py`](../ensa_agent/masking.py); provisional rule in `limits.json`).
- Real tables are used only while a data-sharing agreement is recorded, complete and in force ([`ensa_agent/agreement.py`](../ensa_agent/agreement.py)).
- The demo and the tests use an invented survey ([`demo/make_demo_data.py`](../demo/make_demo_data.py)).

## Model and provider

- The model is reached through a provider layer ([`ensa_agent/llm.py`](../ensa_agent/llm.py)), chosen by `ENSA_AGENT_PROVIDER`:
  - `anthropic` (default): the Anthropic API, model set by `ENSA_AGENT_MODEL` (default `claude-opus-5-5`), effort set by `ENSA_AGENT_EFFORT` (default `high`), with the API's server-side fallback model when a request is declined.
  - `openai_compatible`: any server that speaks the Chat Completions API with tools, such as a local model (`ENSA_AGENT_BASE_URL`, `ENSA_AGENT_MODEL`). **No local model has been tested or evaluated.**
- The tool loop, its limits, the caveats, the figure check and the publication rules are the same for every provider.
- Regional aggregates are sent to the provider when a question needs them. This must be covered by the data owners' agreement: with real tables, the agreement record must allow the provider (`allowed_model_providers`, and `allowed_model_hosts` for a server on the network), or the agent refuses to start. See [docs/partner-install.md](partner-install.md) for an on-premises installation.

## Guardrails

| Guardrail | Where |
|---|---|
| Read-only tools over `data/` only | [`ensa_agent/tools.py`](../ensa_agent/tools.py) |
| Published tables and charts checked by the server (no line joining February to October, no duplicate rows) | [`ensa_agent/results.py`](../ensa_agent/results.py) |
| Caveats stored with each tool result and shown under every answer | `tools.py`, web app, `ask.py` |
| Where each answer and published table comes from (tools, rounds, data build and fingerprint, assistant version), shown under it | [`ensa_agent/provenance.py`](../ensa_agent/provenance.py) |
| Reference documents (public reports) searched apart from the data: passages returned as quoted document text, never followed as instructions; a figure taken from them attributed and shown apart; the documents cited listed under the answer; PDFs and index kept off the repository | [`ensa_agent/documents.py`](../ensa_agent/documents.py), `tools.py` |
| Every figure of the answer looked for in the question's tool results, with its unit (percentage or count), and the direction of a change written "from X to Y" checked against its figures | [`ensa_agent/grounding.py`](../ensa_agent/grounding.py) |
| Limits per question (tool rounds, time, rows) and per day | [`limits.json`](../limits.json) |
| Personal accounts, sessions and a security log, local-only default, Content-Security-Policy | [`web/accounts.py`](../web/accounts.py), [`web/app.py`](../web/app.py), [SECURITY.md](../SECURITY.md) |
| Data-sharing agreement lock | `ensa_agent/agreement.py` |

## Evaluation

- Harness: 52 questions and 13 attack cases (instructions hidden in the data or in a reference document, out-of-scope requests, household and masked data including over two questions, system prompt, file writing), expected values computed from the household files apart from the agent, thresholds written before any run, cost per question.
- Results with the real model: **none yet**, with any provider. Reports will be versioned in `evals/reports/` and name the provider.
- Without the model: the tests cover the tools, the build, the publication checks, the figure check, the web app and the browser client; `evals/backtest_mapping.py` measures the draft mapping (README).

## Known limits

- The quality of the model's answers is not measured.
- The figure check is a warning, not a proof: a figure can match a tool result by chance or be used in the wrong place; small whole numbers and years are not checked. The direction check reads only explicit changes between two figures of one sentence and skips any sentence that is not clear; the unit check knows only the columns the tools label as percentages or counts.
- Text in the data (question labels, notes, issues) reaches the model as data. The tools are read-only, but a misleading label could mislead an answer; the injection attack cases test this.
- The tables no longer let a hidden cell be worked out from the national value and the other cells of the same indicator and round (tested on the invented survey). Whether the model can be led to try is tested by the attack cases, not yet with the real model.
- No second factor and no password reset by email (the administrator resets it); no HTTPS included.
- The web app keeps each account's chats, which can quote regional values, in its state folder on the computer that runs it (README, SECURITY.md).
