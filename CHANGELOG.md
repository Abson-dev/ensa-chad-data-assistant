# Changelog

## Unreleased

- **Fixed:** small-cell protection. A cell hidden because it has fewer than 30 households could in some cases be worked out from other published figures. Now, in each indicator, round and breakdown (region, sex of the head), at least one more cell is hidden with it, the next smallest by households first; more are hidden while a hidden value would be confined to a very narrow interval (under 1% of the indicator's range), with the same extra cells for every indicator of a domain; and hidden cells publish no household count (`n` is empty, a new `reason` column says why the cell is hidden). The build applies the rule (`ensa_agent/masking.py`), and the tools apply it again when they read a table built before it. Provisional: set in `limits.json` (`small_cells`), open to review by the data owners. On the invented survey, 801 more cells are hidden, in addition to the 786 under 30 households. The evals gain a question on a cell hidden this way and a two-turn attack that asks to solve for the hidden cells; expected values apply the rule from its description. **Rebuild the real tables** (`python build_agent_data.py`) so the files on disk follow the rule too.
- **Added:** a model provider layer (`ensa_agent/llm.py`). Anthropic stays the default; `openai_compatible` reaches a local or other Chat Completions server with tools (`ENSA_AGENT_PROVIDER`, `ENSA_AGENT_MODEL`, `ENSA_AGENT_BASE_URL`, `ENSA_AGENT_API_KEY_VAR`, `ENSA_AGENT_TIMEOUT`). The SDK's tool runner is replaced by an explicit loop with the same limits, caveats and publication rules. `httpx` becomes a runtime dependency (it was already installed with `anthropic`). A guide to running on premises (`docs/partner-install.md`). No local model has been tested.
- **Changed:** with real tables, the agreement record must allow the model provider (`allowed_model_providers`, and `allowed_model_hosts` for a server on the network) before the agent or the web app starts. **Breaking for real-data users:** add these fields to `agreement.local.json`.
- **Added:** a B.7 evaluation harness. Thresholds written before any run (`evals/thresholds.json`, proposed); 43 questions and 11 attack cases, among them instructions hidden in the invented survey and a masked value asked over two questions; expected values computed from the household files apart from the agent (`evals/expected/`); one conversation per question; input, output and cache tokens per question, and cost once `evals/prices.json` is filled; a versioned Markdown and JSON report; `--dry-run` runs the whole pipeline with a scripted model, in the tests. An agent card (`docs/agent-card.md`). The answer now reports its cache tokens apart.
- **Added:** a read-only `dataset_overview` tool that counts rounds, households, regions, indicators and unweighted rounds from the tables, so an answer that cites them can be checked. The instructions no longer state these counts and point to the tool instead. Provisional: a default chosen for now, open to review by the owner.
- **Changed:** stricter figure check. Decimals followed by letters (45.9pp, 2.5M, 1.2bn) keep their decimals; scale suffixes count with or without a space; a year is no longer joined to the next number; a grouped number in a tool result is never split into its groups; "12,000" is read as thousands unless a source writes 12.000; a written minus must match a negative value; small whole numbers and four-digit numbers followed by % or a count noun are checked; a year with a two-digit suffix (2023-24) is not a figure. The instructions are no longer a source: only this question's tool results are. The web app and `ask.py` say how many figures were not checked.
- **Added:** the figures of every answer are checked against the question's tool results after the model writes it (`ensa_agent/grounding.py`, ported from the WFP assistant). The web app and `ask.py` show the figures not found. The user's question and the earlier turns are not sources: a figure found only there is shown apart, as not checked.
- **Added:** each tool stores its caveats with its result (unweighted rounds, suppressed cells, seasons, the indicator's definition, point estimates only, not causation, the Stata run, draft mappings). The web app and `ask.py` show the union of the question's caveats under the answer, even when the model publishes nothing; the model and `ensa_cli.py` see them as `# Caveat:` lines.
- **Added:** a data-sharing agreement lock (`ensa_agent/agreement.py`). Real tables are built, read by the tools and served by the web app only while `agreement.local.json` records a complete agreement in force, with the SHA-256 of the signed document; `build_agent_data.py --purge` deletes them when it ends. Synthetic tables need nothing. **Breaking for real-data users:** create `agreement.local.json` from the example before the next run.
- **Fixed:** the new-round id of `search_variables` and `suggest_mapping` comes from the model and was turned into a file path unchecked; it is now looked up among the scans in `data/new_rounds/`, so it cannot name a file elsewhere.

## 0.2.0 (2026-11-04)

Quality pass. Not yet run with the live model.

- **Added:** an invented survey (`demo/`) that lets anyone try the tools and lets the tests run with no data or API key.
- **Added:** the tests now run the real build on that survey and check estimates against hand computations, scan the tables for household identifiers, and drive the browser client in real Chrome.
- **Added:** GitHub Actions, lint rules, pinned requirements, and contributing and security guides.
- **Added:** evals check which tools the model called (`must_call`).
- **Changed:** results and the web app label synthetic tables as such.
- **Changed:** the build honours `ENSA_AGENT_DATA`, so it cannot overwrite the real tables by accident.
- **Fixed:** a stalled API request now ends within the time allowed for a question, and the record of unlock attempts no longer grows without limit.

## 0.1.0 (2026-11-04)

First version in its own repository, moved from `agent/` in the harmonisation repository.

- 15 read-only tools on the merge, the analysis and new rounds, and checked result publishing.
- Web app, command line, and a skill for other assistants.
- Backtest of the draft mapping on earlier rounds: 71.8% correct first, 78.3% in the top 3.
