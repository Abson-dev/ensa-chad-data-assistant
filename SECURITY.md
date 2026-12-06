# Security

## Reporting a problem

Please report a vulnerability, or any survey data you find in this repository, privately through [GitHub's private vulnerability reporting](https://github.com/Abson-dev/ensa-chad-data-assistant/security/advisories/new), not in a public issue. If a report concerns exposed data, it will also be raised with the data owners.

## What the design protects

- **Real data needs an agreement.** The build, the tools and the web app refuse real tables unless a complete data-sharing agreement in force is recorded on the computer (`agreement.local.json`, outside Git), naming the signed document by its SHA-256. `python build_agent_data.py --purge` deletes the real tables when it ends.
- **Household data.** Only `build_agent_data.py` reads household files, on the user's computer, and the evaluation's expected values (`evals/expected/`) on the owner's computer, under the same agreement; their output stays in `evals/results/`, outside Git. The model and the web app see aggregates and metadata only.
- **Small groups.** Cells under 30 households (by region or by sex of the head) are hidden. Because the national value is published with its parts, at least one more cell of the same breakdown is hidden with each, and the household counts of hidden cells are not published, so the published figures of one indicator and round do not determine a hidden cell. The rule is provisional and set in `limits.json` (`small_cells`).
- **The browser.** Model output is inserted as text and never runs as code. A Content-Security-Policy restricts scripts to the app itself, and no asset is loaded from outside.
- **The web app.** It refuses to start on a reachable host without a password. Sessions are signed and end after 12 hours or a restart, and unlock attempts are limited per address.

## What it does not protect

- **Regional aggregates leave the computer** unless the model is local. They are sent to the configured model provider (the Anthropic API by default) when a question needs them. Agree this with the data owners first; with real tables the agreement record must allow the provider (`allowed_model_providers`, `allowed_model_hosts`), or the agent refuses to start. A local model server on another machine receives them too: keep it on your network.
- **The browser keeps the conversation.** Chat history, which can quote regional values, stays in the browser's local storage: avoid shared computers.
- **There is one shared password,** with no individual accounts or audit log, and the unlock limit is per address, so it needs a trusted proxy to be meaningful behind one.
- **HTTPS is not included.** Put it in front of any server reachable from a network.
- **Text in the data is trusted.** Question labels come from the survey files and reach the model as data. The tools are read-only, which limits what a misleading label could do, but a person should still review drafts such as `suggest_mapping`.
- **Small-cell protection has limits.** It covers the figures of each indicator, round and breakdown, and keeps the extra hidden cells the same across the indicators of a domain. It does not model every relation between indicators, rounds or outside sources, and a national value at 0% or 100% fixes every part whatever is hidden. Report a way around it privately, as above.
- **Answers can be wrong.** Check the sources under each answer before using a figure. The automatic check of the figures (`ensa_agent/grounding.py`) is a warning, not a proof: a number can match a tool result by chance or be used in the wrong place, or match a value of another unit. Small whole numbers and years are not checked unless a percent sign or a count noun follows them (the reader is told how many), and dates are not checked.
