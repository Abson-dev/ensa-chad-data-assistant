<img src="web/static/logo.svg" alt="" width="64" height="64">

# ENSA data assistant

[![Tests](https://github.com/Abson-dev/ensa-chad-data-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Abson-dev/ensa-chad-data-assistant/actions/workflows/tests.yml)

Ask, in plain English or French, how the ENSA Chad food security surveys were merged and what they show. Every answer comes with its table, a chart when it helps, a CSV download and the tool calls behind it.

> *How was the sex of the household head merged across the rounds? Is any value wrong?*
>
> *How has poor or borderline food consumption changed, comparing October with October?*
>
> *Pourquoi l'accord du LCS avec les analystes est-il faible en février 2019 ?*

It is the AI companion of the [ENSA Chad harmonisation](https://github.com/Abson-dev/ensa-chad-harmonization), which turns 14 survey rounds (October 2018 to October 2025) into comparable files. This repository holds code and documentation only. The survey data belong to their owners (SISAAP / WFP) and are not here.

![The home page of the web app, on synthetic data](docs/screenshots/home.png)

![An answer with a chart split by season, on synthetic data](docs/screenshots/trend-chart.png)

*Synthetic data and a scripted reply (or the server's fixed example), as in every screenshot here: no figure is real. `python docs/make_screenshots.py` takes them again.*

> **Status: tested offline, not yet with the live model.** The tools, the web app, the build and the security rules are tested. The quality of the model's own answers is not, because no API key has been available. Run [the evals](#test-it) before relying on it.

## Try it in two minutes

No survey data and no API key are needed to see the tools work on an invented survey. You need Python 3.11 or [conda](https://conda-forge.org/download/).

```bash
git clone https://github.com/Abson-dev/ensa-chad-data-assistant
cd ensa-chad-data-assistant
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python demo/make_demo_data.py                        # invented tables in demo_data/ (about a minute)
export ENSA_AGENT_DATA=demo_data                     # Windows PowerShell: $env:ENSA_AGENT_DATA="demo_data"

python ensa_cli.py list
python ensa_cli.py trace_variable target=HHHSex
python ensa_cli.py get_merge_status
python ensa_cli.py rank_regions indicator=fcs_poor_borderline round_id=2025-10
```

To chat with it, add an [Anthropic API key](https://console.anthropic.com) as `ANTHROPIC_API_KEY` and run:

```bash
python manage_users.py add you@example.org --name "Your Name" --admin   # your account (password typed, not shown)
python web/app.py                                    # then open http://127.0.0.1:8010 and sign in
```

Everything from the invented survey is labelled synthetic, in the tools and in the web app. Without an API key, the web app still shows a fixed example written by the server (below).

## How it works

```mermaid
flowchart LR
  A["Harmonised household files,<br/>Stata reports, crosswalk"] -->|"build_agent_data.py<br/>runs locally"| B["data/<br/>aggregates and metadata"]
  B --> C["16 read-only tools"]
  C <--> D["Claude"]
  C -->|"publish_result:<br/>checked by the server"| E["Chart, table, CSV,<br/>sources"]
  D --> E
```

The model chooses which tools to call and which columns and chart type to show. It never sees a household record, writes no code that runs, and cannot change any file.

| Rule | How it is enforced |
|---|---|
| **No household data reaches the model** | Only `build_agent_data.py` reads household files. The tools can read only `data/`. Tests scan every generated file for household columns and sampled household identifiers. |
| **Small cells stay hidden** | Cells under 30 households (by region or by sex of the head) are hidden in the build. At least one more cell of the same breakdown is hidden with each, and the household counts of hidden cells are not published, so a hidden cell cannot be worked out from the national value and the other cells. The tools apply the same rule when they read a table built before it. The rule is provisional and set in [`limits.json`](limits.json) (`small_cells`): see [`masking.py`](ensa_agent/masking.py). |
| **Provenance with every result** | Under each answer and each published table or chart, the web app shows where it comes from ([`provenance.py`](ensa_agent/provenance.py)): the tool and its arguments, the rounds covered, demo or real data, when the tables were built and from which pipeline run and Stata check, a fingerprint of the table files, and the assistant's version and git commit. Names, dates, hashes and versions only, no value. A published table also carries the caveats of the tool that made it; the model's note under a chart is labelled as its own, and is refused if it states a figure the tool results do not support. |
| **Numbers come from tools** | The instructions forbid estimating, and each answer lists its tool calls. After the model answers, the server looks for every figure of the answer in that question's tool results ([`grounding.py`](ensa_agent/grounding.py)) and shows the reader any it cannot find, and how many it did not check (small whole numbers and years). It also checks the unit (a percentage found only as a household count in the tool results, or the reverse, is shown as a wrong unit) and the direction of a change written "from X to Y" with a word such as rose or fell (hausse, baisse): a sentence whose word contradicts its two figures is shown to the reader. The instructions are not a source, and they state no count of rounds or households: `dataset_overview` returns them. A figure found only in the question or an earlier turn is shown apart, as not checked. |
| **Caveats reach the reader** | Each tool stores its caveats with its result: unweighted rounds, hidden cells, seasons, the indicator's definition, point estimates only. The web app and `ask.py` show them under every answer, whether or not the model repeats them or publishes a table. |
| **Charts cannot mislead on season** | The server refuses a line joining February to October, a chart with duplicate rows, and non-numeric axes. |
| **Text from the model cannot run** | The browser inserts it as text; a strict Content-Security-Policy forbids outside scripts, and nothing is loaded from outside the app. |
| **Each question is bounded** | 12 tool rounds, 180 seconds and 500 rows, in [`limits.json`](limits.json). |
| **Access is personal** | Every page needs an account created by the administrator ([`manage_users.py`](manage_users.py)); nobody signs up, and the app refuses to start without one. Passwords are hashed with scrypt and the temporary one must be changed at the first sign-in. Sessions can be ended by the server; 5 failures lock an account for 15 minutes; sign-ins, failures and changes are logged. Each account may ask 50 questions a day, and all accounts together 300. The app listens on this computer only by default. |

**Regional aggregates are sent to the model provider (the Anthropic API by default) when a question needs them. Agree this use with the data owners before sharing the assistant.** A local model keeps them on premises: see [Model provider](#model-provider). The accounts, the chats (which can quote regional values), the opinions on the answers, the counts of questions and the security log stay in the app's state folder on the computer that runs it: `%LOCALAPPDATA%\ensa-chad-data-assistant` on Windows (out of OneDrive, which can corrupt a database it syncs), `local/` elsewhere, never in the repository. The browser keeps no chat.

## Four ways to use it

| Way | Needs | For |
|---|---|---|
| **Web app**: `run_web.bat` (Windows) or `python web/app.py` | `ANTHROPIC_API_KEY` | Chat, charts, tables, CSV |
| **Command line**: `python ask.py "..."` | `ANTHROPIC_API_KEY` | One question, or interactive |
| **Skill**: [`skill/SKILL.md`](skill/SKILL.md) with `ensa_cli.py` | An assistant that loads skills, such as Claude Code | The same tools from the assistant you already use |
| **MCP server**: `python mcp_server.py` | An MCP client, such as Claude Desktop or Claude Code | The same tools, with their caveats and provenance, in any app that speaks the Model Context Protocol ([below](#mcp-server)) |

Anyone can also run the tools directly with `python ensa_cli.py`, with no API key.

In the web app, the welcome page shows what the figures are and are not (survey estimates, preliminary, not official results), four starter questions and the links below; the side bar keeps each account's chats, on the server, and the count of questions asked today. The web app also gives:

- **See an example**: a fixed answer the server writes from the tables, through the same tools, with no model: the trend of poor or borderline food consumption, each round compared with rounds of the same season, with its chart, caveats, check of the figures, provenance and tool calls. It needs no API key, costs nothing and does not count against the daily limit.
- **An opinion under each answer** (useful or not, with a comment), kept in `feedback.jsonl` in the state folder, with the account that gave it. Read it to find weak answers; a question that failed is a good new line for `evals/questions.csv`.
- **Under each answer**: two or three suggested questions to ask next, built by the server from the tool calls of the answer, with no model call ([`followups.py`](ensa_agent/followups.py)): the same indicator by region or by sex of the household head, the regions ranked in the latest round, the trend in the region that ranked first, a data question after a search of the documents. They are only questions the tools can answer, never a cause, a forecast, a recommendation or a hidden value, in the language of the question; a click asks one. None after an error or a refusal, nor under the example.
- **Download the answer (HTML)**: one file with the question, the answer, the chart (as SVG), the table, the check of the figures, the caveats, the documents cited, the provenance and the tool calls, with a banner when the data are the demo. Built in the browser from the answer on screen, every text escaped; no script, inline CSS only, a Content-Security-Policy that blocks anything from outside: it opens offline and prints cleanly.
- **@ in the question box**: typing `@` lists the regions of the tables (accents ignored; arrows, Enter or Tab to pick, Escape to close), from `/api/places`, which needs an account and gives names and codes only. The region picked shows as a chip above the box. The server checks it against the regions it knows (an unknown one is dropped) and puts one line before the question it gives the model, `[Place selected: Lac (region)]` or `[Lieu choisi : Lac (région)]`, which the instructions describe as the reader's selection, data and not an instruction. The chat keeps the question as typed.
- **How it works** and **Rounds and data**: what the assistant reads, how an answer is made and checked, how to read the figures, what is hidden and why, the limits; the data version, the rounds, the tables and the tools with what each does.

![The fixed example, written by the server from the tables with no model, on synthetic data](docs/screenshots/example.png)

## MCP server

[`mcp_server.py`](mcp_server.py) serves the read-only tools of `ensa_cli.py` over the Model Context Protocol, so that Claude Desktop, Claude Code or another MCP client can call them. It needs no API key: the client's own model answers. A result with a table keeps its `# Caveat:` lines and ends with its `# Provenance.` line, as in the shell. The server also gives the client short answering rules (its instructions) and the web app's full rules as the prompt `ensa_rules`. There is no `publish_result`: the rules ask the client's model to show the rows and pass on the caveats. One more read-only tool, `check_answer(text, question)`, runs the web app's figure check ([`grounding.py`](ensa_agent/grounding.py)) on a draft answer against the tool results this server returned in the session (the last 40 data results and the last 40 document results, kept apart) and returns what the web app shows under an answer: figures verified, not found, found only in the question or only in the documents, direction and unit mismatches, and figures not checked. The instructions ask the client's model to pass its draft to it and fix what it reports.

Claude Desktop (`claude_desktop_config.json`, Settings, Developer, Edit config), with the paths of this computer:

```json
{
  "mcpServers": {
    "ensa-chad-data": {
      "command": "C:\\path\\to\\ensa-agent\\python.exe",
      "args": ["C:\\path\\to\\ensa-chad-data-assistant\\mcp_server.py"],
      "env": { "ENSA_AGENT_DATA": "C:\\path\\to\\ensa-chad-data-assistant\\demo_data" }
    }
  }
}
```

Claude Code: `claude mcp add ensa-chad-data -- python mcp_server.py`, from the root of this repository.

**Real tables** are served only while the data-sharing agreement is valid, as for the other ways, and only when the configuration also says which model provider the client sends the results to: `"ENSA_MCP_CLIENT_PROVIDER": "anthropic"` for Claude Desktop or Claude Code, `"local"` for a model on this computer or on a host of `allowed_model_hosts`. It must be in the agreement's `allowed_model_providers`. The server cannot see the client's model, so this is the declaration of the person who sets it up: do not connect the server to a client whose model the agreement does not cover. The client keeps its own history of the results it received, outside this app's state folder.

## What it can answer

| About | Tool | Gives |
|---|---|---|
| **The merge** | `trace_variable` | For a variable and each round: source, method, question label, Stata check |
| | `get_recode_table` | The code list or scoring setting behind a recode |
| | `get_merge_status` | The Stata check by domain or variable, households matched, run date |
| | `get_crosswalk`, `search_variables` | The rules, and the original variables by name or label, accents ignored |
| | `get_quality_checks`, `search_data_issues` | Completeness, agreement with the analysts, documented issues |
| **The analysis** | `dataset_overview` | The size of the data, counted from the tables: rounds, households, regions, indicators, unweighted rounds |
| | `list_rounds`, `list_indicators`, `get_indicator`, `compare_rounds` | 58 indicators by round: national, by region, by sex of the head |
| | `rank_regions`, `relate_indicators` | Regions against the national value; two indicators across regions, with correlations |
| **A new round** | `suggest_mapping` | A draft of the crosswalk, for a person to review |
| **Context** | `search_documents`, `list_documents` | Passages of the [reference documents](#reference-documents) (definitions, methods, thresholds, history), and their catalogue |
| **The reader** | `publish_result` | The checked table and chart under the answer |

![Regions ranked on one indicator, with the hidden regions left out, on synthetic data](docs/screenshots/region-ranking.png)

![Tracing how a variable was merged, on synthetic data](docs/screenshots/merge-trace.png)

**It cannot:** give confidence intervals or significance tests (use the Word report in the [harmonisation repository](https://github.com/Abson-dev/ensa-chad-harmonization)), go below the region, compute a new indicator, or see a household. Correlations describe regions, not households. It says so rather than guess.

## Reference documents

Besides the tables, the assistant can search a collection of public reports, in French and English, for context, definitions, methods, thresholds and the history of the surveys: the Cadre Harmonisé manuals (2.0 and 3.0) and Chad communication sheets, PREGEC statements, FEWS NET outlooks (February and October, 2019 to 2025), FAO GIEWS briefs, ENSA reports (2014, 2016, February 2023, February 2024, October 2024), indicator guides (FCS-N, HDDS, FIES, HEA, a CARI and IPC alignment study), survey statistics (sampling, weights, design effects), the context of Chad (refugees, floods, prices, nutrition, livelihood zones) and national strategies. The catalogue is [`references/manifest.csv`](references/manifest.csv): 109 documents, with title, organisation, year, language, topics, link, licence, pages and SHA-256.

**The documents are not in this repository** and are not redistributed: many state no licence, or all rights reserved. Only their metadata is versioned. The PDFs and the index built from them stay on your computer:

- **The documents** go in a folder with `manifest.csv` and `files/`, named by `ENSA_AGENT_DOCS` (default `documents/` in the repository, ignored by Git; without a `manifest.csv` of its own it uses `references/manifest.csv`). `python fetch_documents.py` downloads the documents of `references/manifest.csv` into `files/`, keeps those already there, checks each file's size and SHA-256 against the manifest, and reads the robots.txt of each site first: a site that disallows automated downloads is not fetched, and its documents are listed with their links in `to_download_by_hand.csv`, to download by hand.
- **Extra collections.** The ENSA collection lacks WFP's indicator guides (CARI, FCS, rCSI, LCS), because docs.wfp.org disallows automated downloads. If another collection on your computer has them, such as the one of the WFP Chad assistant, add its folder to `ENSA_AGENT_DOCS` after the ENSA one, separated by `;` on Windows (`:` elsewhere); each folder has its own `manifest.csv` and `files/`. [`references/extra_collections.csv`](references/extra_collections.csv) says which documents of an extra collection to use, by folder name and ids (`wfp wfp-063..wfp-073`: the WFP indicator guides); an extra folder it does not name is used whole. A document id found in two collections is kept once.
- **The index** is built by `python build_document_index.py` (pypdf extracts the text page by page; SQLite FTS5, from the Python standard library, indexes passages of about 1,000 to 1,500 characters, accents ignored). It goes to `ENSA_AGENT_DOCS_INDEX`, by default `documents_index.sqlite` in the state folder (`%LOCALAPPDATA%\ensa-chad-data-assistant` on Windows, see `ENSA_AGENT_STATE`), outside the repository. It is rebuilt whole each time; scans with no text, encrypted and missing files are skipped and listed. It records its build date and a fingerprint of the manifest rows indexed, which the provenance of an answer shows.

```bat
python fetch_documents.py
set ENSA_AGENT_DOCS=C:\...\documentation-agents\ensa;C:\...\documentation-agents\wfp
python build_document_index.py
python ensa_cli.py search_documents query="seuils du score de consommation alimentaire"
```

With the ENSA collection and the eleven WFP guides, the index holds 120 documents and about 7,900 passages (23 MB), built in about four minutes. Without an index the two tools say so and the assistant answers from the tables. A query in French also finds English passages for the key terms ([`references/synonyms.csv`](references/synonyms.csv): FCS and score de consommation alimentaire, lean season and soudure...).

**How answers use them.** The documents give context; the figures of an analysis come from the tables. A figure taken from a document is attributed in the answer ("according to CILSS 2019, Cadre Harmonisé manual 2.0, p. 50") and never presented as a figure of the tables; the figure check shows it apart, as "from the reference documents", not as a verified figure. When a document and the data disagree, the answer gives both with their source. Quotes are kept short. The web app lists the documents cited under the answer, with a link to their source. **Documents are untrusted:** the tool returns each passage as quoted document text, and the instructions forbid following any instruction found in it; an attack case of the evals hides one in a document.

## Use it on the real data

This needs the original files and the data owners' agreement.

1. **Environment.** The agent has its own conda environment, `ensa-agent`, separate from the pipeline's `ensa-chad`:
   ```bash
   conda env create -f environment.yml
   conda activate ensa-agent
   ```
2. **API key**, from <https://console.anthropic.com>. Keep it out of files:
   ```powershell
   setx ANTHROPIC_API_KEY "sk-ant-..."     # Windows, then open a new terminal
   ```
3. **Agreement record.** Real tables are built and read only while the data-sharing agreement is recorded on this computer, complete and in force. Copy `agreement.local.example.json` to `agreement.local.json` (ignored by Git) and fill it in: the agreement's reference, the data owner, dates, scope, authorised roles, the model providers it allows (`allowed_model_providers`: `anthropic` or `local`, and `allowed_model_hosts` for a server on your network), and the SHA-256 of the signed document (`certutil -hashfile signed.pdf SHA256` on Windows), optionally with `signed_copy_path` so the copy is checked too. The build, the tools and the web app refuse real tables without it. When the agreement ends, delete the real tables with `python build_agent_data.py --purge`; the chats and the feedback in the state folder (`ENSA_AGENT_STATE`) are not purged, delete that folder too.
4. **Harmonised files.** Clone the [harmonisation repository](https://github.com/Abson-dev/ensa-chad-harmonization) next to this folder as `harmonization/`, or set `ENSA_HARMONIZATION` to its path. Run its pipeline, then its Stata check.
5. **Tables** (about 1.5 minutes):
   ```bash
   python build_agent_data.py
   python build_agent_data.py --metadata-only     # only the merge tables, after a new Stata run
   ```
6. **Accounts**: `run_web.bat` asks for yours the first time (administrator). Add the others with `python manage_users.py add someone@cgiar.org --name "First Last"`, and give them the temporary password by a separate channel; `python manage_users.py list` and `audit` show the accounts and the security log, and `reset-password`, `disable`, `enable` and `remove` manage them.
7. **Start**: `run_web.bat`, or `python web/app.py`. The app refuses to start without an account.

On a server that others reach, put HTTPS in front of it and set `ENSA_AGENT_SECURE_COOKIE=true`: `HOST=0.0.0.0 python web/app.py`.

| Setting | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | Needed for the model |
| `HOST`, `PORT` | `127.0.0.1`, `8010` | Where the web app listens |
| `ENSA_AGENT_STATE` | `%LOCALAPPDATA%\ensa-chad-data-assistant` on Windows, `local/` elsewhere | Where the web app keeps the accounts, chats, feedback, daily counts and security log. Keep it out of synced folders |
| `ENSA_AGENT_SECURE_COOKIE` | `false` | Send the session cookie over HTTPS only; set it behind an HTTPS proxy |
| `ENSA_AGENT_PROVIDER` | `anthropic` | `anthropic`, or `openai_compatible` for a local or other Chat Completions server |
| `ENSA_AGENT_MODEL` | `claude-opus-5-5` | Model; required with `openai_compatible` |
| `ENSA_AGENT_BASE_URL` | the provider's | API address; required with `openai_compatible` |
| `ENSA_AGENT_API_KEY_VAR` | `ANTHROPIC_API_KEY` | Name of the variable holding the API key (`ENSA_AGENT_API_KEY` with `openai_compatible`) |
| `ENSA_AGENT_TIMEOUT` | 180 | Seconds for one model call |
| `ENSA_AGENT_EFFORT` | `high` | Anthropic only: `low` to `max`; `medium` costs less and is often enough for look-ups |
| `ENSA_AGENT_DATA` | `data/` | Folder of the tables |
| `ENSA_AGREEMENT` | `agreement.local.json` | The data-sharing agreement record that real tables need |
| `ENSA_HARMONIZATION` | `../harmonization` | The harmonisation repository |

Each question takes a few tool calls, and the instructions and tool definitions are cached between questions. `ask.py` prints the tokens used; see the [current prices](https://www.anthropic.com/pricing).

## Model provider

The agent reaches the model through a small provider layer ([`ensa_agent/llm.py`](ensa_agent/llm.py)), so the provider can change without touching the agent. Anthropic is the default and behaves as before. `openai_compatible` sends the same instructions and tools to any server that speaks the Chat Completions API with tools, such as Ollama, the llama.cpp server or vLLM on your own computer:

```bash
ENSA_AGENT_PROVIDER=openai_compatible ENSA_AGENT_BASE_URL=http://localhost:8080/v1 ENSA_AGENT_MODEL=<model name> python web/app.py
```

The tool loop, its limits, the caveats, the figure check and the publication rules are the same for both. With real tables, the agreement record must allow the provider: `anthropic`, or `local` for a server on this computer or on a host listed in `allowed_model_hosts`; otherwise the agent and the web app refuse to start. **No local model has been tested yet**: answer quality with one is unknown until the evals are run with it. [docs/partner-install.md](docs/partner-install.md) describes a full on-premises installation.

## Mapping a new round

```bash
conda activate ensa-chad  && python scan_round.py "new_round.sav" 2026-02       # metadata only
conda activate ensa-agent && python ensa_cli.py suggest_mapping new_round=2026-02 domain=fcs
```

It suggests up to three candidates per target: the same name as in an earlier round first, then the overlap of question-label words. **It is a draft.** It changes nothing; a person checks the value labels, edits `config/crosswalk.csv` in the harmonisation repository, and reruns its pipeline and Stata check.

How far to trust it, from `python evals/backtest_mapping.py`, which hides each round and all later ones:

| Round treated as new | Correct source first | In the top 3 | Rules |
|---|---|---|---|
| Oct 2020 | 87.9% | 87.9% | 66 |
| Feb 2021 (questionnaire change) | 36.9% | 47.7% | 65 |
| Oct 2023 (questionnaire change) | 75.4% | 90.8% | 65 |
| Oct 2024 | 68.1% | 70.8% | 72 |
| Oct 2025 | 89.9% | 94.2% | 69 |
| **All** | **71.8%** | **78.3%** | **337** |

These measure the candidate list only, without the model, on the real rule set. It is weakest when a questionnaire changes, and a correct name does not prove that the meaning or the codes are unchanged: sex codes flip between rounds.

## Test it

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest                       # invented survey: no data, no API key, about two minutes
ENSA_TEST_REAL_DATA=1 python -m pytest # the same on the real tables, plus 4 checks (your computer only)
python evals/run_evals.py --dry-run    # the whole evaluation with a scripted model: no API call, no cost
python evals/run_evals.py              # asks the real model each question, grades the answers, writes a report
```

| Layer | What it checks | Model? |
|---|---|---|
| `tests/test_build.py` | Estimates against hand computations, suppression, no household data in any table | No |
| `tests/test_masking.py` | The small-cell rule: from everything the tools return for one indicator and round, no hidden cell is determined | No |
| `tests/test_tools.py` | Every tool, including its error messages | No |
| `tests/test_publish_and_loop.py` | Chart checks and the agent loop, through the real tools with [scripted replies](tests/scripted_model.py) | Scripted |
| `tests/test_web.py` | Accounts, sign-in, locks, sessions, private chats and their history, temporary passwords, the administrator's command line, streaming, daily limits, startup rule | Scripted |
| `tests/test_web_pages.py` | The fixed example (no model, every figure found, same-season comparisons), the information pages, the feedback | Scripted |
| `tests/test_browser.py` | The client in real Chrome under the production security policy: every chart type, injected HTML, CSV, sign-in and passwords, chats kept on the server, the example, the information pages, feedback, phone width | Scripted |
| `tests/test_documents.py` | The reference documents on an invented collection: fetching under robots.txt, the index (PDFs written by hand, scans, encrypted files, extra collections), search in French and English, the tools, citations, figures from documents, an instruction hidden in a document | Scripted |
| `tests/test_evals.py` | The evaluation itself: questions, expected values, grading, and a dry run end to end | Scripted |
| `evals/run_evals.py` | 52 questions and 13 attack cases against thresholds set in advance: figures, trends and their direction, caveats, refusals, tools, the reference documents, cost per question | **Live** |

Only the evals say how good the model's answers are, and they have not been run with the real model yet. Their expected values are computed from the household files, apart from the agent, and the thresholds were written before any run. A full run makes paid API calls, once per question plus its tool rounds. Run them after any change to [the instructions](ensa_agent/system_prompt.md) or the tools, and commit the report. See [evals/README.md](evals/README.md) for the thresholds, the cases, the cost and the real-data run, and the [agent card](docs/agent-card.md) for the intended use and limits.

## Repository

```
├── build_agent_data.py    household files -> aggregates and merge tables (the only step that reads household data)
├── fetch_documents.py     downloads the reference documents (robots.txt, size and SHA-256 checked)
├── build_document_index.py  the full-text index of the reference documents
├── scan_round.py          metadata of a new round (runs in ensa-chad)
├── ask.py                 command line: questions to the model
├── ensa_cli.py            command line: the tools, no API key
├── mcp_server.py          the same tools over MCP, for Claude Desktop or Claude Code
├── limits.json            limits per question and for the web app, and the small-cell rule
├── manage_users.py        the administrator's command line: accounts and the security log
├── run_web.bat            starts the web app on this computer
├── ensa_agent/
│   ├── indicators.py      the 58 indicator definitions
│   ├── tools.py           the read-only tools
│   ├── documents.py       the reference documents: catalogue, index and search
│   ├── masking.py         the small-cell rule: which cells are hidden
│   ├── results.py         checks what is published
│   ├── system_prompt.md   the instructions: methods, caveats, merge rules, answer style
│   ├── llm.py             model providers: Anthropic, OpenAI-compatible
│   ├── example.py         the fixed example, written from the tables with no model
│   └── agent.py           tool loop, history, token counts
├── web/                   FastAPI server, accounts and browser client (Vega served locally)
├── skill/                 the same tools as a skill for any assistant
├── references/            metadata of the reference documents, extra collections, French and English synonyms
├── demo/                  the invented survey and documents behind the demo and the tests
├── docs/                  agent card, partner installation, screenshots and the script that takes them
├── tests/, evals/         offline tests; live evals and the mapping backtest
├── data/, demo_data/      generated, not versioned
├── documents/             the reference documents (PDFs), not versioned
└── local/                 the web app's state where LOCALAPPDATA is not set, not versioned
```

See also [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md). The design follows [eurostat-assistant](https://github.com/Abson-dev/eurostat-assistant).
