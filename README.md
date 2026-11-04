# ENSA data assistant (AI agent)

The AI assistant of the [ENSA Chad harmonisation](https://github.com/Abson-dev/ensa-chad-harmonization). That repository builds the harmonised files; this one answers questions about them. It holds code and documentation, with no household data and no estimates; its screenshots show only household counts per round.

Ask, in plain English or French, how the ENSA Chad rounds were merged and what they show:

> *How was the sex of the household head merged across the rounds? Is any value wrong?*
>
> *Which regions had the highest poor or borderline food consumption in October 2025?*
>
> *Pourquoi l'accord du LCS avec les analystes est-il faible en février 2019 ?*

Every answer comes with its table, a chart when it helps, a CSV download and the tool calls behind it. The design follows [eurostat-assistant](https://github.com/Abson-dev/eurostat-assistant): the model only chooses data and chart settings, the server checks them, and nothing the model writes runs as code.

![The assistant's home page](docs/screenshots/12-agent-home.png)

![Tracing how a variable was merged, from a test with scripted model replies](docs/screenshots/13-agent-trace.png)

*From a browser test with scripted model replies: the table is real, the sentences are not the model's.*

**Status: tested offline, not yet with the live model.** There was no API key when this was built, so the tools, publishing, web app and security checks are tested, but the quality of the model's answers is not. Run the evals below before relying on it.

## Three ways to use it

| Way | Needs | For |
|---|---|---|
| **Web app**: `run_web.bat` (Windows) or `python web/app.py` | `ANTHROPIC_API_KEY` | Chat, charts, tables, CSV |
| **Command line**: `python ask.py "..."` | `ANTHROPIC_API_KEY` | One question, or interactive |
| **Skill**: [`skill/SKILL.md`](skill/SKILL.md) with `ensa_cli.py` | Any assistant that loads skills, such as Claude Code; no key of its own | The same tools from your current assistant |

`python ensa_cli.py list` shows every tool. Any person can run them too: `python ensa_cli.py trace_variable target=HHHSex`.

## Data boundary: no household data leaves the machine

```
output/ensa_*.csv, Stata reports,  ──►  build_agent_data.py  ──►  data/          ──►  tools  ──►  Claude API
crosswalk workbook, config/             (runs locally)            aggregates, metadata      (read-only)
                                                                  cells < 30 HH suppressed
```

- `build_agent_data.py` is the **only** step that reads household files. `data/` holds indicators by round × {national, region, sex of head}, QC tables, crosswalk rules, recode tables, the variable inventory and the counts of the Stata check.
- The inventory and `scan_round.py` keep variable names and question labels only. Code lists and value ranges stay out, because they can name villages or enumerators.
- No tool can return a household record, and the tests check that no file in `data/` has household-level columns.
- `data/` is **not versioned**. Regional aggregates are sent to the API when a question needs them: **agree this use with the data owners (SISAAP / WFP) before sharing the assistant.**

## Setup

1. The agent has **its own conda environment**, `ensa-agent`, separate from the pipeline's `ensa-chad`:
   ```bash
   conda env create -f environment.yml      # or: conda env update -f environment.yml --prune
   conda activate ensa-agent
   ```
2. An Anthropic API key, from <https://console.anthropic.com>:
   ```powershell
   setx ANTHROPIC_API_KEY "sk-ant-..."     # Windows, then open a new terminal
   ```
3. Clone the [harmonisation repository](https://github.com/Abson-dev/ensa-chad-harmonization) next to this folder as `harmonization/`, or set `ENSA_HARMONIZATION` to its path. Run its pipeline and its Stata check, which need the original files and the data owners' agreement.
4. Build the tables (about 1.5 minutes):
   ```bash
   python build_agent_data.py
   python build_agent_data.py --metadata-only   # only the merge tables, after a new Stata run
   ```

Settings (environment variables): `ENSA_AGENT_MODEL` (default `claude-opus-5-5`), `ENSA_AGENT_EFFORT` (`low` … `max`, default `high`), `ENSA_AGENT_DATA` (folder of the tables). The limits per question are in [`limits.json`](limits.json): 12 tool rounds, 180 seconds, 500 rows shown.

### The web app

`run_web.bat` opens <http://127.0.0.1:8010> with no password, reachable from this computer only. Anywhere else:

```bash
APP_PASSWORD=... HOST=0.0.0.0 python web/app.py
```

It refuses to start on a reachable host without `APP_PASSWORD`. A session lasts 12 hours, unlock attempts are limited, one question runs at a time, and pages load nothing from outside the app. Chat history stays in the browser. Answers can quote regional values, so use a shared computer with care.

## What it can answer

| About | Tool | Gives |
|---|---|---|
| **The merge** | `trace_variable` | For a variable and each round: source, method, label and the Stata check |
| | `get_recode_table` | The code list or scoring setting behind a recode |
| | `get_merge_status` | The Stata check by domain or variable, households matched, and the run date |
| | `get_crosswalk`, `search_variables` | The rules, and the inventory of the original files by name or label (accents ignored) |
| | `get_quality_checks`, `search_data_issues` | Completeness, agreement with the analysts, the 20 documented issues |
| **The analysis** | `list_indicators`, `get_indicator`, `compare_rounds` | The 58 indicators by round, nationally, by region or sex of the head |
| | `rank_regions`, `relate_indicators` | Regions ranked against the national value; two indicators across regions, with correlations |
| **A new round** | `suggest_mapping` | A draft of the crosswalk, for a person to review |
| **The reader** | `publish_result` | The table and chart under the answer, refused if the data cannot support them (for example a line joining February to October) |

It has no confidence intervals or significance tests (use the Word report from `analysis/` in the harmonisation repository), no breakdown below region, and nothing outside these tables. Correlations describe regions, not households.

## Mapping a new round

```bash
conda activate ensa-chad && python scan_round.py "new_round.sav" 2026-02    # metadata only
conda activate ensa-agent && python ensa_cli.py suggest_mapping new_round=2026-02 domain=fcs
```

It suggests up to three candidates per target: the same name as in an earlier round first, then the overlap of question-label words. **It is a draft.** It changes nothing; a person checks the value labels, edits `config/crosswalk.csv` in the harmonisation repository, then reruns its pipeline and `stata/00_run_all.do`.

How far to trust it, from `python evals/backtest_mapping.py`, which hides each round and all later ones:

| Round treated as new | Correct source first | In the top 3 | Rules |
|---|---|---|---|
| Oct 2020 | 87.9% | 87.9% | 66 |
| Feb 2021 (questionnaire change) | 36.9% | 47.7% | 65 |
| Oct 2023 (questionnaire change) | 75.4% | 90.8% | 65 |
| Oct 2024 | 68.1% | 70.8% | 72 |
| Oct 2025 | 89.9% | 94.2% | 69 |
| **All** | **71.8%** | **78.3%** | **337** |

These measure the candidate list only, without the model. It is weakest when a questionnaire changes, and a correct name does not prove that the meaning or the codes are unchanged: sex codes flip between rounds under similar names.

## Check it

```bash
python -m pytest tests -q               # offline: tools, publishing, the agent loop, web app, security (no API calls)
python evals/run_evals.py --dry-run     # the eval questions and their expected values
python evals/run_evals.py               # asks the model each question and grades the answers
```

The offline tests replay scripted tool calls through the real tools ([`tests/scripted_model.py`](tests/scripted_model.py)), so they say nothing about the model's own choices. The evals do: they check for the right number (± 0.15) and the expected caveats. A full run calls the API once per question. Re-run it after any change to the instructions (`ensa_agent/system_prompt.md`) or the tools.

## Files

```
ensa-chad-data-assistant/
├── build_agent_data.py    household files -> aggregates and merge tables (the only step that reads household data)
├── scan_round.py          metadata of a new round (runs in ensa-chad)
├── ask.py                 command line: one question or interactive
├── ensa_cli.py            the tools from a shell, no API key
├── limits.json            limits per question and for the web app
├── run_web.bat            starts the web app on this computer
├── ensa_agent/
│   ├── indicators.py      the 58 indicator definitions
│   ├── tools.py           the read-only tools
│   ├── results.py         checks what is published: columns, chart type, row limits
│   ├── system_prompt.md   the instructions: methods, caveats, merge rules, answer style
│   └── agent.py           EnsaAgent: tool loop, history, token counts
├── skill/SKILL.md         the same tools as a skill for any assistant
├── web/                   FastAPI app and browser client (Vega served locally)
├── tests/                 offline tests and the scripted model
├── evals/                 questions.csv, run_evals.py, backtest_mapping.py
└── data/                  generated, not versioned
```

## Cost

Each question takes a few tool calls. The instructions and tool definitions are cached between questions. `ask.py` prints the tokens used; check the current prices at <https://www.anthropic.com/pricing>.
