# Contributing

## Never commit survey data

This repository is public and holds no survey data. Do not commit household files, `data/`, `.sav`, `.dta` or `.xlsx` files, evaluation answers, API keys, or screenshots with real estimates. Take screenshots on the invented survey (`demo/make_demo_data.py`).

Real regional estimates are shared only with the agreement of the data owners (SISAAP / WFP).

## Set up

```bash
python -m venv .venv && source .venv/bin/activate    # or the conda environment in environment.yml
pip install -r requirements.txt -r requirements-dev.txt
```

## Before a pull request

```bash
ruff check .
python -m pytest
```

Both run in GitHub Actions on every pull request, with no data and no API key. If you have the real tables, also run `ENSA_TEST_REAL_DATA=1 python -m pytest`.

## Changing the assistant

- **A new tool.** Add it to `ensa_agent/tools.py` and to `TOOLS`. It must read only `data/`. Return tables through `_result`, so they can be published, and return a message the model can act on when an argument is wrong. Add tests for both.
- **New data for the tools.** Add it in `build_agent_data.py` and in `demo/make_demo_data.py`, so the tests can cover it. It must hold aggregates or metadata only: no household records, no code lists that could name people or villages. Extend the checks in `tests/test_build.py`.
- **The instructions** (`ensa_agent/system_prompt.md`) or a tool description. Run `python evals/run_evals.py` and report the result in the pull request: offline tests cannot judge the model's answers. Add an eval to `evals/questions.csv` for any new behaviour.
- **The rules for reading the data** belong in the instructions; the rules for computing them belong in the harmonisation repository.
- **The browser client.** Text from the model or the data goes through `textContent`, never `innerHTML`. Keep every asset local: the Content-Security-Policy allows nothing else, and `tests/test_browser.py` fails on outside requests.
