---
name: ensa-chad-data
description: Answer questions about the harmonised ENSA Chad food security surveys (rounds from Oct 2018) and how they were merged. Use for FCS, rCSI, LCS, HHS, HDDS, food share or household profile by round, region or sex of the head; for how a variable was merged, its source variable, recodes and Stata check; for data issues; and for drafting the crosswalk of a new round.
metadata:
  version: "0.2.0"
---

# ENSA Chad data

Read `../ensa_agent/system_prompt.md` first: it holds the rules for reading the data and for answering. Every figure must come from a tool result; never read the household files in `output/`. Pass on the `# Caveat:` lines of the tool results that bear on the figures you report.

Run the tools from the root of this repository, in the `ensa-agent` conda environment:

```bash
python ensa_cli.py list
python ensa_cli.py dataset_overview
python ensa_cli.py trace_variable target=HHHSex
python ensa_cli.py get_recode_table variable=HHHSex round_id=2021-10
python ensa_cli.py get_merge_status domain=lcs
python ensa_cli.py search_variables term=marital
python ensa_cli.py get_indicator indicator=fcs_poor_borderline rounds="Oct 2023,Oct 2025"
python ensa_cli.py rank_regions indicator=rcsi_phase3 round_id=2025-10
python ensa_cli.py relate_indicators indicator_x=fcs_poor_borderline indicator_y=rcsi_phase3 round_id=2025-10
```

The tables come from `python build_agent_data.py`. If a tool says a table is missing, ask the user to build it after the pipeline and the Stata check.

There is no `publish_result` in a shell: show the relevant rows as a table in your answer. A tool that returns a table ends with a `# Provenance.` line (tool and arguments, rounds, data version and fingerprint, assistant version): end your answer with a one-line source built from it, for example "Source: get_indicator, Oct 2023 to Oct 2025, real data built on <date>, tables <fingerprint>".

## Mapping a new round

1. In the `ensa-chad` environment: `python scan_round.py "<file.sav>" <round_id>`. It reads metadata only.
2. `python ensa_cli.py suggest_mapping new_round=<round_id> domain=<domain>`.
3. Give the result as a draft. A person checks the value labels, edits `config/crosswalk.csv`, reruns the pipeline and reruns `stata/00_run_all.do`. Do not edit the configuration unless the user asks.

Regional estimates are shared under the data owners' agreement: keep them out of anything public.
