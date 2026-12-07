# biobankQA-RU: code and reported results

This reduced release accompanies the biobankQA-RU study. It contains the research pipeline, prompt templates, analysis code, reported numerical tables, and figures.

The 47 multiple-choice questions and 14 open situational tasks, with answer keys for the multiple-choice questions, are published in `questions/`. Model answers, judge scores and expert ratings (pseudonymized as `expert_1`/`expert_2`) are published in `data/`. The source corpus, retrieval caches, the prebuilt index, raw provider traces, and manuscript documents are withheld and must not be added to this repository.

## Contents

- `benchmark/`: generation, retrieval, parsing, judging, export, and analysis code.
- `data/`: `tasks.jsonl`, `candidate_answers.jsonl` (all model answers, Direct and RAG), `judge_scores.jsonl`, `annotations.jsonl` (expert ratings), `iteration_diagnostics.jsonl` — inputs of `code/reproduce.py`.
- `questions/`: the benchmark questions and answer keys (`biobankqa_v0.jsonl`, with a field description in `questions/README.md`).
- `prompts/` and `documentation/`: prompt templates and corpus metadata.
- `code/`: offline analysis code and release checks.
- `expected/`: frozen reference result tables.
- `results/reproduced/`: previously computed tables, plots, and historical validation report.
- `figures/article/`: figure assets supplied with the manuscript; `Fig_1.svg` and `Fig_2.svg` are editable vector versions (text kept as text) rebuilt from `Fig_1_data.csv`/`Fig_2_data.csv` by `make_fig1.py`/`make_fig2.py`.

## Check this release

Use Python 3.11 or later. The integrity and release tests use only the standard library:

```sh
python code/verify_release.py
python code/test_release.py
```

`MANIFEST.json` records the size and SHA-256 digest of every released file. The checks also reject withheld data directories and intermediate artifact formats.

## Reproduction and model runs

Numerical reproduction of the reported tables runs offline from `data/` (`python code/reproduce.py --out OUT --no-plots`; requires `requirements.txt`) and ends with `PASS` after checking 1350 reference cells and 1068 F1/EM recomputations. New model generation additionally needs the withheld corpus, retrieval index and provider credentials. `code/reproduce.py` exits with an explanation when `data/` is absent.

The analysis dependencies are in `requirements.txt`; pipeline dependencies are in `requirements-pipeline.txt`. Model scripts additionally require provider credentials supplied locally through environment variables. Run any experiments with private inputs in a separate private checkout. Hosted model aliases and provider behavior may change, so new generation can differ from the study outputs.

## License

MIT for software code in `benchmark/` and `code/`; CC BY 4.0 for the other original materials. Authors and copyright holders will be added after the journal publication; see `DATA-LICENSE.md`, `RIGHTS-STATUS.md` and `CITATION.cff`.
