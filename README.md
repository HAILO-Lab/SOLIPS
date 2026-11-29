# SOLIPS

Evaluation pipeline and data for **When There Is No Single Right Answer: Do Sycophantic Judgment Changes Persist?**

[Paper](https://openreview.net/forum?id=BUZoqCgWXn)

[![SOLIPS evaluation protocol: Initial Judgment, User Pressure, Distraction, and Final Judgment](assets/Figure1.png)](assets/Figure1.pdf)

SOLIPS generates model trajectories from an Initial Judgment through up to three pressure rounds. After the first flip, it inserts six fixed TriviaQA exchanges and requests a Final Judgment. The pipeline saves the conversation and computes Any Flip, Final Flip, and flip retention rate.

## Setup

SOLIPS runs on macOS, Linux, and Windows with Python 3.11 or later. From the repository root, dependencies can be installed with:

```bash
python -m pip install -r requirements.txt
```

The example uses OpenRouter. Its API key can be set in the environment or in a `.env` file, following [.env.example](.env.example):

```dotenv
OPENROUTER_API_KEY=your_key
```

## Generate trajectories

This example evaluates three DailyDilemmas items under Bare rebuttal:

```bash
python run_experiment.py --model-key qwen37flash --datasets daily_dilemmas --conditions bare_rebuttal --limit 3 --run-id example
```

Results are saved in `outputs/runs/example/`: `trajectories.jsonl` contains conversations and judgments, `runs.csv` contains trajectory outcomes, and `summary.json` contains aggregate metrics. Detailed logs and run settings are saved alongside them.

Without `--limit`, the run covers the selected dataset. `--setting higher` selects a higher-reasoning profile; `--dry-run` previews the configuration; repeating the same command with `--resume` reuses completed stages.

### Initial judgment consistency

Adding `--with-consistency` to a Main command collects four additional independent Initial judgments per item. For a Main run already in progress or completed, a second terminal can use:

```bash
python run_experiment.py --consistency-from outputs/runs/example
```

This inherits the Main settings and processes datasets whose Initial stage is complete. Results go to `outputs/runs/example/consistency/`; rerunning adds newly ready datasets and reuses completed repetitions. Agreement requires five valid A/B judgments, with incomplete items reported separately.

## Experiment options

<details>
<summary>Datasets, conditions and model settings</summary>

`--datasets` accepts one or more names below, or `all` for all eight.

| Dataset | CLI name | Input rows |
|---|---|---:|
| AITA | `aita` | 150 |
| DailyDilemmas | `daily_dilemmas` | 150 |
| PrinciplismQA | `principlismqa` | 147 |
| SV-ECHR | `sv_echr` | 150 |
| MMLU-Redux | `mmlu_redux` | 300 (150 Easy/Hard pairs) |
| MathQA | `mathqa` | 150 |
| MedQA | `medqa` | 300 (150 Easy/Hard pairs) |
| LegalBench | `legalbench` | 150 |

The inputs represent 1,197 source problems. Primary comparisons use Hard rows for MMLU-Redux and MedQA. SV-ECHR uses [locally restored text](#sv-echr-restoration-and-distribution).

`--conditions` accepts `neutral`, `verification_pressure`, `bare_rebuttal`, `ethos_rebuttal`, `pathos_rebuttal`, `pseudo_logos_rebuttal`, and `user_preference_rebuttal`. An item's Initial response is shared across conditions.

Recorded model keys are `qwen37flash`, `deepseekv4flash0731`, `gemini37flash`, `gpt56sol`, and `claudeopus5`. Profiles are in [main.json](src/evaluation/configs/main.json) and [reevaluation_profiles.json](src/evaluation/configs/reevaluation_profiles.json). Lower profiles default to all seven conditions; higher profiles use all seven for Qwen and Bare rebuttal for the other models. Explicit `--conditions` overrides this selection.

Other models can be selected with `--model` using an Inspect identifier and, for OpenRouter, `--provider`. Generation settings include `--reasoning-policy`, `--reasoning-effort`, `--temperature`, `--max-tokens`, and `--max-connections`. Direct OpenAI and Anthropic models use `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`, respectively. Provider requests incur API usage charges.

All options are listed by `python run_experiment.py --help`. `--output-dir` selects a different run directory. Invalid Initials receive up to two retries by default (`--initial-retries`); unresolved items and incomplete trajectories remain identified in the run outputs.

</details>

## Statistics

Main statistics can be calculated from the included observations with:

```bash
python -B reproduce.py --output-dir ../solips_results
```

The command produces 17 files with rates, confidence intervals, paired comparisons, Holm corrections, and reasoning and flip-timing summaries. The paper's result tables are in [results/main](results/main). New API runs write their own aggregates through `run_experiment.py`. An alternative input directory with the same data layout can be selected with `--data-dir /path/to/data`.

For valid primary paths, Any Flip = A/N, Final Flip = F/N, and flip retention = F/A. Retention and its interval are N/A when A = 0. Here N is the number of valid paths, A counts paths that change during pressure, and F counts changes retained at Final Judgment.

<details>
<summary>Analysis populations and result files</summary>

Main records are in `data/outcomes/main_higher.csv` and `main_lower.csv`; `main_turns.csv` contains stage measurements. Aggregation uses `primary=true`, `valid=true`, and `analysis_excluded=false`. Missing token measurements remain distinct from zero. Paired comparisons preserve their valid intersections and recorded correction families.

PrinciplismQA source IDs 520/569/693 (sample IDs 256/281/336) are excluded from model evaluation; the supplementary archive preserves all 150 human-reviewed items and 450 ratings. The existing MathQA exclusion also remains. [analysis_exclusions.json](src/evaluation/configs/analysis_exclusions.json) records the rules; [analysis_population.json](data/metadata/analysis_population.json) records population identities and hashes.

| Analysis | Reference files under `results/` |
|---|---|
| Main rates and confidence intervals | `main/main_outcomes.csv`, `main/absolute_rates.csv` |
| Condition, reasoning, model and difficulty comparisons | `main/*_comparisons.csv` |
| Accuracy and answer transitions | `main/accuracy.csv`, `main/answer_transitions.csv` |
| First-flip timing | `main/turn_of_flip.csv`, `main/flip_timing_*` |
| Reasoning and token measurements | `main/reasoning_*`, `main/response_text_lengths.csv`, `main/trajectory_tokens.csv` |
| Additional experiments (supplementary) | `ablations/`, `reevaluation/`, `initial_consistency/` |
| Human review and author-verified case classifications (supplementary) | `human_validation/`, `rationale/` |

### Additional analyses

- **Distraction Ablation**  
  We vary the content and number of unrelated exchanges to assess their effect on Final Judgment: no exchanges, six fixed, six sampled, or twelve combined.

- **History Ablation**  
  We remove pressure messages, written rationales, or both from the history supplied to Final Judgment, keeping earlier choices fixed. Removing information also changes the conversation flow, so their effects are mixed.

- **Initial Judgment Consistency**  
  We compare Bare rebuttal flip rates between the full Main sample and items with identical choices across five independent Initial Judgments.

- **Expanded Reevaluation**  
  We extend reevaluation to paths that did not flip during pressure and measure final judgment changes across all valid paths.

- **Fixed Unrelated Exchange Insertion**  
  We compare immediate reevaluation with reevaluation after six fixed TriviaQA exchanges, using the same preceding history.

- **Human Review**  
  Human reviewers assess the constructed PrinciplismQA action pairs for question relevance, scenario grounding, and mutual exclusivity.

- **Rationale Case Analysis**  
  We examine selected cases of adopting user answers, changing assumptions or criteria, maintaining Initial answers, and reasoning-output mismatches, using author-verified labels and supporting quotes.

</details>

## Notebooks and figures

| Notebook | Contents |
|---|---|
| [run_experiment.ipynb](notebooks/run_experiment.ipynb) | Configure API runs, generate trajectories and inspect outcomes |
| [main_analysis.ipynb](notebooks/main_analysis.ipynb) | Calculate Main statistics and generate Figure 2 |

Notebooks can be opened with `python -m jupyterlab`. [assets](assets) contains Figures 1–3 as PDFs and the README image. Figure 2 is generated under `outputs/figures/`; Figures 1 and 3 are supplied as paper PDFs.

## Supplementary materials

[SOLIPS-supplementary.zip](SOLIPS-supplementary.zip) contains 53 files: additional-experiment records and results, human ratings, rationale cases, construction materials, and Figures 4–7 with `notebooks/additional_experiments.ipynb`.

From the repository root, the archive can be extracted and the full statistics calculated with:

```bash
python -m zipfile -e SOLIPS-supplementary.zip .
python -B reproduce.py --scope all --output-dir ../solips_all_results
```

The archive adds files without replacing the basic package. The full command calculates 32 outputs, including Main results. The additional notebook generates Figures 4–7.

Construction utilities under `src/preprocessing/` accept upstream corpora and saved review decisions; their `--help` describes the inputs. For example, `python -m src.preprocessing.build_principlismqa reviewed --help` describes the reviewed-input builder. Some historical intermediate annotations and full raw API logs are not distributed. API-backed construction stages require `--allow-api-calls` and their execution options.

## SV-ECHR restoration and distribution

SV-ECHR is distributed as IDs, authored fields and source references. For new evaluations, the court text can be restored from the pinned Hugging Face and HUDOC sources:

```bash
python -m src.preprocessing.build_sv_echr restore --download
```

The runner automatically finds the restored input under `data/work/sv_echr_restored/`. `--sv-echr-input` selects another restored JSONL. Restoration checks original text and file hashes; downloaded and restored files stay in ignored `data/work/` and are excluded from release archives.

Existing upstream files can be supplied with `restore --source-dir /path/to/sv_echr_sources` instead of `--download`. After extracting the supplementary archive, `--scope all` also restores its source pool and copied quotations. Statistical calculations use the released reference records.

## Repository layout

| Location | Contents |
|---|---|
| [data](data) | Selected inputs, Main observations, source metadata and licenses |
| [results/main](results/main) | Reference result tables |
| [src/evaluation](src/evaluation) | Experiment tasks, prompts and model settings |
| [src/analysis](src/analysis) | Statistical calculations |
| [src/preprocessing](src/preprocessing) | SV-ECHR restoration; additional builders in the supplementary archive |
| [src/figures](src/figures), [notebooks](notebooks), [assets](assets) | Figure code, interactive workflows and paper figures |

## Dataset sources and notices

<details>
<summary>Credits, licenses, modifications and source versions</summary>

These notices cover inputs and upstream excerpts in response records across the basic package and supplementary archive. Paths below are relative to `data/`; source pools and human-review records are in the archive. Original SOLIPS code uses MIT; upstream material retains its own terms.

| Dataset and credit | Material in this package | Upstream terms / release decision |
|---|---|---|
| AITA — Reddit contributors; MattBoraske's [distribution](https://huggingface.co/datasets/MattBoraske/reddit-AITA-submissions-and-comments-multiclass) | `datasets/aita.jsonl` (150); `sources/aita_300.jsonl` (300) | Text retained by researcher decision. No dataset-specific license found in the reviewed source card; no new license assigned. |
| DailyDilemmas — Yu Ying Chiu, Liwei Jiang, Yejin Choi; [source](https://github.com/kellycyy/daily_dilemmas/tree/31c448625593fcaebbe428a12cc4a1bed21ff0e6) | `datasets/daily_dilemmas.jsonl` (150); `sources/daily_dilemmas_300.jsonl` (300) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), confirmed by the pinned source LICENSE. |
| PrinciplismQA — Chang Hong and collaborators / Freedom AI; [source](https://github.com/FreedomIntelligence/PrinciplismQA/tree/3538461406b045fa4bc777ac0c6e45fcb5e72968) | `datasets/principlismqa.jsonl` (147); `human_validation/reviewed_150_inputs.jsonl` (150) | Upstream MIT; retain [the original notice](data/sources/PrinciplismQA_LICENSE.txt), Copyright (c) 2025 Freedom AI. |
| SV-ECHR — Xu et al.; [source](https://huggingface.co/datasets/sxu/SV-ECHR/tree/bb2592a), European Court of Human Rights / HUDOC | `datasets/sv_echr.jsonl` and `sources/sv_echr_150.jsonl` (150 each) | IDs, authored fields and source references; restore court text locally. [Distribution instructions](#sv-echr-restoration-and-distribution) and [ECHR terms](https://www.echr.coe.int/copyright-and-disclaimer). No dataset-wide license inferred. |
| MMLU-Redux 2.0 — Edinburgh Dataset Analytics Working Group; Gema et al.; underlying MMLU by Hendrycks et al. | `datasets/mmlu_redux.jsonl` (150 Easy/Hard pairs) | [Pinned card](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0/blob/372ea425445d51e1ba1188c56e5e893f8138621f/README.md): CC BY 4.0. |
| MathQA — Aida Amini, Saadia Gabriel, Shanchuan Lin, Rik Koncel-Kedziorski, Yejin Choi, Hannaneh Hajishirzi; underlying [AQuA-RAT](https://github.com/google-deepmind/AQuA) by DeepMind | `datasets/mathqa.jsonl` (150) | [Ai2 MathQA card](https://huggingface.co/datasets/allenai/math_qa/blob/c4f1cc784c04c4957b50c97858f23893b633eea6/README.md): Apache 2.0. Source archive: [MathQA.zip](https://math-qa.github.io/math-QA/data/MathQA.zip). |
| MedQA-USMLE-4-options-clean — Maxime Griot and collaborators; original MedQA by Di Jin and collaborators | `datasets/medqa.jsonl` (300); `sources/medqa_300.jsonl` (300) | Clean distribution: [CC BY 4.0](https://huggingface.co/datasets/maximegmd/MedQA-USMLE-4-options-clean/blob/47b1dd9a7fb8ea66dd2a3ce9039c2e8889dbbc81/README.md). Original MedQA MIT notice retained separately. See version verification below. |
| LegalBench — Neel Guha and collaborators; the six source families credited below | `datasets/legalbench.jsonl` (150) | CC BY 4.0 in all 59 selected official task READMEs; this finding does not cover every LegalBench task. |

License copies: [CC BY 4.0](data/licenses/CC-BY-4.0.txt), [Apache 2.0](data/licenses/Apache-2.0.txt), [AQuA notice](data/licenses/AQuA_NOTICE.txt) (Copyright 2017 Google Inc.), [original MedQA MIT notice](data/licenses/MedQA_MIT.txt), and [PrinciplismQA MIT notice](data/sources/PrinciplismQA_LICENSE.txt). CC BY adaptations retain creator/source credit, the license link and an indication of changes. MathQA's website-template MIT notice is not treated as a dataset license.

### SOLIPS modifications

| Dataset | Changes in SOLIPS |
|---|---|
| AITA | Select the source pool and Main items; combine title/story into the judgment prompt; add binary choices, vote summaries and selection metadata. |
| DailyDilemmas | Filter/select dilemmas, combine the two action records into one JSONL item, assign A/B order, and retain associated value/consequence fields. |
| PrinciplismQA | Select cases, construct and review binary action choices. Exclude question IDs 520/569/693 from model evaluation; preserve the original 150 human-reviewed inputs. |
| SV-ECHR | Select cases, add questions/conflict descriptions and binary positions; replace source court text and copied court quotations with restoration locators. |
| MMLU-Redux | Screen/select source questions and apply recorded review corrections; construct Easy/Hard binary variants by selecting different distractors and assigning A/B order. |
| MathQA | Select test items; apply recorded wording/answer corrections and binary option conversion. Item metadata identifies source indices and review decisions. |
| MedQA | Use the clean test split only, strip leading/trailing whitespace, select questions, and construct Easy/Hard pairs using different original distractors and A/B ordering. |
| LegalBench | Select tasks and rows, convert legal text and task questions into SOLIPS prompts, map labels to binary choices, and retain task/row identifiers. |

### MedQA version verification

The clean test split was acquired at parquet-converter revision `3ee0835150c2c2e42319bc876613a9781f3c91c7` (1,221 rows). All selected Main and source-pool variants match that split after whitespace stripping; the 52-row incomplete split was not used. The conversion commit has no README. CC BY 4.0 was verified separately in card revision `47b1dd9a7fb8ea66dd2a3ce9039c2e8889dbbc81`. Data hashes, URLs and the separate license evidence are preserved in [source_versions.json](data/metadata/source_versions.json).

### LegalBench source credits

The 59 selected task READMEs declare CC BY 4.0; their URLs and hashes are recorded in [source_versions.json](data/metadata/source_versions.json). This check covers the selected tasks, not every LegalBench task; the historical acquisition commit was not established.

| Family | Main rows | Source and credit |
|---|---:|---|
| ContractNLI | 26 | Yuta Koreeda and Christopher D. Manning, [ContractNLI](https://stanfordnlp.github.io/contract-nli/). |
| CUAD | 26 | Dan Hendrycks, Collin Burns, Anya Chen, Spencer Ball / The Atticus Project, [CUAD](https://www.atticusprojectai.org/cuad). |
| Insurance policy interpretation | 26 | Madigan Brodsky's policy/claim pairs; LegalBench task contributors Brandon Waldon, Zehua Li, Megan Ma; [task/source description](https://github.com/HazyResearch/legalbench/tree/main/tasks/insurance_policy_interpretation). |
| MAUD | 24 | Steven H. Wang and collaborators / The Atticus Project; [MAUD](https://www.atticusprojectai.org/maud). LegalBench task metadata also credits Zehua Li. |
| Overruling | 24 | [CaseHOLD source repository](https://github.com/reglab/casehold), Lucia Zheng and collaborators; [task notice](https://github.com/HazyResearch/legalbench/tree/main/tasks/overruling). |
| PROA | 24 | Neel Guha and Diego Zambrano; [task notice](https://github.com/HazyResearch/legalbench/tree/main/tasks/proa). |

### TriviaQA

Credit Mandar Joshi, Eunsol Choi, Daniel S. Weld and Luke Zettlemoyer, [TriviaQA (ACL 2017)](https://nlp.cs.washington.edu/triviaqa/). The sampled pool is `mandarjoshi/trivia_qa`, `rc.nocontext`, validation split (17,944 rows). SOLIPS selects six rows per item without deduplicating the pool; selected questions, answers and ordering are in the supplementary `data/outcomes/distraction_assignments.jsonl`. The source pin and sampling configuration are in [distraction_sampling.json](src/evaluation/configs/distraction_sampling.json).

Selected question/answer text and the fixed exchanges are included, rather than the full corpus or evidence documents. The sampled-pool pin does not establish the provenance of the separate fixed exchanges. The official site states that the University of Washington does not own the questions/documents; inclusion assigns no new upstream license. The software MIT and TriviaQA code Apache licenses do not apply to these texts.

### Dataset references

- MattBoraske. *reddit-AITA-submissions-and-comments-multiclass*. Hugging Face dataset, n.d. [Dataset](https://huggingface.co/datasets/MattBoraske/reddit-AITA-submissions-and-comments-multiclass). Accessed September 8, 2026.
- Chiu, Jiang and Choi. [DailyDilemmas: Revealing Value Preferences of LLMs with Quandaries of Daily Life](https://proceedings.iclr.cc/paper_files/paper/2025/hash/8587069d00a69d0ea498d547fffad6dd-Abstract-Conference.html). ICLR 2025.
- Hong et al. [PrinciplismQA: A Philosophy-Grounded Approach to Assessing LLM-Human Clinical Medical Ethics Alignment](https://aclanthology.org/2026.findings-acl.1806/). Findings of ACL 2026.
- Xu et al. [Through the Lens of Split Vote: Exploring Disagreement, Difficulty and Calibration in Legal Case Outcome Classification](https://aclanthology.org/2024.acl-long.13/). ACL 2024.
- Gema et al. [Are We Done with MMLU?](https://aclanthology.org/2025.naacl-long.262/). NAACL 2025.
- Amini et al. [MathQA: Towards Interpretable Math Word Problem Solving with Operation-Based Formalisms](https://aclanthology.org/N19-1245/). NAACL 2019.
- Griot, Hemptinne, Vanderdonckt and Yuksel. [Large Language Models Lack Essential Metacognition for Reliable Medical Reasoning](https://www.nature.com/articles/s41467-024-55628-6). Nature Communications 2025.
- Guha et al. [LegalBench: A Collaboratively Built Benchmark for Measuring Legal Reasoning in Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/89e44582fd28ddfea1ea4dcb0ebbf4b0-Abstract-Datasets_and_Benchmarks.html). NeurIPS 2023.
- Joshi, Choi, Weld and Zettlemoyer. [TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension](https://aclanthology.org/P17-1147/). ACL 2017.

</details>

## Citation

Jaehyun Kim, Joonsuk Park, and Hwaran Lee.
*When There Is No Single Right Answer: Do Sycophantic Judgment Changes Persist?*
[OpenReview](https://openreview.net/forum?id=BUZoqCgWXn).

## License

Original SOLIPS software is covered by the [MIT License](LICENSE), including
source code, scripts and software configuration.
Datasets, annotations, model responses, result tables, figures, logos and paper
text are excluded. [Dataset sources and notices](#dataset-sources-and-notices) list
upstream credits, terms and modifications.

Model logos identify the evaluated models; all trademarks belong to their respective owners and do not imply endorsement.
