# Dear LLM, Can You Explain my MongoDB Database?

Applied Data Science Project, Politecnico di Torino (P15).

Can a large language model look at a MongoDB database and explain how it is designed? Given the JSON schema and a sample of documents, the model has to return:

1. the collections;
2. all the fields of each collection;
3. the relationships between collections;
4. the fields that follow a data modeling pattern (Embedding, Referencing, ExtendedReference, Subset, Array, Bucket), with a score for each pattern and a short evidence.

The answers are compared with a hand-written ground truth on 12 synthetic databases: 4 easy, 4 medium, 4 hard.

Besides the experiments, the repository has a **prediction pipeline** (`src/predict.py`) that explains any MongoDB database from its exported documents, and a **demo web app** built on it, **BSONLens** (`app/streamlit_app.py`). Both use the final prompt and only predict: no ground truth, no metrics.

## Repository layout

```
POLITO_ADSP-LLM_Database.pdf   project assignment
Checkpoints/                   presentations of checkpoints 1, 2 and 3
config.yaml                    pipeline settings: paths, providers, models (Gemma, Haiku)
requirements.txt               Python packages for the pipeline, the app and the notebooks
app/
  streamlit_app.py       demo web app (BSONLens)
  doc_viewer.py          interactive sample-document viewer (Streamlit custom component)
  graph_clicks.py        makes the collection boxes of the graph clickable (Streamlit custom component)
  assets/                logo and icon
  examples/              saved predictions shown when no API key is given (hard10, sample_mflix)
.streamlit/config.toml         app theme
Real_DB/sample_mflix/          a real database (MongoDB Atlas sample), one file per collection
src/
  predict.py             prediction pipeline: input loading, prompt, model call, normalization (CLI and Python)
  providers.py           model providers: OpenRouter or any OpenAI-compatible API, plus replay of a saved output
  normalize.py           reads a ground truth or a model output and makes them comparable (format only)
  evaluate.py            computes the metrics and writes the result tables
  bootstrap_analysis.py  bootstrap confidence intervals over the 12 databases
Notebooks/
  Inference.ipynb   runs one model on the 12 databases through OpenRouter
  Evaluation.ipynb  runs evaluate.py on a set of predictions and shows the results
  cost_and_time_analysis.ipynb        tokens, cost and time of each experiment
  Confidence_threshold_analysis.ipynb how the metrics change with the confidence threshold
prompts/
  zero_shot_base.txt                      instructions only
  zero_shot_definitions_intermediate.txt  instructions plus the definition of each pattern
  zero_shot_definitions_final.txt         definitions plus hints on the cases most often confused (used by the pipeline)
Test Cases/
  {Simple,Medium,Hard} Cases/
    JSON Schema/          <db>_json_schema.json        input given to the model
    Sample Documents/     <db>_sample_documents.json   input given to the model
    Ground Truth/         <db>_GT.json                 expected answer
    ...                   dataset descriptions and the prompts used to generate the databases
predictions/
  <model>_<prompt>_<reasoning>/Run k/<db>_<model>.json   model outputs, 3 runs per experiment (e.g. gemma_final_medium)
  <model>_<prompt>_<reasoning>/token_usage.csv           tokens, cost, stop reason and seconds of each call
  <model>_<prompt>_<reasoning>/prompt_used.txt           copy of the prompt sent to the model
  archive/                                               earlier and exploratory runs
results/
  <model>_<prompt>_<reasoning>/                          summary, per database, per run, confusion matrix, issues log
  bootstrap_results.json                                 output of bootstrap_analysis.py
outputs/                       pipeline outputs (not committed)
```

The 12 databases are synthetic: easy1 to easy4, medium5 to medium8, hard9 to hard12, each on a different domain.

## Experiment pipeline

```
prompt (.txt) + model ──► Inference.ipynb ──► predictions/<model>_<prompt>_<reasoning>/Run k/*.json
                                                        │
ground truth (*_GT.json) ───────────────────────────────┤
                                                        ▼
                                     Evaluation.ipynb (normalize.py + evaluate.py)
                                                        │
                                                        ▼
                                     results/<model>_<prompt>_<reasoning>/*.csv
```

**Inference.** For each database the notebook builds the prompt (instructions, then the JSON schema, then the sample documents), calls the model through OpenRouter with the output format enforced as a JSON schema, and saves one JSON file per database and run. Each experiment uses 3 runs. Files already present are skipped, so an interrupted run can be resumed. Some models refuse some settings; Claude Opus, for example, accepts neither temperature nor seed and cannot turn off reasoning. Cell 2 has a switch for each of these cases.

**Normalization.** `normalize.py` changes how an answer is written, never what the model answered: lower case, array notation removed (`items[]` becomes `items`), a collection name repeated in front of its own field removed, pattern names compared without case or underscores. Scores are rescaled to sum to 1, and a field counts as predicted only if its best pattern reaches 0.51.

**Metrics.** Computed by pooling: TP, FP and FN are summed over databases and runs, then each metric is computed once.

| Metric | What it measures |
| --- | --- |
| Fields F1 | fields found |
| Relationships F1 | relationships found |
| Detection F1 | fields that have a pattern, found regardless of the label |
| Classification accuracy | right pattern, among the fields found |
| End-to-end F1 | pairs (field, pattern) both right: the main score |

## Models and experiments

Four models, all called through OpenRouter:

| Short name | OpenRouter slug | Tag in file names |
| --- | --- | --- |
| `qwen` | `qwen/qwen3.5-9b` | `qwen3.5-9b` |
| `gemma` | `google/gemma-4-31b-it` | `gemma-4-31b-it` |
| `haiku` | `anthropic/claude-haiku-5.5` | `claude-haiku-5.5` |
| `opus` | `anthropic/claude-opus-5.5` | `claude-opus-5.5` |

Three zero-shot prompts, each adding one thing to the previous one:

| Prompt | File | Content |
| --- | --- | --- |
| base | `prompts/zero_shot_base.txt` | instructions only |
| intermediate | `prompts/zero_shot_definitions_intermediate.txt` | instructions plus the definition of each pattern |
| final | `prompts/zero_shot_definitions_final.txt` | definitions plus hints on the cases most often confused |

An experiment is one model, one prompt and one reasoning level, run 3 times on the 12 databases. Its name is `<model>_<prompt>_<reasoning>`, where the reasoning level is the effort sent to OpenRouter (`off` means no reasoning). The 19 experiments in the repository are:

| Model | base | intermediate | final |
| --- | --- | --- | --- |
| Qwen | off | off | off |
| Gemma | off, medium | off, medium | off, medium |
| Haiku | off, medium | off, medium | off, medium |
| Opus | low | low | low, medium |

For each experiment, `predictions/<experiment>/` holds the model outputs, and `results/<experiment>/` the files written by `evaluate.py`:

- `summary_<tag>.csv`: the metrics per level (easy, medium, hard) and global, pooled over databases and runs;
- `per_db_<tag>.csv`: the metrics of each database, pooled over its 3 runs;
- `per_run_<tag>.csv`: one row per database and run, with `parse_ok` marking the outputs that could not be read;
- `confusion_normalized_<tag>.csv`: ground-truth pattern against predicted pattern;
- `issues_<tag>.json`: what `normalize.py` had to fix in the model outputs.

Each experiment has the same folder name in `predictions/` and in `results/`. To regenerate the results from the predictions, see [Usage](#usage). Two more notebooks work on these folders: `cost_and_time_analysis.ipynb` (average cost and time of one call for the final-prompt experiments) and `Confidence_threshold_analysis.ipynb` (how the metrics change with a confidence threshold above 0.51).

## Usage

Everything runs from a clone of the repository, with no path to edit: scripts and notebooks find the repository from their own position.

```bash
git clone https://github.com/adsp-polito/2026-P15-POLITO_ADSP-LLM_Database.git
cd 2026-P15-POLITO_ADSP-LLM_Database
pip install -r requirements.txt
```

The notebooks run in Jupyter or VS Code, opened from inside the clone, or in Google Colab, where the first code cell clones the repository into `/content/repo` (the `main` branch). Google Drive is not needed. On Colab, new files are lost when the runtime ends, so download them before closing it.

### Reproduce the results

No API key is needed: the model outputs are in `predictions/`.

| What | How |
| --- | --- |
| Metrics of one experiment | `Notebooks/Evaluation.ipynb`: set `EXPERIMENT` in section 2, for example `"gemma_final_medium"`, and run all the cells. It rewrites `results/<experiment>/` |
| Confidence intervals and paired differences | `python src/bootstrap_analysis.py`: rewrites `results/bootstrap_results.json` and prints the paired differences (10,000 resamples of the 12 databases, seed 0) |
| Cost and time per call | `Notebooks/cost_and_time_analysis.ipynb` |
| Effect of the confidence threshold | `Notebooks/Confidence_threshold_analysis.ipynb`; section 4 also checks all the experiments against `results/` |

`evaluate.py` also runs on its own, using only the Python standard library. From the repository root, in a Bash shell:

```bash
mkdir -p outputs/GT && cp "Test Cases"/*/"Ground Truth"/*_GT.json outputs/GT/
python src/evaluate.py --gt-dir outputs/GT --run-dirs "predictions/opus_final_medium/Run 1" "predictions/opus_final_medium/Run 2" "predictions/opus_final_medium/Run 3" --model claude-opus-5.5 --out-dir outputs/opus_final_medium
```

A prediction file that is missing is skipped with a warning; one that cannot be read counts as an empty prediction.

### Run new experiments

`Notebooks/Inference.ipynb` runs one experiment: one model and one prompt on the 12 databases. It calls OpenRouter, so it has a cost.

1. Cell 1 installs the client, finds the repository and reads the key from the environment variable `OPENROUTER_API_KEY` or, on Colab, from the secret with the same name (with notebook access enabled). If neither exists, it asks for the key. Never write the key in a notebook.
2. Cell 2 is the only one to edit between experiments:
   - `PROMPT_NAME`: the prompt file in `prompts/`, without `.txt`;
   - `MODEL`: one of the four OpenRouter slugs above;
   - `RUNS`: `[1, 2, 3]`, run k uses seed k;
   - `REASONING`: `"none"` (written `off` in the folder name), `"low"` or `"medium"`. Models that always reason reject `"none"`;
   - `SEND_SEED`, `SEND_TEMPERATURE`, `SEND_SAMPLING`: set them to `False` for models whose providers do not accept these parameters (the Anthropic models, for example).

   The cell prints the experiment name, to use as `EXPERIMENT` in the evaluation notebook. It stops if the folder already holds a `prompt_used.txt` different from the chosen prompt: a changed prompt needs a new name, to be added to `PROMPT_SHORT` in the same cell.
3. Cell 3 defines the output schema and the API call; cell 4 runs a single database (hard12, run 1) as a test; cell 5 runs all databases and runs.

The outputs go to `predictions/<model>_<prompt>_<reasoning>/Run k/<db>_<tag>.json`, together with `token_usage.csv` and `prompt_used.txt`. Files that already exist are skipped, so after a stop you rerun cell 5, and the experiments already in the repository are never called again. An output cut by the token limit is repaired and marked `"truncated": true`; an output that is not valid JSON is not saved as a prediction, and its raw text is kept as `<db>_<tag>_RAW.txt`.

To produce new predictions on the test databases from the command line, `python src/predict.py --db all --model haiku --runs 1 2 3` uses the same prompt layout and output schema, with the models and prompts defined in `config.yaml` (Gemma and Haiku, final prompt); its outputs go to `outputs/`.

## Predict a database

Install the packages and set your OpenRouter key in the terminal (never in `config.yaml`):

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=sk-or-...        # PowerShell: $env:OPENROUTER_API_KEY="sk-or-..."
```

Give one exported file per collection, or a folder of them: `.bson` files from `mongodump`, or `.json` / `.jsonl` files from `mongoexport` or MongoDB Compass. The `.metadata.json` files written by `mongodump` are skipped.

```bash
python src/predict.py --docs Real_DB/sample_mflix --model gemma
```

The pipeline takes 5 random documents per collection, cuts long arrays to 20 items and turns Extended JSON (`{"$numberInt": "1"}`) into plain values. BSON files are first decoded to the same Extended JSON (with `pymongo`), since the model only reads text. The JSON schema is optional (`--schema`); without it, it is inferred from the documents. The output goes to `outputs/<model>_final_<reasoning>/Run 1/`: the raw answer, the normalized prediction and the token usage. `python src/predict.py --help` lists all the options.

**Changing provider or model.** Models and providers are set in `config.yaml`. The default provider is OpenRouter (one key for both Gemma and Haiku), but any OpenAI-compatible API works: add an entry under `providers` (base URL and the name of the environment variable holding the key; a local Ollama server is already there as a commented example), then point a model to it with `provider:` and the model name with `slug:`. A new model is a new entry under `models`, used with `--model <name>`. The provider must support JSON schema output (strict), which the pipeline relies on.

## Demo app

```bash
streamlit run app/streamlit_app.py
```

It opens at `http://localhost:8501` and needs Streamlit 1.68 or later (installed by `requirements.txt`). Without a key it shows saved predictions of two example databases; with an OpenRouter key you can analyze an example or upload your own database (`.bson`, `.json` or `.jsonl`). The app always uses OpenRouter; other providers are available only from the command line. Reasoning can be turned off only for Gemma: Haiku always reasons.

Above the results, a counter shows how many collections, fields, relationships and patterns were found, and how many fields are uncertain. Two buttons download the result:

- **JSON**: the normalized prediction (`<db>_prediction.json`);
- **Report**: a readable summary in Markdown (`<db>_report.md`), with the relationships, a table of the fields with a pattern and the model's explanation for each collection, and the uncertain fields to check by hand with their two highest scores.

The results have three tabs:

- **Graph**: collections and the relationships between them. Each box shows the number of fields and sample documents and a colored dot for each pattern; each arrow is labeled with the referencing field and its pattern (dashed for ExtendedReference and Subset). Click a collection box for its references in both directions, then **Open in Documents** to see it there.
- **Documents**: the sample documents of each collection, with every field that has a pattern highlighted. Click a field for the score of each pattern, the model's explanation and its confidence (Confirmed from 0.75, Plausible below); a second pattern is shown as an alternative when its score is at least 0.20. Fields whose best score is below the 0.51 threshold, or that the model labeled with two different patterns, are marked Uncertain. Other tools:
  - a search box finds a field in any collection and jumps to it;
  - the pattern chips hide or show the fields of each pattern;
  - arrows move between the sample documents, and nested objects can be collapsed or expanded;
  - a reference opens the collection it points to, at the referenced document when it is among the samples, and a back button returns to where you were.
- **Prediction info**: time, tokens, cost, settings, the fixes applied to the model output and the raw model output.
