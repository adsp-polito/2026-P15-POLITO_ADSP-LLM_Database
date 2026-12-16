# Dear LLM, Can You Explain my MongoDB Database?

Applied Data Science Project, Politecnico di Torino (P15).

Can a large language model look at a MongoDB database and explain how it is designed? Given the JSON schema and a sample of documents, the model has to return:

1. the collections;
2. all the fields of each collection;
3. the relationships between collections;
4. the fields that follow a data modeling pattern (Embedding, Referencing, ExtendedReference, Subset, Array, Bucket), with a score for each pattern and a short evidence.

The answers are compared with a hand-written ground truth on 12 synthetic databases: 4 easy, 4 medium, 4 hard.

> Work in progress.

Besides the experiments, the repository has a **prediction pipeline** (`src/predict.py`) that explains any MongoDB database from its exported documents, and a **demo web app** built on it, **BSONLens** (`app/streamlit_app.py`). Both use the final prompt and only predict: no ground truth, no metrics.

## Repository layout

```
POLITO_ADSP-LLM_Database.pdf   project assignment
Checkpoints/                   checkpoint presentations
config.yaml                    pipeline settings: paths, providers, models (Gemma, Haiku)
requirements.txt               Python packages for the pipeline and the app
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
  archive/                                               earlier and exploratory runs
results/
  <model>_<prompt>_<reasoning>/                          summary, per database, per run, confusion matrix, issues log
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

## Usage

The notebooks are written for Google Colab. Full instructions will be added when the project is complete.

`evaluate.py` runs on its own, using only the Python standard library:

```bash
cd src
python evaluate.py --gt-dir GT --run-dirs "Run 1" "Run 2" "Run 3" --model qwen3.5-9b --out-dir results
```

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

The results have three tabs:

- **Graph**: collections and the relationships between them; click a collection box for its patterns and references.
- **Documents**: the sample documents of each collection, with every field that has a pattern highlighted. Click a field for the score of each pattern and the model's explanation, and follow a reference to the collection it points to.
- **Prediction info**: time, tokens, cost, settings and the raw model output.

## Next steps

- Few-shot prompt with examples built outside the 12 test databases.
- Deploy the demo app on Streamlit Community Cloud.
