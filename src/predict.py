"""
predict.py

Prediction pipeline: sample documents (+ optional JSON schema) -> prompt -> LLM -> validated
prediction -> normalization (normalize.py) -> output files. No evaluation here (see evaluate.py).

    input       one file per collection (JSON array or JSONL, e.g. from mongoexport), a folder of them,
                or one file {collection: [docs]} as in Test Cases/*/Sample Documents; N docs per collection kept
                schema optional: {collection: {"$jsonSchema": ...}} or one file per collection; inferred if missing
    prediction  same prompt layout and output schema as Notebooks/Inference.ipynb
    output      <output_dir>/<model>_<prompt>_<reasoning>/Run k/
                    <db>_<model_tag>.json             raw prediction (same format as predictions/, evaluate.py reads it)
                    <db>_<model_tag>_normalized.json  canonical view: one label per field, issues log
                <output_dir>/<model>_<prompt>_<reasoning>/token_usage.csv, prompt_used.txt

Usage:
    python src/predict.py --docs my_sample_documents.json [--schema my_json_schema.json] [--name mydb]
    python src/predict.py --docs users.json orders.json products.json --name shop   # one file per collection
    python src/predict.py --docs exported_db/                 # a folder: every .json/.jsonl/.bson inside
    python src/predict.py --db hard10                     # one of the 12 test databases
    python src/predict.py --db all --model haiku --runs 1 2 3
    python src/predict.py --db hard10 --replay "predictions/gemma_final_medium/Run 1/hard10_gemma-4-31b-it.json"

From Python (e.g. the Streamlit demo):
    from predict import Pipeline
    pipe = Pipeline("config.yaml")
    result = pipe.predict(samples, schema=None, name="mydb", model="gemma")
    result.normalized, result.raw, result.usage
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from json_repair import repair_json
from pydantic import BaseModel, ConfigDict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import CANONICAL_PATTERNS, CONFLICT, resolve_patterns, split_full_path, to_canonical  # noqa: E402
from providers import Provider, ReplayProvider, make_provider  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
LEVEL_FOLDERS = {"easy": "Simple Cases", "medium": "Medium Cases", "hard": "Hard Cases"}
TEST_DBS = [f"easy{i}" for i in range(1, 5)] + [f"medium{i}" for i in range(5, 9)] + [f"hard{i}" for i in range(9, 13)]


# --------------------------------------------------------------------------
# 1. Output schema (as in Notebooks/Inference.ipynb)
# --------------------------------------------------------------------------

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")   # additionalProperties: false, needed by strict mode

class PatternScores(Strict):
    Embedding: float
    Referencing: float
    ExtendedReference: float
    Subset: float
    Array: float
    Bucket: float

class CollectionFields(Strict):
    collection: str
    fields: list[str]

class Relationship(Strict):
    from_field: str
    to_collection: str

class PatternPrediction(Strict):
    field: str
    evidence: str
    scores: PatternScores

class Output(Strict):
    collections: list[str]
    fields: list[CollectionFields]
    relationships: list[Relationship]
    patterns: list[PatternPrediction]

RESPONSE_FORMAT = {"type": "json_schema",
                   "json_schema": {"name": "mongodb_analysis", "strict": True, "schema": Output.model_json_schema()}}


# --------------------------------------------------------------------------
# 2. Input: documents and schema
# --------------------------------------------------------------------------

JSON_EXT = (".json", ".jsonl", ".ndjson")
DOC_EXT = JSON_EXT + (".bson",)                      # .bson = mongodump output, converted to Extended JSON


def parse_bson_bytes(data: bytes) -> list:
    """mongodump .bson file -> list of documents in relaxed Extended JSON (what the model sees as text)."""
    try:
        from bson import decode_all, json_util          # ships with pymongo
    except ImportError as e:                            # pragma: no cover
        raise ImportError("reading .bson files needs pymongo: pip install pymongo") from e
    return json.loads(json_util.dumps(decode_all(data), json_options=json_util.RELAXED_JSON_OPTIONS))


def _is_dump_metadata(name: str) -> bool:
    """mongodump writes <collection>.metadata.json next to each .bson: indexes and options, not documents."""
    return name.lower().endswith(".metadata.json")


def parse_json_text(text: str):
    text = text.lstrip("\ufeff")
    try:
        return json.loads(text)
    except json.JSONDecodeError:                      # JSONL / mongoexport without --jsonArray
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def read_json(path: str | Path):
    return parse_json_text(Path(path).read_text(encoding="utf-8-sig"))


def collection_name(filename: str) -> str:
    """'users.json' -> 'users', 'users_schema.json' -> 'users', 'hard10_sample_documents.json' -> 'hard10'."""
    stem = Path(filename).stem
    for suffix in ("_sample_documents", "_documents", "_samples", "_json_schema", "_schema"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def as_samples(obj, name: str) -> dict[str, list]:
    """{collection: [docs]} as in the dataset, or a plain list of docs (one collection named `name`)."""
    if isinstance(obj, list):
        return {name: obj}
    if isinstance(obj, dict) and obj and all(isinstance(v, list) for v in obj.values()):
        return obj
    if isinstance(obj, dict) and obj:
        return {name: [obj]}                                        # a single document
    raise ValueError(f"{name}: expected {{collection: [docs]}} or a list of documents")


def _as_schema(obj, name: str) -> dict | None:
    """{collection: {"$jsonSchema": ...}} or the $jsonSchema of one collection (named `name`); None if not a schema."""
    if isinstance(obj, dict) and "$jsonSchema" in obj:
        return {name: obj}
    if isinstance(obj, dict) and obj and all(isinstance(v, dict) and "$jsonSchema" in v for v in obj.values()):
        return obj
    return None


def _expand(items) -> list[tuple[str, object]]:
    """Paths (files or folders) or (filename, bytes) pairs -> [(filename, parsed JSON)].
    .bson files (mongodump) are decoded to Extended JSON; mongodump's .metadata.json files are skipped."""
    def parse(name: str, data: bytes):
        if name.lower().endswith(".bson"):
            return parse_bson_bytes(data)
        return parse_json_text(data.decode("utf-8-sig"))

    out = []
    for it in items or []:
        if isinstance(it, tuple):                                   # upload: (filename, bytes)
            if not _is_dump_metadata(it[0]):
                out.append((it[0], parse(it[0], it[1])))
            continue
        p = Path(it)
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in DOC_EXT) if p.is_dir() else [p]
        out += [(f.name, parse(f.name, f.read_bytes())) for f in files if not _is_dump_metadata(f.name)]
    return out


def relax_ejson(v):
    """Canonical Extended JSON (mongoexport default) -> relaxed form, as in the test databases:
    {"$numberInt": "7"} -> 7, {"$numberDouble": "1.5"} -> 1.5, {"$date": {"$numberLong": "..."}} -> {"$date": "ISO"}.
    Without this the model sees numbers as nested objects and labels them Embedding. $oid and $date are kept."""
    if isinstance(v, list):
        return [relax_ejson(x) for x in v]
    if not isinstance(v, dict):
        return v
    if len(v) == 1:
        (k, x), = v.items()
        if k in ("$numberInt", "$numberLong"):
            return int(x)
        if k in ("$numberDouble", "$numberDecimal"):
            try:
                return float(x)
            except ValueError:
                return x                                   # "NaN", "Infinity" kept as strings
        if k == "$date" and isinstance(x, dict) and "$numberLong" in x:
            ms = int(x["$numberLong"])
            iso = (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=ms)).isoformat().replace("+00:00", "Z")
            return {"$date": iso}
        if k in ("$binary", "$uuid"):
            return "<binary>"                              # content is meaningless for the model
        if k == "$timestamp" and isinstance(x, dict):
            return x.get("t", 0)
        if k in ("$regularExpression", "$regex"):
            return f"/{x.get('pattern', '') if isinstance(x, dict) else x}/"
        if k in ("$symbol", "$code"):
            return str(x)
        if k in ("$minKey", "$maxKey", "$undefined"):
            return None
    if "$regex" in v and "$options" in v:                  # legacy regex form
        return f"/{v['$regex']}/{v['$options']}"
    if "$code" in v and "$scope" in v:
        return str(v["$code"])
    return {k: relax_ejson(x) for k, x in v.items()}


def cap_arrays(v, max_items: int):
    """Keep at most `max_items` elements of every array (recursively): a Bucket document with thousands of
    measurements would make the prompt explode. A few elements are enough to see the structure."""
    if isinstance(v, list):
        return [cap_arrays(x, max_items) for x in v[:max_items]]
    if isinstance(v, dict):
        return {k: cap_arrays(x, max_items) for k, x in v.items()}
    return v


def load_inputs(docs, schemas=None, sample_size: int | None = None, max_array_items: int | None = None,
                seed: int = 0) -> tuple[dict, dict | None, list[str]]:
    """Build the pipeline input from files.

    docs     files or folders: one file per collection (list of docs, JSON array or JSONL, as from
             mongoexport; collection = file name) and/or files {collection: [docs]}. A schema file found
             among them (e.g. in a folder) is recognized and used as schema.
    schemas  optional: one file {collection: {"$jsonSchema": ...}} or one file per collection.
    sample_size  for per-collection files: keep at most N documents, chosen at random (fixed seed, original
             order kept). A {collection: [docs]} file is taken as an already prepared sample and kept whole.
    max_array_items  for per-collection files: arrays inside documents cut to N elements (None = no cut).
    Returns (samples, schema or None, notes).
    """
    samples: dict[str, list] = {}
    schema: dict = {}
    notes: list[str] = []
    exported: set[str] = set()          # collections from per-collection files: sampled; a {collection: [docs]} file is kept as is
    for fname, obj in _expand(docs):
        sch = _as_schema(obj, collection_name(fname))
        if sch is not None:
            schema.update(sch)
            notes.append(f"{fname}: read as JSON schema")
            continue
        prepared = isinstance(obj, dict) and all(isinstance(v, list) for v in obj.values())
        for coll, d in as_samples(obj, collection_name(fname)).items():
            if coll in samples:
                notes.append(f"collection '{coll}' given twice: documents merged")
            samples.setdefault(coll, []).extend(relax_ejson(d))
            if not prepared:
                exported.add(coll)
    for fname, obj in _expand(schemas):
        sch = _as_schema(obj, collection_name(fname))
        if sch is None:
            raise ValueError(f"{fname}: not a JSON schema ({{collection: {{\"$jsonSchema\": ...}}}})")
        schema.update(sch)
    if not samples:
        raise ValueError("no documents found")
    if sample_size:
        rng = random.Random(seed)
        for coll, d in samples.items():
            if coll in exported and len(d) > sample_size:
                idx = sorted(rng.sample(range(len(d)), sample_size))
                samples[coll] = [d[i] for i in idx]
                notes.append(f"{coll}: {sample_size} of {len(d)} documents sampled")
    if max_array_items:
        for coll in exported:
            capped = cap_arrays(samples[coll], max_array_items)
            if capped != samples[coll]:
                notes.append(f"{coll}: arrays longer than {max_array_items} elements cut")
            samples[coll] = capped
    return samples, (schema or None), notes


def _bson_type(v) -> str:
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "double"
    if isinstance(v, str): return "string"
    if isinstance(v, list): return "array"
    if v is None: return "null"
    if isinstance(v, dict):
        for k, t in (("$oid", "objectId"), ("$date", "date"), ("$numberDecimal", "decimal"), ("$numberLong", "long")):
            if k in v:
                return t
        return "object"
    return "string"


def _merge(values: list) -> dict:
    types = sorted({_bson_type(v) for v in values} - {"null"}) or ["null"]
    node: dict = {"bsonType": types[0] if len(types) == 1 else types}
    if "object" in types:
        objs = [v for v in values if _bson_type(v) == "object"]
        keys = list(dict.fromkeys(k for o in objs for k in o))
        node["properties"] = {k: _merge([o[k] for o in objs if k in o]) for k in keys}
        node["required"] = [k for k in keys if all(k in o for o in objs)]
    if "array" in types:
        items = [x for v in values if isinstance(v, list) for x in v]
        if items:
            node["items"] = _merge(items)
    return node


def infer_schema(samples: dict[str, list]) -> dict:
    """Minimal $jsonSchema per collection, from the sample documents (used when no schema is given)."""
    return {c: {"$jsonSchema": _merge(docs) if docs else {"bsonType": "object"}} for c, docs in samples.items()}


def build_prompt(instructions: str, schema: dict, samples: dict) -> str:
    return f"""{instructions}

JSON schema:
{json.dumps(schema)}

Sample documents:
{json.dumps(samples)}"""


# --------------------------------------------------------------------------
# 3. Parsing the model answer
# --------------------------------------------------------------------------

def parse_output(text: str, truncated: bool) -> tuple[dict, list[str]]:
    """Validate the JSON. If cut by max_tokens: repair it and keep only complete pattern entries.
    Raises ValueError if the answer is not valid against the output schema."""
    warnings = []
    if truncated:
        data = json.loads(repair_json(text)) if text.strip() else {}
        data["patterns"] = [p for p in data.get("patterns", [])
                            if isinstance(p, dict) and {"field", "evidence", "scores"} <= set(p)
                            and isinstance(p["scores"], dict) and set(CANONICAL_PATTERNS) <= set(p["scores"])]
        for k in ("collections", "fields", "relationships"):
            data.setdefault(k, [])
        text = json.dumps(data)
        warnings.append("output truncated by max_tokens: JSON repaired, only complete entries kept")
    else:
        data = json.loads(text)
        data.pop("truncated", None)                    # saved predictions carry this flag (replay)
        text = json.dumps(data)
    try:
        out = Output.model_validate_json(text).model_dump()
    except Exception as e:
        raise ValueError(f"answer not valid against the output schema: {str(e)[:300]}") from e
    out["truncated"] = truncated
    return out, warnings


# --------------------------------------------------------------------------
# 4. Normalization: canonical view for the user (normalize.py)
# --------------------------------------------------------------------------

def normalize_prediction(raw: dict, threshold: float, mode: str = "normalized") -> dict:
    """One label per field, as in the evaluation: scores renormalized to 1, argmax, threshold.
    Entries below the threshold are listed apart; different labels on one field give 'Conflict'."""
    c = to_canonical(raw, mode)
    labels = resolve_patterns(c, threshold)
    evidence: dict = {}
    for p in raw.get("patterns", []):
        evidence.setdefault(split_full_path(p["field"], mode), []).append(p.get("evidence", ""))

    patterns, below = [], []
    for key in sorted(c.patterns):
        coll, path = key
        entries = c.patterns[key]
        best = max(entries, key=lambda e: e.p_max)
        row = {"collection": coll, "field": path,
               "pattern": labels.get(key), "confidence": round(best.p_max, 4),
               "scores": {k: round(v, 4) for k, v in (best.scores or {}).items()},
               "evidence": " | ".join(evidence.get(key, []))}
        if key in labels:
            if labels[key] == CONFLICT:
                row["candidates"] = sorted({e.label for e in entries if e.p_max >= threshold})
            patterns.append(row)
        else:
            row["pattern"] = best.label
            below.append(row)

    fields: dict[str, list[str]] = {}
    for coll, path in sorted(c.fields):
        fields.setdefault(coll, []).append(path)
    return {
        "collections": sorted(c.collections),
        "fields": fields,
        "relationships": [{"collection": a, "field": b, "to_collection": t} for a, b, t in sorted(c.relationships)],
        "patterns": patterns,
        "below_threshold": below,
        "threshold": threshold,
        "normalize_mode": mode,
        "issues": c.issues,
    }


# --------------------------------------------------------------------------
# 5. Pipeline
# --------------------------------------------------------------------------

@dataclass
class Prediction:
    name: str
    raw: dict                       # validated model output (+ "truncated")
    normalized: dict
    usage: dict                     # input_tokens, output_tokens, cost_usd, finish, seconds
    warnings: list[str] = field(default_factory=list)
    raw_text: str = ""


class Pipeline:
    def __init__(self, config: str | Path | dict = REPO_ROOT / "config.yaml", log=print):
        if isinstance(config, dict):
            self.cfg = config
        else:
            self.cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        self.log = log
        self._providers: dict[str, Provider] = {}

    # ---- config helpers
    def path(self, key: str) -> Path:
        p = Path(self.cfg["paths"][key])
        return p if p.is_absolute() else REPO_ROOT / p

    def default(self, key: str):
        return self.cfg["defaults"][key]

    def model(self, name: str) -> dict:
        if name not in self.cfg["models"]:
            raise KeyError(f"model '{name}' not in config; available: {list(self.cfg['models'])}")
        return self.cfg["models"][name]

    def instructions(self, prompt: str) -> str:
        file = self.cfg["prompts"].get(prompt, prompt)       # short name or file name
        return (self.path("prompts_dir") / file).read_text(encoding="utf-8").strip()

    def provider(self, name: str, api_key: str | None = None) -> Provider:
        if api_key or name not in self._providers:
            self._providers[name] = make_provider(self.cfg, name, api_key, log=self.log)
        return self._providers[name]

    def run_name(self, model: str, prompt: str, reasoning: str | None) -> str:
        return f"{model}_{prompt}_{'off' if reasoning in (None, 'none') else reasoning}"

    # ---- one prediction, in memory
    def predict(self, samples: dict, schema: dict | None = None, *, name: str = "database",
                model: str | None = None, prompt: str | None = None, reasoning: str | None = None,
                seed: int | None = 1, max_tokens: int | None = None, api_key: str | None = None,
                provider: Provider | None = None) -> Prediction:
        model = model or self.default("model")
        prompt = prompt or self.default("prompt")
        m = self.model(model)
        reasoning = reasoning or m.get("reasoning")
        warnings = []
        missing = [c for c in samples if c not in (schema or {})]
        if missing:
            schema = {**(schema or {}), **infer_schema({c: samples[c] for c in missing})}
            warnings.append(f"no JSON schema for {', '.join(missing)}: inferred from the sample documents")
        schema = {c: schema[c] for c in samples}           # same collections and order as the documents

        text = build_prompt(self.instructions(prompt), schema, samples)
        prov = provider or self.provider(m["provider"], api_key)
        comp = prov.complete(text, m, response_format=RESPONSE_FORMAT,
                             max_tokens=max_tokens or self.default("max_tokens"),
                             reasoning=reasoning, seed=seed)
        usage = {"input_tokens": comp.input_tokens, "output_tokens": comp.output_tokens,
                 "cost_usd": comp.cost_usd, "finish": comp.finish_reason, "seconds": round(comp.seconds, 1)}
        raw, w = parse_output(comp.text, comp.finish_reason == "length")
        warnings += w
        norm = normalize_prediction(raw, self.default("threshold"), self.default("normalize_mode"))
        norm = {"database": name, "model": m["slug"], "prompt": prompt, "reasoning": reasoning, **norm}
        return Prediction(name, raw, norm, usage, warnings, comp.text)

    # ---- one prediction, saved to disk (CLI)
    def predict_to_files(self, samples, schema, *, name, model=None, prompt=None, reasoning=None,
                         run=1, overwrite=False, output_dir=None, provider=None) -> Prediction | None:
        model = model or self.default("model")
        prompt = prompt or self.default("prompt")
        m = self.model(model)
        reasoning = reasoning or m.get("reasoning")
        tag = m["slug"].split("/")[-1].replace(":", "-")
        run_dir = Path(output_dir or self.path("output_dir")) / self.run_name(model, prompt, reasoning)
        out_dir = run_dir / f"Run {run}"
        stem = out_dir / f"{name}_{tag}"
        raw_path = out_dir / f"{name}_{tag}.json"          # not with_suffix: tags like claude-haiku-5.5 contain a dot
        if raw_path.exists() and not overwrite:
            self.log(f"{name} Run {run}: already done, skipped (--overwrite to redo)")
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        instr = self.instructions(prompt)
        used = run_dir / "prompt_used.txt"
        if used.exists() and used.read_text(encoding="utf-8").strip() != instr:
            raise SystemExit(f"{used} differs from the prompt '{prompt}': use a new output folder")
        used.write_text(instr, encoding="utf-8")

        try:
            res = self.predict(samples, schema, name=name, model=model, prompt=prompt,
                               reasoning=reasoning, seed=run, provider=provider)
        except ValueError as e:                       # invalid answer: nothing saved as prediction
            self.log(f"{name} Run {run}: {e}")
            return None
        u = res.usage
        self.log(f"{name} Run {run}: input={u['input_tokens']}, output={u['output_tokens']}, "
                 f"stop={u['finish']}, {u['seconds']:.0f} s, {len(res.raw['patterns'])} patterns")
        for w in res.warnings:
            self.log(f"  {w}")

        _log_usage(run_dir / "token_usage.csv", name, run, u)
        if res.raw["truncated"]:
            (out_dir / f"{name}_{tag}_RAW.txt").write_text(res.raw_text, encoding="utf-8")
        _write_json(raw_path, res.raw)
        _write_json(out_dir / f"{name}_{tag}_normalized.json", res.normalized)
        return res

    # ---- test databases
    def load_test_db(self, db: str) -> tuple[dict, dict]:
        level = db.rstrip("0123456789")
        base = self.path("test_cases_dir") / LEVEL_FOLDERS[level]
        samples = read_json(base / "Sample Documents" / f"{db}_sample_documents.json")
        schema = read_json(base / "JSON Schema" / f"{db}_json_schema.json")
        return samples, schema


def _write_json(path: Path, obj) -> None:
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)                                  # never leaves a half-written file


def _log_usage(path: Path, name: str, run: int, u: dict) -> None:
    new = not path.exists()
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("db,run,input_tokens,output_tokens,cost_usd,finish,seconds\n")
        val = lambda x: "" if x is None else x
        f.write(f"{name},{run},{val(u['input_tokens'])},{val(u['output_tokens'])},"
                f"{val(u['cost_usd'])},{val(u['finish'])},{u['seconds']:.0f}\n")


# --------------------------------------------------------------------------
# 6. CLI
# --------------------------------------------------------------------------

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="MongoDB design prediction with an LLM (no evaluation).")
    ap.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--docs", nargs="+", help="documents: files and/or folders, one file per collection "
                     "(JSON array or JSONL, collection = file name) or one file {collection: [docs]}")
    src.add_argument("--db", nargs="+", help="test database(s), e.g. hard10, or 'all'")
    ap.add_argument("--schema", nargs="+", help="JSON schema: one file for all collections or one per collection "
                    "(optional, inferred if missing; only with --docs)")
    ap.add_argument("--sample-size", type=int, help="documents per collection sent to the model (only with --docs; "
                    "default from config, 0 = all)")
    ap.add_argument("--name", help="database name for the output files (default: docs file name)")
    ap.add_argument("--model", help="model key in config.yaml")
    ap.add_argument("--prompt", help="prompt key in config.yaml (default: final)")
    ap.add_argument("--reasoning", help="none | minimal | low | medium | high (default: the model's)")
    ap.add_argument("--runs", nargs="+", type=int, help="run ids, run k uses seed k")
    ap.add_argument("--output-dir")
    ap.add_argument("--overwrite", action="store_true", help="redo predictions that already exist")
    ap.add_argument("--replay", help="use a saved prediction instead of calling the model (test)")
    a = ap.parse_args(argv)

    pipe = Pipeline(a.config)
    runs = a.runs or pipe.default("runs")
    provider = ReplayProvider(a.replay) if a.replay else None

    if a.docs:
        n = pipe.default("sample_size") if a.sample_size is None else a.sample_size
        samples, schema, notes = load_inputs(a.docs, a.schema, sample_size=n or None,
                                             max_array_items=pipe.cfg["defaults"].get("max_array_items"))
        for note in notes:
            print(note)
        first = Path(a.docs[0])
        name = a.name or (first.name if first.is_dir() else
                          collection_name(first.name) if len(a.docs) == 1 else first.resolve().parent.name)
        jobs = [(name, samples, schema)]
    else:
        dbs = TEST_DBS if a.db == ["all"] else a.db
        jobs = [(db, *pipe.load_test_db(db)) for db in dbs]

    for run in runs:
        for name, samples, schema in jobs:
            res = pipe.predict_to_files(samples, schema, name=name, model=a.model, prompt=a.prompt,
                                        reasoning=a.reasoning, run=run, overwrite=a.overwrite,
                                        output_dir=a.output_dir, provider=provider)
            if res is not None and not a.replay and len(jobs) * len(runs) > 1:
                time.sleep(pipe.default("sleep_s"))


if __name__ == "__main__":
    main()
