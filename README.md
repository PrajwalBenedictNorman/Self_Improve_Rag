# Self-Improving RAG Pipeline

A production-grade Python system that autonomously evaluates and optimizes its own retrieval configuration using **RAGAS** metrics. Built with LlamaIndex, Pinecone, Google Gemini, and pydantic.

## Features

- **3 chunking strategies**: fixed sliding window, semantic, sentence-window
- **2 embedding configs**: standard 768-d and reduced 256-d `gemini-embedding-2`
- **3 query rewrite variants**: passthrough, single-step expansion, multi-query decomposition
- **18-config grid search** with weighted RAGAS composite scoring
- **Self-optimization loop** with persisted best config and reoptimization triggers
- **Idempotent ingestion** with per-namespace Pinecone indexes
- **Cost-aware CLI** with `--sample-size` for dev runs

## Architecture

```
sample_docs ──▶ ingestion (chunk + embed) ──▶ Pinecone (namespace per chunk×embed)
                                                    │
eval QA set ──▶ RAGAS runner ◀──────────────────────┤
                    │                               │
                    ▼                               ▼
              self_optimizer              retrieval + Gemini Flash
                    │
                    ▼
         .state/best_config.json + metrics.db
```

## Quick Start

### 1. Environment (Conda — recommended)

```bash
conda env create -f environment.yml
conda activate self-improving-rag
cp .env.example .env
# Edit .env with GOOGLE_API_KEY and PINECONE_API_KEY
```

To update an existing env after dependency changes:

```bash
conda activate self-improving-rag
pip install -r requirements.txt
```

### Alternative: venv

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Ingest sample documents

```bash
python cli.py ingest --path data/sample_docs/
```

### 3. Run optimization (use `--sample-size` in dev to limit API cost)

```bash
python cli.py optimize --sample-size 4 --force
```

### 4. Query with the best config

```bash
python cli.py query "What chunking strategies does this system support?"
```

### 5. View the comparison report

```bash
python cli.py report
```

### 6. Before/after comparison between two configs

```bash
python cli.py compare \
  --chunk-a fixed_sliding --rewrite-a passthrough \
  --chunk-b semantic --rewrite-b single_expansion \
  --sample-size 3
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `ingest --path PATH` | Ingest docs into all chunk×embed namespaces |
| `optimize [--sample-size N] [--force]` | Grid search + persist best config |
| `query "..."` | Answer using current best config |
| `report [--export FILE]` | Print/export latest optimization table |
| `compare` | Quick RAGAS comparison of two configs |

## Configuration Grid

| Dimension | Options |
|-----------|---------|
| Chunking | `fixed_sliding`, `semantic`, `sentence_window` |
| Embedding | `standard` (768-d), `reduced_dim` (256-d) |
| Rewrite | `passthrough`, `single_expansion`, `multi_query` |

Default RAGAS composite weights (in `config.py`):

- Faithfulness: 0.30
- Answer relevancy: 0.30
- Context precision: 0.20
- Context recall: 0.20

## Reoptimization Triggers

The system re-optimizes when:

1. `--force` is passed to `optimize`
2. New documents were ingested since the last run
3. 7+ days since last optimization (configurable)
4. No best config exists yet

## Example Optimization Report

```
Config                                          | Faith | AnsRel | CtxPrec | CtxRec | Composite | Best
----------------------------------------------------------------------------------------------------
chunk=semantic | embed=standard | rewrite=single_expansion | 0.842 | 0.791 | 0.734 | 0.688 | 0.776 | Y
chunk=fixed_sliding | embed=standard | rewrite=passthrough   | 0.801 | 0.752 | 0.701 | 0.645 | 0.731 | N
...

Estimated API calls this run: 432
Selected best config: chunk=semantic | embed=standard | rewrite=single_expansion
Best composite score: 0.776
```

## Project Layout

```
├── config.py                 # Central config + pydantic models
├── pipeline.py               # Main orchestrator
├── cli.py                    # CLI entrypoint
├── ingestion/
│   ├── chunkers.py           # 3 chunking strategies
│   └── embedder.py           # text-embedding-004 wrappers
├── retrieval/
│   ├── query_rewriter.py     # 3 rewrite variants
│   └── retriever.py          # Pinecone + LlamaIndex retriever
├── evaluation/
│   ├── eval_dataset.py       # QA set generation/loading
│   ├── ragas_runner.py       # RAGAS + Gemini judge
│   └── metrics_store.py      # SQLite results persistence
├── optimizer/
│   └── self_optimizer.py     # Closed-loop optimizer
├── data/sample_docs/         # Sample corpus
└── tests/test_pipeline.py    # Unit tests
```

## Testing

```bash
pytest tests/ -v
```

## State Files (`.state/`)

| File | Purpose |
|------|---------|
| `best_config.json` | Active pipeline configuration |
| `metrics.db` | Historical optimization results |
| `eval_dataset.json` | Generated QA evaluation set |
| `ingestion_manifest.json` | Document fingerprints for idempotent ingest |

## Requirements

- Python 3.11+
- Google API key (Gemini 1.5 Flash + text-embedding-004)
- Pinecone API key (index auto-created on first run)

## License

MIT
