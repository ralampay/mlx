# Autoencoder retrieval experiments

The `text-embedding --action benchmark-autoencoders` workflow compares original GGUF embeddings
with corpus-adapted autoencoder bottlenecks. See [ARCHITECTURE.md](../ARCHITECTURE.md) for command
boundaries and extension ownership.

Install the optional dependencies into the Python environment used to run MLX:

```bash
python -m pip install -e '.[retrieval-benchmark]'
```

Run the reusable workflow with explicit paths:

```bash
python -m mlx --mode text-embedding --action benchmark-autoencoders \
  --dataset /path/to/datasets --model /path/to/embedding-model.gguf \
  --output /path/to/results
```

Use
`--experiment-config /path/to/recipe.json` for caller-owned variants and settings.
Use a new output directory when changing settings.

## Dataset suite

`laptop-ae-v1` keeps full local `nfcorpus` and `scifact`, and downloads pinned revisions of
`zeta-alpha-ai/NanoArguAna`, `NanoFiQA2018`, `NanoSCIDOCS`, `NanoTouche2020`, `NanoQuoraRetrieval`,
`NanoDBPedia`, `NanoHotpotQA`, and `NanoMSMARCO` from Hugging Face. Preparation can also run separately:

```bash
python -m mlx --mode text-embedding --action prepare-datasets \
  --dataset-path "./datasets/retrieval" --suite laptop-ae-v1
```

Directories use `nano-arguana`, `nano-fiqa2018`, `nano-scidocs`, `nano-touche2020`, `nano-quora`,
`nano-dbpedia`, `nano-hotpotqa`, and `nano-msmarco`. Each contains `corpus.jsonl`, `queries.jsonl`,
`qrels/test.tsv`, and `source_manifest.json`. Existing NFCorpus and SciFact files are not modified.

NanoBEIR uses positive query/document pairs without graded scores. Preparation assigns score 1,
retains all IDs and text, and explicitly maps the source's `train` storage split to evaluation
qrels. It does not train on those queries or qrels. The loader preserves empty document strings and embeds them with the
document prompt. Ordinary BEIR loading remains strict. Each dataset has its own
ID namespace. Report Nano and full-dataset metrics separately.

Sources and methodology: [NanoBEIR collection](https://huggingface.co/collections/zeta-alpha-ai/nanobeir),
[BEIR](https://github.com/beir-cellar/beir).

## Protocol and options

The default workflow compares normalized embeddings with `simple`
autoencoders trained using `mse` and `mse-similarity`.
These losses use identical initialization, splits, batch order, and singleton-merging policies
for each dataset/dimension/seed. Validation objective selects the checkpoint, never retrieval
performance. Both corpus and queries are encoded with that checkpoint and L2-normalized.
There are no relevance-supervised losses or native-truncation controls.

`--prompt-format embeddinggemma` formats queries as `task: search result | query: ...`, and documents
as `title: TITLE | text: BODY` (missing titles become `none`). `--pooling auto` uses GGUF metadata;
`--context-length 2048` configures llama.cpp context and batch capacity. Long inputs use the
binding's token-prefix truncation. There is no alternate pooling retry. Model identity, resolved
pooling, context length, and runtime versions are recorded. See the
[EmbeddingGemma model card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card).

`--vector-store exact` exhaustively scores cosine similarity, sorting ties by document ID.
`--exclude-self-matches` removes a corpus ID equal to the query ID before evaluation. This is
opt-in for standalone benchmarks and enabled for the suite. Original and compressed runs use
the same ranking policy. Existing metric definitions remain unchanged, including exponential
gain for graded nDCG and the existing MAP denominator convention.

Important flags:

| Flag | Experiment default |
|---|---|
| `--suite` | `laptop-ae-v1` |
| `--download-datasets` | Off |
| `--autoencoder-model` | `simple` |
| `--losses` | `mse,mse-similarity` |
| `--bottleneck-dims` | `128,256` |
| `--seeds` | `42,43,44,45,46` |
| `--embedding-batch-size` | `1`; separate from training batch size |
| `--similarity-weight` | `1.0` |
| `--primary-metric` | `ndcg@10` |
| `--noninferiority-margin` | `0.01` absolute nDCG units |
| `--alpha` | `0.05` |
| `--resume` | Off |

The default workflow supports MSE and MSE-similarity, normalized vectors, exact search, and
nDCG@10 as its primary metric. Training runs sequentially and embedding runs once per dataset.

## Statistics and outputs

The default workflow tests non-inferiority relative to original embeddings
using the configured margin. Paired query differences are averaged over queries
and seeds within each dataset. The dataset means have equal weight in the
one-sided t-test. Holm correction applies across loss and dimension comparisons.
Secondary comparisons use a separate correction. Confidence intervals are
unadjusted. A nonsignificant result does not establish equivalence.

Read `comparison/report.md` and `comparison/statistics.json` for conclusions, `dataset_metrics.csv`
for paired dataset deltas and seed variability, `seed_metrics.csv` for compressed metrics/timings/vector
sizes, `baseline_metrics.csv` for corresponding original-vector measurements, and `paired_query_differences.csv` for auditable primary-metric differences. Per-cell
benchmark directories retain all requested metrics and rankings, and training directories retain
checkpoints and histories. Raw vector sizes exclude checkpoint and CSV storage overhead.

`experiment.json` fixes dataset/model hashes, configuration, versions, and relevant source hashes.
Stages publish atomically and record content hashes and durations. `--resume` reuses verified
complete stages and reruns interrupted stages from their beginning, including interrupted training.
Changed completed files or configuration require a new output directory. Failures stop execution,
leave a contextual `failure.json`, and cannot produce a complete-suite conclusion.
Run only one process against an experiment output directory at a time.

## Validation

```bash
python -m pytest tests/test_retrieval_experiment.py tests/test_text_embedding.py \
  tests/test_autoencoder.py tests/test_autoencoder_similarity.py

MLX_RETRIEVAL_SMOKE_MODEL=/path/to/embeddinggemma-300m-Q4_0.gguf \
  python -m pytest tests/test_retrieval_experiment.py::test_real_gguf_retrieval_smoke -q
```

The opt-in smoke test executes a tiny two-dataset experiment with the actual GGUF, both losses,
training, cached transforms, exact retrieval, and statistics. It is not scientific evidence for
the compression hypothesis.

## v2: structured models and reconstruction regularizers

Configured experiments accept a caller-owned JSON recipe. Architecture and extension
contracts are documented in [ARCHITECTURE.md](../ARCHITECTURE.md#configured-autoencoder-retrieval-experiments-v2).

```bash
python -m mlx --mode text-embedding --action benchmark-autoencoders \
  --experiment-config /path/to/recipe.json --dataset /path/to/datasets \
  --model /path/to/embedding-model.gguf --output /path/to/results --dry-run
```

Remove `--dry-run` to execute. Add `--resume` to verify and reuse completed stages.
Optional `--embedding-source` supplies a read-only directory of compatible cached
embeddings. Runtime training options override recipe defaults; variant definitions
belong in the recipe.

### Methods

| Variant | Architecture | Training objective |
|---|---|---|
| `mse` | Existing simple GELU MLP | MSE |
| `mse-similarity` | Existing simple GELU MLP | MSE plus batch sample-similarity matching; reference only |
| `spectral-mse` | Same MLP, spectral normalization on decoder linear layers | MSE |
| `least-volume` | Spectral MLP | MSE plus calibrated Least Volume |
| `covariance` | Existing simple MLP | MSE plus calibrated mean squared off-diagonal feature covariance |
| `ordered` | MLP with configured prefixes | MSE through a sampled prefix; deterministic all-prefix validation |
| `pca` | Centered, unwhitened full-SVD PCA | Fit only on training-document rows |
| `truncate` | Leading original coordinates | No fitting |

Sources: [Least Volume, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a1d20cc72a21ef971d7e49a90d8fa56f-Abstract-Conference.html),
[latent redundancy, 2024](https://doi.org/10.1016/j.patrec.2024.01.013), and
[ordered Re-Bottleneck, 2025](https://arxiv.org/abs/2507.07867).
These experiments adapt those ideas to frozen text embeddings; they are not reproductions of the
papers' retrieval results. The covariance penalty and loss calibration are explicit adaptations.
The ordered method uses reconstruction only, without Re-Bottleneck's discriminator or contrastive variant.

For a latent batch `Z` of shape `B × d`, the new penalties are:

- Least Volume: `exp(mean(log(std(Z, correction=1, dim=0) + 0.001)))`.
- Covariance: center columns, form `C = Zc.T @ Zc / (B-1)`, then average `C[i,j]**2` for `i != j`.

The total is `MSE + rho * scale * penalty`. Compute `scale = initial_MSE / initial_penalty`
once on the first at most 1,024 training rows in original corpus order, with the initialized model
in evaluation mode; persist it and never recalibrate on validation/test data. Nonfinite/nonpositive
calibration terms fail. A zero coefficient bypasses calibration and equals MSE. Covariance needs at
least two latent coordinates; both penalties need two batch rows. Trailing singleton batches are
merged consistently across methods. At batch size 64 the covariance matrix has rank at most 63;
this regularizer does not imply independent features or guaranteed preserved rankings.

Spectral parametrizations use five power iterations. This is not a claim of an exactly 1-Lipschitz
GELU decoder. The spectral-MSE control isolates architecture effects from the volume penalty.
Ordered training samples one configured prefix per batch using a separate
seeded generator. Validation averages reconstruction losses over all configured
prefixes. Multiple output widths can share a checkpoint.

### Pilot and confirmation

Provide a schema version 2 JSON config with `phase`, `datasets`, `seeds`,
`training` and named `variants`. Each variant declares `dimensions` and a model
and loss or a projection `kind`. Use `evaluation_dimensions` for shared fits.
A `pilot` evaluates held-out reconstruction only. Supply a separate
`confirmation` configuration for retrieval, including any `secondary` variant
pairs. Query and seed differences are averaged within each dataset.

`comparison/report.md` and `statistics.json` contain conclusions. `training_runs.csv` counts shared
training once and reports checkpoint/PCA bytes separately. `seed_metrics.csv` records evaluation
times and vector bytes; `dataset_metrics.csv`, `baseline_metrics.csv`, and
`paired_query_differences.csv` support audit. `cells.json` maps evaluations back to training runs.
Checkpoints and training manifests retain loss calibration, formula version, validation components,
seed, split hash, and architecture configuration. An ordered checkpoint also supports standalone
export with `--mode autoencoder --action embed --output-dim 384` and the usual input/output flags.

### Validation

```bash
python -m pytest tests/test_autoencoder_v2.py tests/test_autoencoder.py \
  tests/test_autoencoder_similarity.py tests/test_text_embedding.py tests/test_retrieval_experiment.py -q

MLX_RETRIEVAL_SMOKE_MODEL="$HOME/workspace/ai_models/embedding_models/embeddinggemma-300m-Q4_0.gguf" \
  python -m pytest tests/test_autoencoder_v2.py::test_real_gguf_configured_smoke -q
```

The smoke test is a tiny integration check, not a scientific experiment.

## Orthogonal tied projections

The `orthogonal-tied` model encodes with one orthonormal-row matrix and decodes with its
transpose. Training-only uncentered SVD initializes the model; signed QR restores the
constraint after every Adam step. The initialized checkpoint can win at epoch zero.
MSE alone is compared with `mse-cosine` (per-vector cosine error weighted by `1 / input_width`).
Neither objective requires pairwise training samples. Centered PCA, uncentered SVD, native
truncation, and original embeddings are controls. See [architecture](../ARCHITECTURE.md)
for extension contracts and process ownership.

Choose models, controls, dimensions, seeds and training settings in your own recipe.
The reusable `scripts/experiment-job.py` supervisor can run caller-supplied commands
with process locking and status records.

Completed results are in `comparison/report.md`, `statistics.json`, `dataset_metrics.csv`,
`seed_metrics.csv`, and `training_runs.csv`. Do not edit completed stage files, because
resume verifies their hashes. A running job is not a completed statistical result.
