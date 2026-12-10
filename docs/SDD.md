# Spec-Driven Design: Earnings Call Summaries Fact-Checked Against the Transcript

**Owner:** Enny Rodríguez  
**Version:** 1.0  
**Status:** Design only (not implemented)  
**Eval skill:** Hallucination checks

---

## 1. Problem and goal

### Problem

LLM-generated summaries of earnings calls are widely used in finance workflows, research notes, and internal briefings. Models routinely **hallucinate**: they invent revenue figures, misquote executives, stretch guidance ranges, or attribute statements to the wrong speaker. Without automated verification, bad summaries ship silently and undermine trust in any downstream RAG or agent pipeline.

Manual fact-checking against the full transcript does not scale. What scales is a **repeatable eval pipeline** that (1) turns a summary into checkable claims, (2) verifies each claim against the source transcript with citations, and (3) reports a **faithfulness score** plus detection metrics on a labeled hallucination set.

### Goal

Build a portfolio-grade project that practices **hallucination checks** end to end:

| Practice area | What you demonstrate |
|---------------|----------------------|
| Summarization | Condense a public earnings call transcript into a structured summary |
| Claim extraction | Pull atomic claims (numbers, guidance, quotes) from the summary |
| Verification | Judge each claim against the transcript with **citation spans** (entailment and/or LLM-as-judge) |
| Adversarial eval | Inject known hallucinations and measure **precision** and **recall** of detection |
| Reporting | Emit a **faithfulness score** per summary and gate releases on thresholds |

**Success looks like:** Given a transcript and a summary (generated or supplied), the system outputs verified claims with evidence spans, flags unsupported claims, scores faithfulness, and passes CI-style thresholds on a fixed eval set—**without requiring paid API calls in CI** thanks to mock/offline mode.

### Inspiration

This is the **sixth** project in the “AI engineer eval skills” reel ([caption reference](https://www.instagram.com/reel/DgvTt90gdHD/)): *“Hallucination checks → earnings call summaries fact-checked against the transcript.”* It has no on-screen build card in the video; this SDD defines it in the same spirit as the other five (*one eval = one skill*, Python + LLM API + Pydantic + pandas, small implementable milestones).

---

## 2. Scope and non-goals

### In scope

- Ingest **public** earnings call transcripts (or **synthetic** transcripts for tests).
- Generate or accept a **summary** of a call (bullet + short narrative).
- **Extract claims** as structured objects (type, text, optional numeric normalization).
- **Verify** each claim against the transcript via:
  - Lexical/span retrieval (BM25 or simple chunk overlap), then
  - **Entailment** (NLI model locally) and/or **LLM judge** (provider-agnostic interface).
- Return **citation spans** (character or token offsets into the transcript).
- Build a **labeled eval set** with injected hallucinations (wrong number, fake quote, inverted guidance, wrong quarter).
- Compute **faithfulness**, **hallucination detection precision/recall**, and per-claim verdicts.
- **CLI** and **library API**; **pytest** suite; **offline/mock** mode for zero API spend in CI.
- Export results to **JSON** and **pandas**-friendly tables.

### Non-goals

- Real-time streaming of live earnings calls.
- Trading signals, investment advice, or production brokerage integrations.
- Proprietary or employer/client transcripts; **no confidential data**.
- Perfect semantic parsing of GAAP vs non-GAAP without explicit rules (MVP: flag ambiguity, do not auto-correct accounting semantics).
- Multi-language support in v1 (English transcripts only).
- Hosted SaaS, auth, or multi-tenant UI (a simple local HTML report is optional stretch).
- Binding to a single LLM vendor (use pluggable backends).

---

## 3. Architecture

### High-level flow

```mermaid
flowchart LR
  subgraph inputs
    T[Transcript]
    S[Summary]
  end

  subgraph pipeline
    N[Normalize & chunk transcript]
    C[Claim extractor]
    R[Retriever: candidate spans]
    V[Verifier: NLI / LLM judge]
    A[Aggregator: faithfulness score]
  end

  subgraph eval
    G[Golden + injected hallucinations]
    M[Metrics: P/R/F1, faithfulness]
    REP[Report JSON / CSV]
  end

  T --> N
  S --> C
  N --> R
  C --> R
  R --> V
  N --> V
  V --> A
  A --> REP
  G --> pipeline
  pipeline --> M
  M --> REP
```

### Deployment shape (local / CI)

```mermaid
flowchart TB
  CLI[CLI: factcheck / eval / summarize]
  CORE[core package]
  LLM[LLMClient interface]
  MOCK[MockLLM + fixtures]
  LIVE[HTTP LLM provider]

  CLI --> CORE
  CORE --> LLM
  LLM --> MOCK
  LLM --> LIVE

  CI[GitHub Actions] --> CLI
  CI --> MOCK
```

---

## 4. Components and interfaces

### 4.1 Domain models (Pydantic)

All public structs are versioned under `schemas/v1/`.

| Model | Fields (essential) | Notes |
|-------|-------------------|--------|
| `Transcript` | `id`, `company`, `fiscal_period`, `event_date`, `text`, `source_url` | Immutable source of truth |
| `Summary` | `transcript_id`, `sections`, `full_text`, `generator` | `generator` = `mock` \| `llm` \| `human` |
| `Claim` | `id`, `summary_id`, `claim_type`, `text`, `normalized_value?`, `speaker?`, `time_range?` | Types: `numeric`, `guidance`, `quote`, `qualitative` |
| `CitationSpan` | `start_char`, `end_char`, `snippet` | Must be substring of transcript |
| `VerificationResult` | `claim_id`, `verdict`, `confidence`, `citations[]`, `rationale`, `method` | `verdict`: `supported` \| `unsupported` \| `partial` \| `not_found` |
| `FaithfulnessReport` | `summary_id`, `score`, `supported_count`, `unsupported_count`, `claims[]` | Score in `[0, 1]` |
| `EvalCase` | `transcript_id`, `summary_text`, `injected_labels[]` | Each label: claim text + `is_hallucination` + `injection_type` |

### 4.2 Modules

| Module | Responsibility |
|--------|----------------|
| `ingest` | Load transcript from disk, URL cache, or synthetic generator |
| `chunking` | Split transcript into overlapping chunks (e.g. 500 tokens, 100 overlap) with stable indices |
| `summarize` | `Summarizer` protocol: `summarize(transcript) -> Summary` |
| `claims` | `ClaimExtractor`: summary → `list[Claim]` |
| `retrieve` | `SpanRetriever`: claim + chunks → top-k candidate spans |
| `verify` | `Verifier` protocol: claim + transcript (+ candidates) → `VerificationResult` |
| `score` | Aggregate claim verdicts → `FaithfulnessReport` |
| `eval` | Run labeled cases; compute detection metrics; compare to thresholds |
| `llm` | `LLMClient.complete(prompt, schema?)` with `MockLLM` reading golden JSON |
| `cli` | `python -m earnings_factcheck summarize \| factcheck \| eval` |

### 4.3 Verifier strategies

Implement two strategies behind one interface; select via config:

1. **Local NLI** (`transformers` pipeline or `onnx` model, e.g. RoBERTa-MNLI): fast, no API cost; good for short claim–evidence pairs.
2. **LLM judge**: structured JSON verdict; use only when `LLM_MODE=live` and for ambiguous `partial` cases.

**Decision rule (default):**

- If best span NLI entailment ≥ `ENTAIL_THRESHOLD` (default `0.75`) → `supported`.
- If contradiction ≥ `CONTRA_THRESHOLD` (default `0.60`) → `unsupported`.
- Else if LLM available → LLM judge; else → `partial`.

### 4.4 Faithfulness score

Per summary:

\[
\text{faithfulness} = \frac{\#\text{supported} + 0.5 \times \#\text{partial}}{\#\text{claims}}
\]

Empty claim list → score `null` and CLI warning (not a pass).

### 4.5 CLI commands

```text
earnings_factcheck summarize --transcript data/transcripts/foo.json --out out/summary.json [--mode mock|live]
earnings_factcheck factcheck --transcript ... --summary ... --out out/report.json [--mode mock|live]
earnings_factcheck eval --suite data/eval/hallucination_suite.jsonl --out out/eval.json [--mode mock|live]
```

Environment variables (no secrets in repo):

| Variable | Purpose |
|----------|---------|
| `LLM_MODE` | `mock` (default) \| `live` |
| `LLM_API_KEY` | Required only in `live` mode |
| `LLM_BASE_URL` | Optional; OpenAI-compatible endpoint |
| `LLM_MODEL` | Model id string |

---

## 5. Data and datasets

**Policy:** Only **public** transcripts with clear provenance, plus **synthetic** transcripts for regression. Store raw text under `data/` with a `sources.yaml` manifest (URL, license note, retrieval date).

### 5.1 Public transcript sources

| Source | What to use | License / access notes |
|--------|-------------|------------------------|
| [SEC EDGAR](https://www.sec.gov/edgar) | 8-K exhibits, company-hosted transcript attachments when filed | U.S. government public domain for SEC filings; verify exhibit text is transcript |
| [Seeking Alpha](https://seekingalpha.com/) | Earnings call transcripts (manual download for portfolio sample) | Terms of use apply; keep small fixed samples, cite URL, do not bulk-scrape in CI |
| [Motley Fool transcripts](https://www.fool.com/earnings-call-transcripts/) | Same pattern | Cite URL; small curated set |
| [GitHub: `alanagoyal/earnings-transcripts`](https://github.com/alanagoyal/earnings-transcripts) | Community CSV/JSON collections | Check repo license; pin commit hash in manifest |
| [Kaggle: Earnings Call Transcripts datasets](https://www.kaggle.com/datasets?search=earnings+call+transcripts) | Optional bulk for local experiments | Do not commit large blobs; document download script |

**v1 recommendation:** Ship **3–5 short synthetic transcripts** in-repo for CI, plus **2 public samples** (manually downloaded, trimmed, with `source_url` in metadata). Owner adds more as needed.

### 5.2 Synthetic transcripts

Generator (`data/synthetic/generator.py`) produces:

- Scripted CEO/CFO dialogue with planted **ground-truth facts** (revenue, EPS, guidance range, quote).
- Paired **gold summaries** and **corrupted summaries** for eval.

### 5.3 Hallucination eval suite format

`data/eval/hallucination_suite.jsonl` — one JSON object per line:

```json
{
  "case_id": "syn-001-wrong-revenue",
  "transcript_path": "data/synthetic/syn-001.json",
  "summary_path": "data/eval/summaries/syn-001-corrupt.json",
  "expected_unsupported_claim_ids": ["c3", "c7"],
  "injection_types": ["numeric_swap", "fake_quote"]
}
```

**Injection types to cover (minimum 8 cases, 2 per type):**

| Type | Example |
|------|---------|
| `numeric_swap` | Summary says $12.1B; transcript says $10.1B |
| `fake_quote` | Attributed quote not in transcript |
| `guidance_inflation` | “20–25% growth” vs “mid-teens” |
| `wrong_period` | Q2 metric labeled as Q3 |

---

## 6. Eval design and metrics

### 6.1 Claim-level detection (hallucination focus)

Treat **`unsupported`** (and optionally **`not_found`**) as “detected hallucination” when the claim is truly injected/fabricated.

| Metric | Definition |
|--------|------------|
| **Precision** | TP / (TP + FP) — flagged unsupported among all flagged |
| **Recall** | TP / (TP + FN) — caught injected bad claims |
| **F1** | Harmonic mean of precision and recall |

**Ground truth:** Injected claims listed in eval case `expected_unsupported_claim_ids` or `is_hallucination=true` on claim labels.

### 6.2 Summary-level faithfulness

| Metric | Definition |
|--------|------------|
| **Mean faithfulness** | Average `FaithfulnessReport.score` over clean (non-injected) summaries |
| **Clean summary pass rate** | Fraction of clean summaries with faithfulness ≥ threshold |

### 6.3 Pass thresholds (CI gates)

| Gate | Threshold | Notes |
|------|-----------|--------|
| Hallucination detection **recall** | ≥ **0.85** | Must catch most injected lies |
| Hallucination detection **precision** | ≥ **0.75** | Allow some ambiguity on `partial` |
| **F1** | ≥ **0.80** | Combined gate |
| Mean faithfulness on **clean** summaries | ≥ **0.90** | Summary mostly faithful |
| Citation validity | **100%** | Every citation span must match transcript substring |
| Offline CI | **mock mode** | `eval` must pass with zero API key |

Failed gate → non-zero exit code from `earnings_factcheck eval` (future CI job).

### 6.4 Calibration checklist (portfolio)

- Manually review **20 claim verdicts** on one public transcript; track agreement rate target ≥ **0.80** with your own labels.
- Document failure modes: paraphrase accepted as unsupported, numbers with different units, combined guidance sentences.

---

## 7. Repository layout

```text
earnings-call-fact-check/
├── README.md
├── docs/
│   └── SDD.md                 # This document
├── pyproject.toml             # deps: pydantic, pandas, pytest, optional transformers
├── src/
│   └── earnings_factcheck/
│       ├── __init__.py
│       ├── schemas/
│       ├── ingest/
│       ├── chunking/
│       ├── summarize/
│       ├── claims/
│       ├── retrieve/
│       ├── verify/
│       ├── score/
│       ├── eval/
│       ├── llm/
│       └── cli/
├── data/
│   ├── sources.yaml
│   ├── synthetic/
│   ├── transcripts/           # small public samples + synthetic only
│   └── eval/
│       ├── hallucination_suite.jsonl
│       └── summaries/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/              # mock LLM responses
├── scripts/
│   └── download_public_sample.py  # optional; not run in CI
└── .github/workflows/
    └── eval.yml                 # pytest + eval --mode mock
```

---

## 8. Milestones and acceptance criteria

Each milestone is one focused PR-sized chunk, aligned with the reel’s “01–05 steps” style.

### M0 — Project scaffold

- **Tasks:** `pyproject.toml`, package layout, `LLM_MODE=mock`, sample fixture transcript.
- **Acceptance:** `pytest` runs empty suite green; `python -m earnings_factcheck --help` works.

### M1 — Transcript ingest and chunking

- **Tasks:** Pydantic `Transcript`; load JSON; chunk with stable char offsets; unit tests on overlap and indices.
- **Acceptance:** Chunk snippets round-trip to exact `transcript.text[start:end]`.

### M2 — Summarizer (mock + live stub)

- **Tasks:** `Summarizer` protocol; `MockSummarizer` returns fixture summary; live client behind env guard.
- **Acceptance:** `summarize --mode mock` writes valid `Summary` JSON without API key.

### M3 — Claim extraction

- **Tasks:** `ClaimExtractor` with mock LLM JSON template; rule fallback for quoted strings and `$/%` numbers.
- **Acceptance:** On synthetic fixture, extracts ≥ 90% of planted claims (by text match).

### M4 — Retrieval and citation spans

- **Tasks:** BM25 or token-overlap retriever; top-3 spans per claim; Pydantic `CitationSpan` validation.
- **Acceptance:** For planted quotes, top-3 contains true span ≥ 95% on synthetic set.

### M5 — Verifier (NLI + mock judge)

- **Tasks:** `Verifier` with local NLI optional extra; `MockVerifier` for CI; structured `VerificationResult`.
- **Acceptance:** `factcheck --mode mock` produces report JSON; all citations valid substrings.

### M6 — Faithfulness aggregation

- **Tasks:** `score.py`, CLI `factcheck`, pandas export helper.
- **Acceptance:** Faithfulness matches hand-computed value on fixture.

### M7 — Hallucination eval suite

- **Tasks:** 8+ JSONL cases, synthetic generator for corrupt summaries; `eval` command prints P/R/F1.
- **Acceptance:** Mock mode meets thresholds from §6.3 on committed suite (tune mocks so CI is stable).

### M8 — Public sample + provenance

- **Tasks:** Add 1–2 trimmed public transcripts, `sources.yaml`, README “Data” section pointers.
- **Acceptance:** Every transcript has `source_url`; no files without manifest entry.

### M9 — CI workflow

- **Tasks:** GitHub Actions: `pytest`, `earnings_factcheck eval --mode mock`.
- **Acceptance:** PR gate fails when a deliberate threshold break is introduced (test the test).

### Optional M10 — HTML report

- **Tasks:** Single-page report from `FaithfulnessReport` JSON.
- **Acceptance:** Opens locally; shows claims, verdicts, highlighted citations.

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| NLI weak on financial paraphrase | False unsupported | Hybrid LLM judge for edge cases; treat `partial` as half weight |
| Number normalization (units, scale) | Missed support | `normalized_value` field; strip `$`, `million`/`billion`, compare with tolerance |
| Long transcripts exceed context | Bad retrieval | Chunking + retrieve before judge; never single-shot whole transcript into judge |
| Public transcript licensing | Compliance | Small curated samples; manifest; synthetic for CI |
| Flaky LLM outputs | Broken CI | Mock mode default; schema-constrained outputs; retry only in live mode |
| Overfitting eval to mock | False confidence | Keep live spot-check script documented; rotate injection templates |

---

## 10. Cost controls

| Control | Implementation |
|---------|----------------|
| **Default mock** | `LLM_MODE=mock`; CI never sets `live` |
| **Fixture-backed responses** | `tests/fixtures/llm/*.json` keyed by prompt hash or case id |
| **Local NLI** | Optional CPU model for verification without API |
| **Token budgets** | `MAX_LLM_TOKENS` env cap; refuse oversized prompts in live mode |
| **Caching** | Disk cache `~/.cache/earnings_factcheck/llm/` keyed by (model, prompt); optional |
| **No network in unit tests** | `pytest` marker `@pytest.mark.no_network` |

**Expected spend:** **$0** for day-to-day development and CI; live mode used only for occasional owner demos with explicit `LLM_API_KEY`.

---

## 11. Skills demonstrated (portfolio card equivalent)

**ONE HALLUCINATION CHECKS SKILL: Earnings Call Summary Fact-Checker**

- **Skills:** claim extraction · citation spans · entailment / LLM judge · injected hallucinations · precision/recall · faithfulness scoring  
- **Tool stack:** Python · LLM API (provider-agnostic) · Pydantic · pandas · pytest · optional `transformers` NLI  
- **Steps to build:**  
  01. Ingest public or synthetic earnings transcripts with provenance metadata.  
  02. Summarize a call and extract atomic claims (numbers, guidance, quotes) as structured JSON.  
  03. Retrieve evidence spans and verify each claim with NLI and/or an LLM judge.  
  04. Build a labeled suite with injected hallucinations; measure detection precision and recall.  
  05. Report faithfulness per summary and gate releases when metrics fall below thresholds—in mock mode for free CI.

---

## 12. References

- Instagram reel inspiration (caption lists hallucination checks project): https://www.instagram.com/reel/DgvTt90gdHD/  
- SEC EDGAR company filings: https://www.sec.gov/edgar/search/  
- Huang et al., *A Survey on Hallucination in Large Language Models* (background reading)  
- Nie et al., *Adversarial NLI* (entailment benchmarking context)

---

## Document history

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2026-12-10 | Agent (for Enny Rodríguez) | Initial SDD |