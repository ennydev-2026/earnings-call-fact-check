# earnings-call-fact-check

**Hallucination checks:** earnings call summaries fact-checked against the transcript.

Portfolio project for Enny Rodríguez. Build and eval design are specified in **[docs/SDD.md](docs/SDD.md)** (Spec-Driven Design v1). Implementation has not started.

## What this will do

- Summarize public (or synthetic) earnings call transcripts
- Extract checkable claims—figures, guidance, quotes—from each summary
- Verify claims against the source with citation spans and a faithfulness score
- Measure hallucination detection precision/recall on an injected-error eval suite

## Stack (planned)

Python · LLM API (provider-agnostic) · Pydantic · pandas · pytest · optional local NLI

## Status

| Phase | State |
|-------|--------|
| SDD | v1 in [docs/SDD.md](docs/SDD.md) |
| Implementation | Not started |