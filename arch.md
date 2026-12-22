# DataClean AI · CLI architecture

**Design record** Original proposal. See implementation notes below and README for actual v0.1 behavior.

A user should be able to answer three questions before committing a change. Which records will change? Why did the planner select them? Can I reproduce the result without another model call?

## 1. Walkthrough

Proposed commands for Windows PowerShell, Linux and macOS with Python 3.11+.

```sh
dataclean analyze employees.csv
dataclean clean employees.csv --dry-run --save-plan review.json
dataclean apply employees.csv --plan review.json --out-dir run-01
dataclean clean employees.csv --auto --out-dir run-02
dataclean doctor --ai
dataclean clean employees.csv --ai --keep-rows --instruction "Focus on city formatting" --out-dir run-03
```

- **analyze** runs locally. Show row count, exact duplicates, missingness, whitespace, type candidates and warnings. Support machine-readable output with --json.
- **clean** profiles, plans, simulates and displays a local diff. Ask once for the exact whole plan, defaulting to decline. To change it, edit the plan and use apply. A dry run writes only an explicitly requested plan.
- **apply** revalidates a saved plan against the input and current policy, simulates again and asks for approval. It never calls a model. Reject stale plans.
- **--auto** executes eligible trims only. Report every skipped action. In noninteractive sessions require --auto or --dry-run. Reject --auto with --instruction or --ai in v1.
- **--offline** explicitly selects the default local rules. Reject conflicts with --ai. Free text requires --ai and guides planning. Enforce strict requirements locally through --keep-rows and repeatable --protect COLUMN flags.
- **doctor --ai** tests credentials, availability and schema support with synthetic data. Disclose possible API charges.

## 2. Design review

| Earlier design risk | Revised decision |
|---|---|
| Four agent roles could each require a model call | One planner chooses among locally generated candidates. Profiling, execution and validation use ordinary Python functions. |
| Retrying against partly modified data changes the meaning of the plan | Discard the candidate frame and restart each simulation from the same immutable input. |
| Numeric CSV inference can strip leading zeros | Read CSV fields as text. Build separate typed views for analysis. Keep source strings for untouched cells. |
| A natural language request can be ignored | Apply hard policy filters before planning and after receiving a plan. Check again before export. |
| Multiple output writes can leave an incomplete run | Publish a new directory containing data, plan and audit together. |

Use a small Python state machine for this bounded workflow. A Planner protocol keeps the local and remote implementations interchangeable. Revisit LangGraph if execution later needs durable checkpoints across sessions or multiple independent agents.

## 3. Control flow

```text
CLI → parse policy → load snapshot → profile → enumerate legal candidates
                                                   ↓
                                 local rules or OpenRouter planner
                                                   ↓
                       validate selection → simulate → verify invariants
                              ↑                              ↓
                              └── one repair on failure ─────┤
                                                            ↓ success
                                preview → approval → stage → read back → publish
```

The model can select or omit candidate IDs and give short reasons. It cannot supply code, paths, replacement values, expressions or execution order. Treat all file contents and model text as untrusted. Escape terminal control characters and disable markup for dynamic text.

**Repair budget** Allow one revised selection for an invalid response or failed simulation. Send only issue codes and remaining legal IDs. Reject repeated failed selections. Stop on a second failure, refusal, cancellation, provider error or failed readback. Never retry a user rejection. No data is published on failure. A valid empty plan reports no changes.

## 4. Local cleaning engine

Use Polars for in-memory CSV and flat Parquet tables. Preserve column order, row order and Parquet types. Reject duplicate headers, malformed rows, unsupported nested types and ambiguous encodings. Start with UTF-8 CSV, comma delimiter and empty fields interpreted as missing. Literal NA and null remain text. CSV quoting and line endings may change. Report the empty-string ambiguity before export.

| Tool | Eligibility and effect | Approval |
|---|---|---|
| trim | Strip surrounding whitespace on text. Skip whitespace-only cells, protected columns and declared keys. | Auto eligible |
| deduplicate | Keep the first row of each exact original duplicate group in source order. Block under --keep-rows. | Review |
| fill_median | Use finite observations in a declared numeric column. Reject lossy casts or fractional fills into integer types. | Review |
| fill_mode | Require a unique most frequent observed value in a declared categorical column. | Review |

Supply declared types and keys via optional --schema schema.json. Example below uses exact input headers.

```json
{"keys":["employee_id"],"numeric":["salary"],"categorical":["city"],"ranges":{"age":[0,120]}}
```

Validate declarations against headers. Exclude keys and protected fields from fills. Show the actual proposed fill locally. Warn that imputation changes distributions and must be fitted on training data separately for ML evaluation. Flag range violations, case variants and possible duplicates without guessing corrections. Defer fuzzy merges, date interpretation, Excel, unit conversion and out-of-core execution.

**Order matters.** Deduplicate first, trim second, then recompute fill statistics on the simulated table. New duplicates introduced by trimming are warnings. Never remove these implicitly. Compare protected fields on surviving rows. To preserve every row as well, use --keep-rows.

## 5. OpenRouter integration

Proposed environment settings, with the secret supplied locally by the shell or a secret manager.

```text
OPENROUTER_API_KEY=<OpenRouter credential>
DATACLEAN_MODEL=google/gemini-2.5-flash-lite
```

Use an OpenRouter key for this adapter. Direct Google AI Studio credentials would require a separate integration. Keep secrets out of arguments, source control, plans, errors and audit files.

At review time [Flash](https://openrouter.ai/google/gemini-2.5-flash) and [Pro](https://openrouter.ai/google/gemini-2.5-pro) were marked unavailable. [Flash Lite](https://openrouter.ai/google/gemini-2.5-flash-lite) is the proposed starting option. Recheck the exact configured ID and supported parameters via GET /api/v1/models before sending a profile. Availability may change. Never silently switch models.

Use HTTPX with bearer authentication at https://openrouter.ai/api/v1/chat/completions. Request strict JSON Schema and provider.require_parameters=true. Validate again with Pydantic, rejecting extra fields, duplicate IDs, unknown actions and oversized results. Cap each request at 30 seconds and 2,048 output tokens. Limit a run to two generation requests including repair. Fail clearly on auth, credit, rate limit, timeout or unsupported schema errors. Offer an explicit offline rerun.

Send only opaque column IDs, declared roles, aggregate issue counts, eligible actions and user instructions. Show the outgoing summary before transmission. Raw rows, filenames, header maps and observed fill values stay local. Instructions can themselves contain private information. Require user confirmation before sending. No telemetry by default.

References · [Authentication](https://openrouter.ai/docs/api/reference/authentication) · [Structured outputs](https://openrouter.ai/docs/guides/features/structured-outputs)

## 6. Contracts and persistence

Example of the entire model response for a single eligible trim.

```json
{"selections":[{"id":"trim:c03","reason":"Two values have surrounding spaces."}]}
```

The local compiler resolves IDs using a registry rebuilt from the snapshot. Reasons are for display only. The saved plan includes format and engine versions, SHA-256 of source bytes, parser settings, schema, policy, selected IDs, execution order and expected change counts. Reject mismatched fingerprints, unsupported versions and weakened restrictions. Treat edited plans as new proposals. Approval binds the current plan digest and preview.

On success create a fresh run directory beside the input or at --out-dir. Refuse existing destinations. Use a private sibling staging directory, validate the serialized table by reopening it, then publish with a no-overwrite directory move where supported. Fail closed if safe publication is unavailable. Clean up failed stages. Preserve the original for rollback.

- **cleaned.csv** or **cleaned.parquet** retains the input format.
- **plan.json** supports offline replay against the same original.
- **audit.json** records versions, source and output hashes, model ID if used, attempts, operation counts, skipped actions, before/after profiles and remaining warnings. Omit secrets, row values and free-text instructions.

Exit codes · 0 success or no changes · 1 I/O or publication error · 2 invalid arguments or input · 3 provider failure · 4 validation failure · 5 declined · 130 interrupted. Send diagnostics to stderr and reserve stdout for requested results.

## 7. Implementation and acceptance

Use src/dataclean/ with cli.py (Typer and Rich), contracts.py (Pydantic), io.py, profile.py, policy.py, planners/local.py, planners/openrouter.py, operations.py, validate.py, workflow.py and publish.py. Keep provider imports and networking outside the local execution path. Use pytest with temporary directories and mocked HTTP.

1. **Offline vertical slice** Build analyze, trim, preview and safe export. Verify leading zeros, Unicode, embedded commas, nulls, empty tables, existing outputs and unchanged source hashes.
2. **Review and replay** Add schema rules, duplicate removal, fills, saved plans and audit. Test tied modes, stale input, protected columns, integer precision, row ordering, declined changes and interrupted writes.
3. **AI planner** Add doctor, preflight, schema-constrained selection and one repair. Test malicious headers, fabricated IDs, unsupported models, timeouts, failed second attempts and outbound payload redaction. Keep live testing opt-in with synthetic fixtures.
4. **Release check** Install in clean Windows and Linux environments. Compare offline and AI plans on the same labelled fixtures. Track incorrect edits, missed issues, runtime and API usage. Require zero unauthorized edits and identical logical output on replay.

**Worked acceptance case** Given five employee rows with one exact repeat, one padded city, missing salary and age 250, --auto keeps five rows and trims the city. With an age range of 0–120 the audit flags 250. With --keep-rows, even an AI request to deduplicate must leave five rows. An approved deduplication without that flag leaves four rows. Salary stays missing unless a valid fill is explicitly approved.

## 8. Implementation notes · v0.1

The runnable version uses argparse and Rich in cli.py, engine.py for Polars operations and fitted scikit-learn preprocessing, ai.py for HTTPX and Pydantic, and publish.py for staging. The earlier sections describe design goals. The implementation uses a single workflow with local candidate filtering, optional remote selection and one repair attempt. Repeat invalid selections stop after that attempt. Validation errors use exit 4. Preview displays counts and up to three changed pairs per affected field. Approval applies to the in-memory result. The plan stores the source hash and counts, with version 1 for the format. It has no cryptographic approval signature or independent engine lock. Recheck policies when replaying edited plans.

Additional stages support mean, constant and scaled KNN fills, optional standardized PCA, a local HTML report and a fitted joblib transform command. PCA and imputation share feature selection. See README for actual controls, persistence and limitations. Manual and AI selection operate on candidates from the original profile. The CLI does not attempt general semantic repair or fuzzy merges.
