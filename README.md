# DataClean AI 0.1

A local Python CLI for CSV and flat Parquet. Start with Python 3.11 or 3.12. Extract the ZIP first. Open PowerShell in the directory containing pyproject.toml. Installation downloads dependencies. The default cleaning flow works offline.

## Windows quick start

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[test]"
.\.venv\Scripts\dataclean.exe analyze examples/employees.csv
.\.venv\Scripts\dataclean.exe clean examples/employees.csv --schema examples/schema.json --variance 0.95 --out-dir demo
```

Type y after reviewing the preview. Open demo/data_quality_report.html. The example keeps six rows, fills salary with 58000 and city with Delhi, and retains about 98.6% variance in PC1. Run the executable without arguments for the guided menu. The commands below assume an activated environment. On Windows you can substitute the full executable path above for dataclean.

## Linux and macOS

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[test]"
dataclean --help
python -m pytest -q
```

## Recipes

```sh
dataclean clean examples/employees.csv --auto --out-dir trimmed
dataclean clean examples/employees.csv --manual --schema examples/schema.json --keep-rows
dataclean clean examples/employees.csv --schema examples/schema.json --dry-run --save-plan review.json
dataclean apply examples/employees.csv --plan review.json --out-dir reviewed
dataclean impute examples/employees.csv --method knn --columns age salary experience --neighbors 3 --out-dir filled
dataclean impute examples/employees.csv --method constant --value Unknown --protect employee_id --columns city --out-dir cities
dataclean pca filled/cleaned.csv --columns age salary experience --components 2 --out-dir reduced
dataclean transform filled/cleaned.csv --trusted-pipeline reduced/preprocessing_pipeline.joblib --out-dir transformed
```

To fit imputation and PCA together use the following on your training split.

```sh
dataclean pca train.csv --columns age salary experience --method median --variance 0.95 --out-dir trained
dataclean transform test.csv --trusted-pipeline trained/preprocessing_pipeline.joblib --out-dir test_result
```

Always split before fitting ML preprocessing. Exclude labels and identifiers. Explicitly choose features with --columns. Keep the same input names, order and types. Only transformations in the original plan run on new rows. Missing values in a previously complete column may require a new training plan. Only load joblib files you generated and trust, as they can execute code. KNN stores training information. Keep the whole output directory private.

## Optional AI

Set OPENROUTER_API_KEY locally. Never include credentials in the project or prompts. Set DATACLEAN_MODEL to a supported OpenRouter model ID if the initial google/gemini-2.5-flash-lite route is unavailable. PowerShell 7 supports masked input.

```powershell
$env:OPENROUTER_API_KEY = Read-Host -MaskInput "OpenRouter key"
dataclean doctor --ai
dataclean clean examples/employees.csv --schema examples/schema.json --ai --keep-rows --instruction "Prefer median for c3" --out-dir assisted
```

Review the outbound summary. c0 is the first column. Instructions go to the provider along with numeric counts and opaque IDs. Keep sensitive details out of instructions. Up to two paid generation calls for a cleaning request. Use flags for hard constraints. A provider failure stops the run.

## Operating notes

- Use a different output folder for each run. A no-op produces no dataset. Dry runs can save plans. apply verifies the same input hash and operation counts. Treat plan files as editable proposals, never as authenticated records. Confirm protections again with --protect and --keep-rows.
- --auto only trims eligible text. Regular clean proposes exact duplicate removal and trimming. Add the example-style schema for median and unique mode. Manual selection uses space-separated numbers. Only select one fill method per column. Mode ties stop simulation. Outliers and range violations are flags only.
- Explicit --method choices are mean, median, mode, constant and knn. Specify --columns when targeting a subset. The same list controls PCA input if combined. Automatic numeric inference can mistake codes for features. A constant is stored in the plan. Text stays text in CSV. Floating-point calculations may lose precision on large numbers.
- PCA standardizes selected features. Scores follow cleaned row order and are stored separately. Use --variance for a fraction strictly between zero and one or --components for an integer. Check audit.json for explained variance. Transform outputs have a provenance record instead of a replayable fitting plan.
- Use UTF-8 comma-separated input. Empty CSV fields are missing. Literal NA remains text. File formatting may change. Inspect untrusted CSV as text before opening in spreadsheet software. In-memory processing suits modest data. Use a local filesystem. Tested on Linux with Python 3.12 and mocked OpenRouter. Windows, macOS and live API calls remain unverified.
