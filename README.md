# DataClean AI 0.1

DataClean profiles CSV and flat Parquet files, previews changes, and saves results in a new folder. The default workflow runs offline after installation. AI-assisted cleaning requires an OpenRouter key.

Use Python 3.11 or newer. If you downloaded a ZIP, extract it first. Run the installation commands from the directory containing `pyproject.toml`.

## Windows quick start

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[test]"
.\.venv\Scripts\dataclean.exe analyze examples/employees.csv
.\.venv\Scripts\dataclean.exe clean examples/employees.csv --schema examples/schema.json --variance 0.95 --out-dir demo
```

For the shorter commands below, replace `dataclean` with `.\.venv\Scripts\dataclean.exe` in PowerShell.

## Linux and macOS

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[test]"
dataclean analyze examples/employees.csv
dataclean clean examples/employees.csv --schema examples/schema.json --variance 0.95 --out-dir demo
```

## Check the example run

Review the preview and type `y` to save. Open `demo/data_quality_report.html` to compare the original and cleaned data. The example removes one duplicate, keeps six rows, fills the missing salary with 58000 and the missing city with Delhi, and retains about 98.6% of the variance in the first principal component.

The run folder also contains the cleaned dataset, `plan.json`, `audit.json`, and the fitted `preprocessing_pipeline.joblib`. Runs with PCA save scores separately in `pca_data.csv`.

## Interactive session

Run `dataclean` in a terminal. Press Enter or type `/open` to browse for a CSV or Parquet file. You can also paste a path, including one with spaces. WSL uses the Windows picker via PowerShell and wslpath. Other desktops use Python's Tkinter when available.

```text
› /open examples/employees.csv
› /analyze
› /clean --dry-run
› /clean --out-dir session_run
› /exit
```

Each command reads the selected source again. Use `/open` to switch to a saved result or another file. Choose a fresh output directory for each save. Use `/help` for all modes. The `/auto` shortcut saves trimmed data without confirmation.

### Choosing a save location

When an interactive command is ready to save, press Enter for the displayed location, type `/browse` to select a parent folder, or enter a path. An existing folder gets a new `<input>_run` subfolder. A new path names the run folder itself. WSL accepts Windows paths like `C:\Users\Mayank\Downloads`. Type `/cancel` to skip saving. Existing runs are preserved, and the prompt suggests a numbered name if needed.

Pass `--out-dir` to skip the location prompt. One-shot commands keep their existing behavior.

## Filling missing values

Use `/impute` to choose a method at the prompt. Press Enter for the median, or specify the method and columns directly. **KNN fills numeric features only.** Select numeric measurements explicitly to keep identifiers such as `employee_id` out of the calculation. For text fields, choose `mode` if there is a unique most frequent value, or use `constant` with a label such as `Unknown`.

The bundled CSV has one missing salary and one missing city. Run these commands one at a time in a session, confirming each preview with `y`. **Saving leaves the original file selected.** Open each result before continuing.

```text
/open examples/employees.csv
/impute --method knn --columns age salary experience --neighbors 3 --out-dir filled
/open filled/cleaned.csv
/impute --method constant --columns city --value Unknown --out-dir complete
/open complete/cleaned.csv
/analyze
```

The final profile shows zero missing values across all seven rows. The duplicate and extra spaces remain because this example only fills missing values.

### Why does `/clean` show `Preview {}`?

An empty preview means the command found no changes to apply. DataClean prints `No dataset written` and skips the save. By default, `/clean` trims whitespace and removes exact duplicates. Missing values, case variants, and outlier flags can still appear in the profile.

To fill missing values while cleaning, use `/clean --schema examples/schema.json` on the bundled CSV. For your own data, adapt [the example schema](examples/schema.json) to list protected keys, numeric columns for median fills, and categorical columns for mode fills.

## Removing missing data

| Interactive command | Effect |
| --- | --- |
| `/dropna` | Remove rows missing any value. |
| `/dropna --columns city department` | Remove a row if either field is missing. |
| `/dropna --threshold 50` | Remove columns with at least 50% missing values. |

Use a percentage greater than 0 and up to 100. With a threshold, `--columns` limits the columns eligible for removal. `--protect` excludes a column from checks. This command counts nulls, empty CSV fields, floating-point NaN and the text `NaN` (ignoring case and surrounding spaces) as missing. Literal `NA` stays unchanged.

Review the preview and confirm to save a new run. The source stays unchanged. A trusted pipeline fitted with a threshold removes the same columns on future inputs. For a one-shot preview, run `dataclean dropna examples/employees.csv --dry-run`.

## Standalone commands

Each example that saves a run needs a fresh output directory. If you already created `filled` in the interactive walkthrough, skip the KNN command and reuse that result.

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

In a session, use `/ai --keep-rows` to review fills without deleting records. The CLI infers numeric features for AI cleaning when no schema is supplied. Use the local column guide to refer to fields, e.g. "Fill c4 with the median." For row removal, use `/ai` and request "Drop rows with missing values." The agent can select `dropna` as a standalone operation. Review the affected fields and remaining row count before saving. Use `/dropna --dry-run` for a local preview without an API call.

Review the outbound summary. c0 is the first column. Instructions go to the provider along with numeric counts and opaque IDs. Keep sensitive details out of instructions. Up to two paid generation calls for a cleaning request. Use flags for hard constraints. A provider failure stops the run.

## Operating notes

- Use a different output folder for each run. An empty cleaning plan without PCA produces no dataset. Dry runs can save plans. apply verifies the same input hash and operation counts. Treat plan files as editable proposals, never as authenticated records. Confirm protections again with --protect and --keep-rows.
- --auto only trims eligible text. Regular clean proposes exact duplicate removal and trimming. Add the example-style schema for median and unique mode. Manual selection uses space-separated numbers. Only select one fill method per column. Mode ties stop simulation. Outliers and range violations are flags only.
- Explicit --method choices are mean, median, mode, constant and knn. Specify --columns when targeting a subset. The same list controls PCA input if combined. Automatic numeric inference can mistake codes for features. A constant is stored in the plan. Text stays text in CSV. Floating-point calculations may lose precision on large numbers.
- PCA standardizes selected features. Scores follow cleaned row order and are stored separately. Use --variance for a fraction strictly between zero and one or --components for an integer. Check audit.json for explained variance. Transform outputs have a provenance record instead of a replayable fitting plan.
- Use UTF-8 comma-separated input. Empty CSV fields are missing. Literal NA remains text. File formatting may change. Inspect untrusted CSV as text before opening in spreadsheet software. In-memory processing suits modest data. Use a local filesystem. Tested on Linux with Python 3.12 and mocked OpenRouter. Windows, macOS and live API calls remain unverified.

## Running tests

With the test dependencies installed, run `python -m pytest -q` in the activated environment. On Windows, use `.\.venv\Scripts\python.exe -m pytest -q`.
