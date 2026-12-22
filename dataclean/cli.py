import argparse
import csv
import json
import os
import sys
from pathlib import Path

import joblib
from rich.console import Console
from rich.table import Table

from . import ai
from .engine import Pipeline, Schema, check, features, load, pl, profile
from .publish import publish

console = Console(markup=False, highlight=False)
methods = ["mean", "median", "mode", "constant", "knn"]


def confirm(question):
    if input(question + " [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit(5)


def parser():
    p = argparse.ArgumentParser(
        prog="dataclean",
        description="Profile, preview and clean CSV or Parquet locally.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor").add_argument("--ai", action="store_true")
    for cmd in ["analyze", "clean", "impute", "pca", "apply", "transform"]:
        q = sub.add_parser(cmd)
        q.add_argument("path", type=Path)
        if cmd == "transform":
            q.add_argument("--trusted-pipeline", type=Path, required=True)
            q.add_argument("--out-dir", type=Path)
            continue
        if cmd != "apply":
            q.add_argument("--schema", type=Path)
        if cmd == "analyze":
            q.add_argument("--json", action="store_true")
            continue
        q.add_argument("--out-dir", type=Path)
        q.add_argument("--dry-run", action="store_true")
        q.add_argument("--protect", action="append", default=[])
        q.add_argument("--keep-rows", action="store_true")
        if cmd == "apply":
            q.add_argument("--plan", type=Path, required=True)
            continue
        q.add_argument("--save-plan", type=Path)
        q.add_argument("--columns", nargs="+", help="Numeric features for KNN and PCA")
        q.add_argument("--method", choices=methods)
        q.add_argument("--value")
        q.add_argument("--neighbors", type=int, default=5)
        g = q.add_mutually_exclusive_group()
        g.add_argument("--components", type=int)
        g.add_argument("--variance", type=float)
        g = q.add_mutually_exclusive_group()
        for flag in ["auto", "offline", "ai", "manual"]:
            g.add_argument("--" + flag, action="store_true")
        q.add_argument("--instruction", default="")
    return p


def display(p):
    table = Table(title=f"{p['rows']} rows · {p['duplicates']} exact repeats")
    for h in [
        "Field",
        "Missing",
        "Padding",
        "IQR flags",
        "Range flags",
        "Case variants",
    ]:
        table.add_column(h)
    for c, v in p["columns"].items():
        table.add_row(
            ascii(c),
            *(
                str(v.get(k, 0))
                for k in [
                    "missing",
                    "trim",
                    "outliers",
                    "outside_range",
                    "case_variants",
                ]
            ),
        )
    console.print(table)


def run(a):
    if a.command == "doctor":
        if a.ai:
            confirm("Send synthetic test to OpenRouter? API charges may apply")
            r = ai.Response.model_validate_json(ai.request({"allowed": []}))
            check(not r.selections, "Invalid synthetic selection")
        print("Checks passed")
        return
    df, digest = load(a.path)
    replay = a.command == "apply"
    old = json.loads(a.plan.read_text(encoding="utf8")) if replay else {}
    if replay:
        check(
            old["version"] == 1 and digest == old["sha256"],
            "Stale plan or wrong source",
        )
    schema = (
        Schema.model_validate(old["schema"])
        if replay
        else Schema.model_validate_json(a.schema.read_bytes())
        if getattr(a, "schema", None)
        else Schema()
    )
    before = profile(df, schema)
    if getattr(a, "json", False):
        print(json.dumps(before))
        return
    display(before)
    if a.command == "analyze":
        return
    dst = a.out_dir or a.path.with_name(a.path.stem + "_run")
    if a.command == "transform":
        confirm(
            "Loading a joblib file can run code. Only continue with your own trusted file. Transform and publish?"
        )
        pipe = joblib.load(a.trusted_pipeline)
        result, scores, counts = pipe.run(df, False)
        plan = dict(source=digest, transform_only=True)
        audit = dict(before=before, after=profile(result, schema), changes=counts)
        publish(dst, a.path.suffix.lower(), result, scores, plan, audit, pipe)
        print("Saved", dst)
        return
    if replay:
        for name in [
            "columns",
            "method",
            "value",
            "neighbors",
            "components",
            "variance",
        ]:
            setattr(a, name, old[name])
        a.keep_rows |= old["keep_rows"]
        a.protect += old["protect"]
        a.auto = a.ai = a.manual = False
        a.save_plan = None
        a.instruction = ""
    cmd = old["command"] if replay else a.command
    check(cmd in ["clean", "impute", "pca"], "Invalid plan")
    check(not a.instruction or a.ai, "Use --ai with --instruction")
    check(
        not a.auto
        or (
            cmd == "clean" and not a.method and not a.components and a.variance is None
        ),
        "Auto permits trimming only",
    )
    check(
        a.neighbors > 0 and (a.method is None or a.method in methods),
        "Invalid imputation options",
    )
    check(a.method != "constant" or a.value not in (None, ""), "Constant needs --value")
    check(
        a.variance is None or 0 < a.variance < 1,
        "Variance must be between 0 and 1 exclusive",
    )
    check(a.components is None or a.components > 0, "Choose positive components")
    if cmd == "pca" and a.components is None and a.variance is None:
        a.variance = 0.95
    protected = set(schema.keys + a.protect)
    cols = a.columns or features(df, schema, protected)
    check(
        protected <= set(df.columns)
        and set(cols) <= set(df.columns) - protected
        and len(set(cols)) == len(cols),
        "Check protected and feature columns",
    )
    ops = {}
    if cmd == "clean" and before["duplicates"] and not a.keep_rows:
        ops["deduplicate"] = None
    for i, (c, v) in enumerate(before["columns"].items()):
        if c in protected:
            continue
        if cmd == "clean" and v["trim"]:
            ops[f"trim:c{i}"] = c
        if (not v["missing"] and not (a.method and cmd == "impute")) or (
            cmd == "pca" and not a.method
        ):
            continue
        choices = []
        if a.method:
            if (c in cols or (not a.columns and a.method in ["mode", "constant"])) and (
                v["missing"] or a.method in ["mean", "median", "knn"]
            ):
                choices = [a.method]
        elif c in cols and (schema.numeric or a.columns or cmd == "impute"):
            choices = ["median", "mean", "knn"] if a.ai or a.manual else ["median"]
        elif c in schema.categorical and cmd != "pca":
            choices = ["mode"]
        for m in choices:
            ops[f"{m}:c{i}"] = c
    allowed = list(ops)
    attempts = 0
    if a.ai:
        print("Local column guide", ascii(dict(enumerate(df.columns))))
        payload = dict(
            allowed=allowed,
            instruction=a.instruction,
            columns={
                f"c{i}": dict(v, feature=c in cols)
                for i, (c, v) in enumerate(before["columns"].items())
            },
        )
        print(json.dumps(payload, indent=2))
        confirm(
            "Send this summary and instruction to OpenRouter? API charges may apply"
        )
    elif a.manual:
        for i, (key, c) in enumerate(ops.items()):
            print(i + 1, key, ascii(c))
        indices = [
            int(x)
            for x in input("Select operation numbers separated by spaces: ").split()
        ]
        check(all(1 <= i <= len(allowed) for i in indices), "Unknown operation")
        selected = [allowed[i - 1] for i in indices]
    elif replay:
        selected = old["selected"]
    else:
        selected = [k for k in ops if not a.auto or k.startswith("trim:")]
    while True:
        attempts += 1
        try:
            if a.ai:
                response = ai.Response.model_validate_json(ai.request(payload))
                selected = [x.id for x in response.selections]
                for x in response.selections:
                    print(ascii(x.id), ascii(x.reason))
            check(
                set(selected) <= set(ops) and len(set(selected)) == len(selected),
                "Unknown or repeated operation",
            )
            chosen = {k: v for k, v in ops.items() if k in selected}
            fills = [
                v
                for k, v in chosen.items()
                if not k.startswith("trim:") and v is not None
            ]
            check(len(set(fills)) == len(fills), "Choose one fill per column")
            pipe = Pipeline(
                chosen, cols, a.value, a.neighbors, a.components or a.variance
            )
            result, scores, counts = pipe.run(df)
            base = df.unique(maintain_order=True) if "deduplicate" in chosen else df
            check(
                result.shape == base.shape
                and result.schema == df.schema
                and all(
                    base[c].equals(result[c])
                    for c in df.columns
                    if c not in chosen.values()
                ),
                "Unexpected change",
            )
            break
        except ValueError:
            if not a.ai or attempts >= 2:
                raise
            payload["error"] = "invalid_selection_or_simulation"
            print("Retrying once from the original snapshot")
    plan = dict(
        version=1,
        command=cmd,
        sha256=digest,
        schema=schema.model_dump(),
        selected=list(chosen),
        changes=counts,
        **{
            k: getattr(a, k)
            for k in [
                "columns",
                "method",
                "value",
                "neighbors",
                "components",
                "variance",
                "keep_rows",
                "protect",
            ]
        },
    )
    if replay:
        check(counts == old["changes"], "Plan counts changed")
    after = profile(result, schema)
    print("Preview", json.dumps(counts), "Rows remaining", result.height)
    for c in dict.fromkeys(chosen.values()):
        if c is not None:
            mask = base[c].ne_missing(result[c])
            print(
                "Examples",
                ascii(c),
                ascii(
                    list(
                        zip(
                            base[c].filter(mask).head(3), result[c].filter(mask).head(3)
                        )
                    )
                ),
            )
    if scores is not None:
        print(
            "PCA features",
            ascii(cols),
            "Variance",
            pipe.pca.explained_variance_ratio_,
            "Cumulative",
            pipe.pca.explained_variance_ratio_.cumsum(),
        )
    skipped = [k for k in allowed if k not in chosen]
    if skipped:
        print("Skipped", skipped)
    if a.save_plan:
        with a.save_plan.open("x", encoding="utf8") as f:
            json.dump(plan, f, indent=2)
    if a.dry_run or (not chosen and scores is None):
        print("No dataset written")
        return
    if not a.auto:
        confirm("Apply this preview and save a new run?")
    audit = dict(
        before=before,
        after=after,
        changes=counts,
        skipped=skipped,
        attempts=attempts,
        source_sha256=digest,
        model=os.getenv("DATACLEAN_MODEL", "google/gemini-2.5-flash-lite")
        if a.ai
        else None,
    )
    publish(dst, a.path.suffix.lower(), result, scores, plan, audit, pipe)
    print("Saved", dst)


def main():
    try:
        args = sys.argv[1:]
        if not args and sys.stdin.isatty():
            path = input("CSV or Parquet path: ").strip('"')
            mode = input("Mode [offline/auto/manual/ai/impute/pca]: ") or "offline"
            args = (
                [mode, path]
                if mode in ["impute", "pca"]
                else ["clean", path, "--" + mode]
            )
            if mode == "ai":
                args += ["--instruction", input("Cleaning instructions: ")]
            if mode == "impute":
                m = input("mean/median/mode/knn/constant: ")
                args += ["--method", m]
                if m == "constant":
                    args += ["--value", input("Fill value: ")]
        run(parser().parse_args(args))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except EOFError:
        raise SystemExit(5)
    except ai.ProviderError as e:
        print(e, file=sys.stderr)
        raise SystemExit(3)
    except OSError as e:
        print(ascii(str(e)), file=sys.stderr)
        raise SystemExit(1)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        csv.Error,
        pl.exceptions.PolarsError,
    ) as e:
        print("Validation failed:", ascii(str(e))[:350], file=sys.stderr)
        raise SystemExit(4)
