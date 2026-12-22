import ctypes
import html
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import joblib

from .engine import check, load


def move(src, dst):
    if sys.platform.startswith("linux"):
        fn = ctypes.CDLL(None, use_errno=True).renameat2
        if fn(-100, os.fsencode(src), -100, os.fsencode(dst), 1):
            raise OSError(ctypes.get_errno(), "Cannot publish to destination")
    elif os.name == "nt":
        os.rename(src, dst)
    elif sys.platform == "darwin":
        if ctypes.CDLL(None).renamex_np(os.fsencode(src), os.fsencode(dst), 4):
            raise OSError("Cannot publish to destination")
    else:
        raise OSError("Unsupported filesystem publication platform")


def publish(dst, ext, df, scores, plan, audit, pipe):
    if dst.exists():
        raise FileExistsError(f"Choose a new output directory. {dst} exists")
    stage = Path(tempfile.mkdtemp(dir=dst.parent))
    try:
        data = stage / ("cleaned" + ext)
        if ext == ".csv":
            df.write_csv(data)
        else:
            df.write_parquet(data)
        reread, digest = load(data)
        check(
            df.schema == reread.schema and df.equals(reread),
            "Export verification failed",
        )
        audit["output_sha256"] = digest
        if scores is not None:
            scores.write_csv(stage / "pca_data.csv")
            import polars as pl

            check(
                pl.read_csv(stage / "pca_data.csv").equals(scores),
                "PCA export mismatch",
            )
            ratios = pipe.pca.explained_variance_ratio_
            audit["pca"] = dict(
                features=pipe.cols,
                variance=ratios.tolist(),
                cumulative=ratios.cumsum().tolist(),
            )
        for name, obj in [("plan", plan), ("audit", audit)]:
            (stage / (name + ".json")).write_text(
                json.dumps(obj, indent=2, allow_nan=False), encoding="utf8"
            )
        joblib.dump(pipe, stage / "preprocessing_pipeline.joblib", compress=3)
        rows = ""
        for c, b in audit["before"]["columns"].items():
            a = audit["after"]["columns"][c]
            rows += (
                f"<tr><td>{html.escape(c)}</td>"
                + "".join(
                    f"<td>{b.get(k, 0)} → {a.get(k, 0)}</td>"
                    for k in ["missing", "trim", "outliers", "outside_range"]
                )
                + "</tr>"
            )
        report = f"""<!doctype html><meta charset=utf-8><title>DataClean report</title>
<style>body{{font:16px system-ui;color:#143442;margin:6%}}td,th{{padding:12px;border-bottom:1px solid #ddd;text-align:left}}th{{background:#e1f5ee}}pre{{white-space:pre-wrap}}</style>
<h1>DataClean AI</h1><p>Before → After · Rows {audit["before"]["rows"]} → {df.height} · Duplicates {audit["before"]["duplicates"]} → {audit["after"]["duplicates"]}</p>
<table><tr><th>Column<th>Missing<th>Padding<th>IQR flags<th>Range flags</tr>{rows}</table>
<h2>Operations and PCA</h2><pre>{html.escape(json.dumps(dict(changes=audit["changes"], pca=audit.get("pca")), indent=2))}</pre>"""
        (stage / "data_quality_report.html").write_text(report, encoding="utf8")
        move(stage, dst)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
