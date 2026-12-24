import ctypes
import errno
import html
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib

from .engine import check, load


def move_windows_drive(src, dst):
    # WSL's 9p mounts can reject RENAME_NOREPLACE. Directory.Move also
    # refuses existing destinations and keeps the staged run together.
    paths = [
        subprocess.check_output(["wslpath", "-w", str(p.absolute())], encoding="utf8").rstrip("\n")
        for p in (src, dst)
    ]
    if not all(len(p) >= 3 and p[1:3] == ":\\" for p in paths):
        raise OSError("Expected Windows drive paths")
    subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "$ErrorActionPreference = 'Stop'; "
            "$paths = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd()); "
            "[System.IO.Directory]::Move($paths[0], $paths[1])",
        ],
        input=json.dumps(paths).encode("ascii"),
        check=True,
        capture_output=True,
    )


def move(src, dst):
    if sys.platform.startswith("linux"):
        fn = ctypes.CDLL(None, use_errno=True).renameat2
        if fn(-100, os.fsencode(src), -100, os.fsencode(dst), 1):
            code = ctypes.get_errno()
            if code in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS) and (
                "microsoft" in platform.release().lower()
            ):
                try:
                    return move_windows_drive(src, dst)
                except (OSError, subprocess.SubprocessError) as exc:
                    raise OSError(
                        f"Cannot save to {dst}. Try --out-dir with a new folder under {Path.home()}"
                    ) from exc
            raise OSError(code, os.strerror(code), dst)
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
            if c not in audit["after"]["columns"]:
                rows += f'<tr><td>{html.escape(c)}</td><td colspan="5">Removed</td></tr>'
                continue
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
