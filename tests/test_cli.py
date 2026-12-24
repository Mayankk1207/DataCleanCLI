import json
from pathlib import Path

import polars as pl
import pytest

from dataclean import ai, cli
from dataclean.engine import load


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    p = Path("d.csv")
    p.write_text(
        "id,city,x,y\n001, Delhi ,1,10\n001, Delhi ,1,10\n002,Delhi,,20\n003,,5,30\n004,Mumbai,6,40\n"
    )
    return p


def call(cmd):
    cli.run(cli.parser().parse_args(cmd.split()))


@pytest.mark.parametrize("method", ["mean", "median", "mode", "constant", "knn"])
def test_impute(data, method):
    call(f"impute d.csv --method {method} --columns x y --value 7")
    x = load(Path("d_run/cleaned.csv"))[0]["x"]
    assert x.null_count() == 0
    if method != "knn":
        assert float(x[2]) == dict(mean=3.25, median=3, mode=1, constant=7)[method]


def test_replay(data):
    raw = data.read_bytes()
    call("clean d.csv --dry-run --save-plan plan.json")
    assert not Path("d_run").exists()
    call("apply d.csv --plan plan.json")
    assert data.read_bytes() == raw
    assert load(Path("d_run/cleaned.csv"))[0].height == 4
    with pytest.raises(FileExistsError):
        call("clean d.csv --auto")
    data.write_bytes(raw + b"005,X,1,2\n")
    with pytest.raises(ValueError):
        call("apply d.csv --plan plan.json")


def test_auto(data):
    call("clean d.csv --auto")
    df = load(Path("d_run/cleaned.csv"))[0]
    assert df.height == 5 and df["id"][0] == "001" and df["city"][0] == "Delhi"


def test_pca(data):
    call("pca d.csv --columns x y --method median --variance 0.95")
    audit = json.loads(Path("d_run/audit.json").read_text())
    assert audit["pca"]["cumulative"][-1] >= 0.95
    call(
        "transform d.csv --trusted-pipeline d_run/preprocessing_pipeline.joblib --out-dir replay"
    )
    assert (
        Path("replay/pca_data.csv").read_bytes()
        == Path("d_run/pca_data.csv").read_bytes()
    )


def test_ai(data, monkeypatch):
    calls = []

    def fake(payload):
        assert "Delhi" not in json.dumps(payload) and "city" not in json.dumps(payload)
        calls.append(1)
        return json.dumps(
            {
                "selections": [
                    {
                        "id": "deduplicate" if len(calls) == 1 else "trim:c1",
                        "reason": "test",
                    }
                ]
            }
        )

    monkeypatch.setattr(ai, "request", fake)
    call("clean d.csv --ai --keep-rows")
    assert len(calls) == 2 and load(Path("d_run/cleaned.csv"))[0].height == 5


def test_bad_ai(data, monkeypatch):
    monkeypatch.setattr(ai, "request", lambda payload: "garbage")
    with pytest.raises(ValueError):
        call("clean d.csv --ai")
    assert not Path("d_run").exists()


def test_parquet(data):
    pl.DataFrame({"a": [" a ", "b"], "b": [1, None]}).write_parquet("test.parquet")
    call("clean test.parquet --auto")
    assert pl.read_parquet("test_run/cleaned.parquet")["a"][0] == "a"


def test_decline(data, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    with pytest.raises(SystemExit):
        call("clean d.csv")
    assert not Path("d_run").exists()


def test_protect(data):
    call("clean d.csv --protect city --keep-rows")
    assert not Path("d_run").exists()


def test_http(data, monkeypatch):
    import httpx

    client = httpx.Client

    def reply(req):
        assert req.headers["Authorization"] == "Bearer fake"
        if req.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "demo", "supported_parameters": ["structured_outputs"]}
                    ]
                },
            )
        assert req.url.path == "/api/v1/chat/completions"
        body = json.loads(req.content)
        schema = body["response_format"]["json_schema"]["schema"]
        ids = schema["$defs"]["Selection"]["properties"]["id"]["enum"]
        assert ids == json.loads(body["messages"][1]["content"])["allowed"]
        assert "c1" not in ids
        assert b"Delhi" not in req.content
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"selections":[]}'}}]}
        )

    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    monkeypatch.setenv("DATACLEAN_MODEL", "demo")
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(reply), **kw)
    )
    call("clean d.csv --ai")


def test_unseen(data):
    call("impute d.csv --method median --columns x")
    data.write_text("id,city,x,y\n009,D,,0\n010,M,999,2\n")
    call(
        "transform d.csv --trusted-pipeline d_run/preprocessing_pipeline.joblib --out-dir new"
    )
    assert float(load(Path("new/cleaned.csv"))[0]["x"][0]) == 3


@pytest.mark.parametrize("body", ["a,a\n1,2\n", "a,b\n1\n", ""])
def test_invalid(data, body):
    data.write_text(body)
    with pytest.raises(ValueError):
        call("clean d.csv --auto")


def test_dropna_rows(data):
    data.write_text("id,city,x\n1,,2\n2,Delhi,NaN\n3,,\n4,NA,4\n")
    call("dropna d.csv --columns city --dry-run --save-plan plan.json")
    assert not Path("d_run").exists()
    call("apply d.csv --plan plan.json")
    assert load(Path("d_run/cleaned.csv"))[0]["id"].to_list() == ["2", "4"]
    call("dropna d.csv --out-dir complete")
    assert load(Path("complete/cleaned.csv"))[0]["id"].to_list() == ["4"]


def test_dropna_threshold(data):
    data.write_text("id,city,x\n1,,2\n2,Delhi,NaN\n")
    call("dropna d.csv --threshold 50 --protect x")
    assert load(Path("d_run/cleaned.csv"))[0].columns == ["id", "x"]
    assert "Removed" in Path("d_run/data_quality_report.html").read_text()
    data.write_text("id,city,x\n1,Delhi,2\n")
    call("transform d.csv --trusted-pipeline d_run/preprocessing_pipeline.joblib --out-dir new")
    assert load(Path("new/cleaned.csv"))[0].columns == ["id", "x"]


def test_dropna_parquet(data):
    pl.DataFrame({"x": [1.0, None, float("nan")]}).write_parquet("p.parquet")
    call("dropna p.parquet")
    assert pl.read_parquet("p_run/cleaned.parquet")["x"].to_list() == [1.0]


@pytest.mark.parametrize("flags", ["--threshold 0", "--threshold 101", "--columns absent",
                                   "--threshold 50", "--columns city"])
def test_dropna_invalid(data, flags):
    data.write_text("city,x\n,1\n,\n")
    with pytest.raises(ValueError):
        call("dropna d.csv " + flags)
    assert not Path("d_run").exists()


def test_dropna_declined(data, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    with pytest.raises(SystemExit):
        call("dropna d.csv")
    assert not Path("d_run").exists()


def test_ai_missing_rows(data, monkeypatch):
    replies = iter(["c1", "dropna"])

    def request(payload):
        assert "dropna" in payload["allowed"]
        assert payload["dropna_columns"] == ["c1", "c2"]
        return json.dumps({"selections": [{"id": next(replies), "reason": "test"}]})

    monkeypatch.setattr(ai, "request", request)
    call("clean d.csv --ai --save-plan plan.json")
    assert load(Path("d_run/cleaned.csv"))[0].height == 3
    call("apply d.csv --plan plan.json --out-dir rerun")
    assert Path("rerun/cleaned.csv").read_bytes() == Path("d_run/cleaned.csv").read_bytes()


def test_ai_inferred_fill(data, monkeypatch):
    def request(payload):
        assert "dropna" not in payload["allowed"]
        assert "median:c2" in payload["allowed"]
        return '{"selections":[{"id":"median:c2","reason":"test"}]}'

    monkeypatch.setattr(ai, "request", request)
    call("clean d.csv --ai --keep-rows --dry-run --save-plan plan.json")
    call("apply d.csv --plan plan.json")
    result = load(Path("d_run/cleaned.csv"))[0]
    assert result.height == 5 and result["x"].null_count() == 0


def test_empty_ai_menu(data, monkeypatch):
    monkeypatch.setattr(ai, "request", lambda _: pytest.fail("Unexpected API call"))
    data.write_text("id,name\n1,\n2,Test\n")
    call("clean d.csv --ai --keep-rows")
    assert not Path("d_run").exists()
