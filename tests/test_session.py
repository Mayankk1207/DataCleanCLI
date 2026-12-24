import sys

from dataclean import cli, session


def interact(monkeypatch, *lines):
    answers = iter(lines)
    monkeypatch.setattr(sys, "argv", ["dataclean"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    cli.main()


def test_continuous_session(tmp_path, monkeypatch, capsys):
    path = tmp_path / "my data.csv"
    path.write_text("city\n Delhi \n")
    choices = iter([str(path), None])
    monkeypatch.setattr(session, "pick_file", lambda: next(choices))
    interact(monkeypatch, "/open", "/clean", "n", "/open", "/bad",
             "/clean --bogus", "/analyze", "/exit")
    output = capsys.readouterr()
    assert "Cancelled" in output.out
    assert "unrecognized arguments" in output.err
    assert output.out.count("1 rows") == 2
    assert not (tmp_path / "my data_run").exists()


def test_no_picker(tmp_path, monkeypatch, capsys):
    def unavailable():
        raise OSError

    monkeypatch.setattr(session, "pick_file", unavailable)
    path = tmp_path / "my data.csv"
    path.write_text("city\n Delhi \n")
    interact(monkeypatch, "", f'"{path}"', "/clean --dry-run", "/exit")
    out = capsys.readouterr().out
    assert "Picker unavailable" in out
    assert "No dataset written" in out


def test_wsl_picker(monkeypatch):
    monkeypatch.setattr(session.platform, "release", lambda: "microsoft-WSL2")
    monkeypatch.setattr(session.shutil, "which", lambda name: name)

    def output(args, encoding):
        if args[0] == "powershell.exe":
            return "C:\\my data.csv\r\n"
        assert args == ["wslpath", "-u", "C:\\my data.csv"]
        return "/mnt/c/my data.csv\n"

    monkeypatch.setattr(session.subprocess, "check_output", output)
    assert session.pick_file() == "/mnt/c/my data.csv"


def test_dropna_session(tmp_path, monkeypatch, capsys):
    path = tmp_path / "input.csv"
    path.write_text("id,city\n1,\n2,Delhi\n")
    interact(monkeypatch, str(path), "/dropna --columns city --dry-run", "/exit")
    assert '"rows_removed": 1' in capsys.readouterr().out
    assert not (tmp_path / "input_run").exists()


def test_browse_destination(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    source.write_text("city\n Delhi \n")
    folder = tmp_path / "saved runs"
    folder.mkdir()

    def browse(*, folder):
        assert folder
        return str(tmp_path / "saved runs")

    monkeypatch.setattr(session, "pick_file", browse)
    interact(monkeypatch, str(source), "/clean", "y", "/browse", "/exit")
    run = folder / "input_run"
    assert (run / "cleaned.csv").read_text() == "city\nDelhi\n"
    assert (run / "audit.json").exists()
    assert not (tmp_path / "input_run").exists()


def test_save_choices(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    source.write_text("id,city\n1,\n2,Delhi\n")
    custom = tmp_path / "my run"
    interact(monkeypatch, str(source), "/dropna", "y", "/cancel",
             "/dropna", "y", str(custom), "/exit")
    assert (custom / "cleaned.csv").exists()
    assert not (tmp_path / "input_run").exists()
    interact(monkeypatch, str(source), "/dropna", "y", "",
             "/dropna", "y", "", "", "/exit")
    assert (tmp_path / "input_run/cleaned.csv").exists()
    assert (tmp_path / "input_run_2/cleaned.csv").exists()


def test_explicit_destination(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    source.write_text("city\n Delhi \n")
    interact(monkeypatch, str(source), f'/clean --out-dir "{tmp_path}/out"', "y", "/exit")
    assert (tmp_path / "out/cleaned.csv").exists()
