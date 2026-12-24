import platform
import shlex
import shutil
import subprocess
from pathlib import Path, PureWindowsPath

from rich.panel import Panel
from rich.table import Table
from rich.text import Text


LOGO = """\
       ⢠⣾⣿⣿⣷⡶⠦
  ⢀⣴⠃ ⢰⣿⣿⡿⠋⠁ ⢀⣀⣀⣀⡀
 ⣰⣿⣿  ⣿⣿⡿⠁⢀⣴⣿⣿⣿⣿⣿⣿⣆
 ⢿⣿⣿⡆ ⢹⣿⡇⠠⠿⠟⠛⠉⠉⠉⠛⠿⣿⡆
 ⠈⢿⣿⣿⣦⡀⠙    ⢺⣿⣶⣦⣄ ⠈⠳
⢦⡀ ⠙⠻⠿⣿⡧    ⣄⠈⠻⣿⣿⣷⡀
⠸⣿⣶⣤⣀⣀⣀⣤⣴⣶⠂⢸⣿⣇ ⠸⣿⣿⣷
 ⠹⣿⣿⣿⣿⣿⣿⠟⠁⢀⣾⣿⣿  ⣿⣿⠏
  ⠈⠉⠉⠉⠁ ⢀⣠⣾⣿⣿⠇ ⢠⠟⠁
      ⠲⠾⢿⣿⣿⡿⠃
"""

WINDOWS_PICKER = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
"""
WINDOWS_FOLDER = """
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = 'Choose where to save the new DataClean run folder'
if ($dialog.ShowDialog() -eq 'OK') { $dialog.SelectedPath }
"""
WINDOWS_FILE = """
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Filter = 'Datasets (*.csv, *.parquet)|*.csv;*.parquet'
if ($dialog.ShowDialog() -eq 'OK') { $dialog.FileName }
"""


def local_path(name):
    if "microsoft" in platform.release().lower() and PureWindowsPath(name).is_absolute():
        name = subprocess.check_output(
            ["wslpath", "-u", name], encoding="utf8"
        ).rstrip("\n")
    return Path(name).expanduser()


def pick_file(*, folder=False):
    if "microsoft" in platform.release().lower() and shutil.which("powershell.exe"):
        script = WINDOWS_PICKER + (WINDOWS_FOLDER if folder else WINDOWS_FILE)
        path = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
            encoding="utf8",
        ).rstrip("\r\n")
        if not path:
            return None
        return str(local_path(path))

    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise OSError("Tkinter unavailable") from exc
    try:
        root = tk.Tk()
        try:
            root.withdraw()
            if folder:
                return filedialog.askdirectory(
                    parent=root, title="Choose where to save the run folder", mustexist=True
                )
            return filedialog.askopenfilename(
                parent=root,
                title="Open dataset",
                filetypes=[("Datasets", "*.csv *.parquet"), ("All files", "*")],
            )
        finally:
            root.destroy()
    except tk.TclError as exc:
        raise OSError("No desktop file picker available") from exc


def choose_destination(console, default):
    suggested = default
    while True:
        console.print("Where should I save this run?", style="bold bright_cyan")
        console.print("Enter to save in", repr(str(suggested)))
        console.print("/browse for a folder, type a path, or /cancel", style="dim")
        answer = input("› ").strip()
        if answer == "/cancel":
            raise SystemExit(5)
        if answer == "/browse":
            try:
                answer = pick_file(folder=True)
            except (OSError, subprocess.CalledProcessError, UnicodeError):
                console.print("Picker unavailable. Type a folder path instead.", style="yellow")
                continue
            if not answer:
                continue
        if answer:
            try:
                path = local_path(answer.strip("\"'"))
            except (OSError, subprocess.CalledProcessError, RuntimeError):
                console.print("Could not resolve that path.", style="yellow")
                continue
            suggested = path / default.name if path.is_dir() else path
        if not suggested.parent.is_dir():
            console.print("Choose an existing parent folder.", style="yellow")
            suggested = default
            continue
        if suggested.exists() or suggested.is_symlink():
            console.print("That run already exists. Choose a new name.", style="yellow")
            base = suggested
            number = 2
            while suggested.exists() or suggested.is_symlink():
                suggested = base.with_name(f"{base.name}_{number}")
                number += 1
            continue
        return suggested


def welcome(console):
    grid = Table.grid(padding=(0, 3))
    intro = Text()
    intro.append("DataClean AI", style="bold")
    intro.append("   /   local session\n\n", style="dim")
    intro.append("/open", style="bold bright_cyan")
    intro.append("   Browse CSV or Parquet\n", style="default")
    intro.append("        or paste a file path\n\n", style="dim")
    intro.append("/help", style="bold bright_cyan")
    intro.append("   Show commands\n", style="default")
    intro.append("/exit", style="bold bright_cyan")
    intro.append("   End session", style="default")
    if console.width >= 61 and console.height >= 19 and console.encoding.lower() == "utf-8":
        grid.add_column(vertical="middle")
        grid.add_column(vertical="middle")
        grid.add_row(Text(LOGO.rstrip(), style="cyan"), intro)
    else:
        grid.add_row(intro)
    console.print(Panel(grid, width=min(console.width, 72), border_style="bright_black", padding=(0, 2)))


def session(console, execute, methods):
    welcome(console)
    path = None
    while True:
        try:
            if path:
                console.print("  " + repr(str(path)), style="dim")
            console.print("› ", style="bold bright_cyan", end="")
            line = input("").strip()
            cmd = line.split(maxsplit=1)[0].lower() if line else ""
            if cmd in ("/exit", "exit", "quit", "/quit"):
                return
            if cmd in ("/help", "help", "?"):
                console.print(
                    "/open [path]   Browse or switch datasets\n"
                    "/analyze       Profile the selected file\n"
                    "/clean         Preview cleaning and confirm before saving\n"
                    "/manual        Choose operations by number\n"
                    "/auto          Trim and save without confirmation\n"
                    "/ai            Enter instructions and review before sending\n"
                    "/impute        Choose how to fill missing values\n"
                    "/dropna        Drop rows missing any value or use --columns city department\n"
                    "/dropna --threshold 50   Drop columns with at least 50% missing\n"
                    "/pca           Reduce numeric features\n"
                    "/exit          End session\n"
                    "Flags work too, e.g. /clean --dry-run or /clean --out-dir run2"
                )
                continue
            action = cmd.removeprefix("/")
            if action in ("analyze", "clean", "offline", "manual", "auto", "ai", "impute", "dropna", "pca"):
                if not path:
                    console.print("Choose a dataset with /open first.", style="yellow")
                    continue
                flags = shlex.split(line)[1:]
                if action in ("offline", "manual", "auto", "ai"):
                    flags.insert(0, "--" + action)
                    action = "clean"
                if "--ai" in flags and "--instruction" not in flags:
                    flags += ["--instruction", input("Cleaning instructions: ")]
                if action == "impute" and not flags:
                    method = input("/".join(methods) + " [median] ") or "median"
                    flags += ["--method", method]
                    if method == "constant":
                        flags += ["--value", input("Fill value: ")]
                execute([action, str(path), *flags], interactive=True)
                continue

            name = line[len(cmd):].strip() if cmd == "/open" else line
            if not name:
                try:
                    name = pick_file()
                except (OSError, subprocess.CalledProcessError, UnicodeError):
                    console.print("Picker unavailable. Paste a file path instead.", style="yellow")
                    continue
                if not name:
                    continue
            candidate = Path(name.strip("\"'")).expanduser()
            if candidate.suffix.lower() not in (".csv", ".parquet") or not candidate.is_file():
                console.print("Choose an existing CSV or Parquet file. /help lists commands.", style="yellow")
                continue
            path = candidate
            console.print("/analyze   /clean   /impute   /dropna   /pca   /help", style="cyan")
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        except SystemExit as exc:
            if exc.code in (5, 130):
                console.print("Cancelled.", style="yellow")
        except (ValueError, OSError, RuntimeError) as exc:
            console.print(ascii(str(exc)), style="yellow")
