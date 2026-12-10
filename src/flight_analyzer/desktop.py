"""Local desktop collection navigator. Analytical views use the same CLI and Plotly reports."""

from __future__ import annotations

import tempfile
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .history import FlightLibrary
from .simulation import PHASES


class Workspace:
    def __init__(self, directory: Path, model: Path | None = None):
        self.library = FlightLibrary(directory)
        self.model = model

    def command(self, *args: str) -> dict:
        from .cli import parser, run

        result = run(parser().parse_args(args))
        if not isinstance(result, dict):
            raise ValueError("Unexpected result from the desktop command")
        return result

    def model_args(self) -> list[str]:
        return ["--model", str(self.model)] if self.model else []

    def add(self, path: Path, sheet: str | None = None) -> dict:
        return self.command(
            "archive",
            str(path),
            str(self.library.directory),
            *self.model_args(),
            *(["--sheet", sheet] if sheet else []),
        )

    def report(self, flight_id: str, output: Path) -> None:
        (row,) = self.library.compare([flight_id])
        self.command(
            "report", str(self.library.directory / row["archive"]), str(output), *self.model_args()
        )

    def compare(
        self, ids: list[str], output: Path, baseline: str | None = None, phase: str | None = None
    ) -> None:
        args = [item for fid in ids for item in ("--flight-id", fid)]
        if not ids:
            raise ValueError("Select at least one flight")
        self.command(
            "compare",
            str(self.library.directory),
            *args,
            "--output",
            str(output),
            *(["--baseline", baseline] if baseline else []),
            *(["--phase", phase] if phase else []),
        )

    def new_output(self) -> Path:
        """Keep separately opened reports stable while a user continues to browse."""
        location = self.library.directory / "reports"
        location.mkdir(exist_ok=True)
        return Path(tempfile.mkdtemp(dir=location)) / "analysis.html"


def launch(directory: Path, model: Path | None = None) -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog, ttk
    except ImportError as exc:
        raise ValueError("Install the Tk desktop component for your Python distribution") from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError(
            "A graphical desktop session is required for flight-intel desktop"
        ) from exc
    workspace = Workspace(directory, model)
    root.title("Flight Path Analyzer | Flight library")
    root.geometry("1080x590")
    root.minsize(760, 420)
    worker = ThreadPoolExecutor(max_workers=1)
    content = ttk.Frame(root, padding=16)
    content.pack(fill="both", expand=True)
    ttk.Label(content, text="Flight library", font=("TkDefaultFont", 18, "bold")).pack(anchor="w")
    ttk.Label(content, text=str(directory.resolve())).pack(anchor="w", pady=(2, 10))
    tools = ttk.Frame(content)
    tools.pack(fill="x")
    bar = ttk.Frame(content)
    bar.pack(fill="x", pady=12)
    query = tk.StringVar()
    phase_filter = tk.StringVar(value="All phases")
    status = tk.StringVar()
    model_name = tk.StringVar(value=f"Model: {model.name}" if model else "Phase rules")
    ttk.Label(bar, text="Filter flights").pack(side="left")
    ttk.Entry(bar, textvariable=query, width=34).pack(side="left", padx=6)
    ttk.Label(bar, text="Phase").pack(side="left")
    ttk.Combobox(
        bar,
        textvariable=phase_filter,
        state="readonly",
        values=("All phases", *PHASES, "unknown", "unobserved"),
        width=14,
    ).pack(side="left", padx=6)
    ttk.Label(bar, textvariable=model_name).pack(side="right")
    grid = ttk.Frame(content)
    grid.pack(fill="both", expand=True)
    fields = {
        "flight_id": "Flight identifier",
        "aircraft_type": "Aircraft",
        "route": "Route",
        "source": "Source",
        "duration_s": "Duration (min)",
        "anomaly_events": "Events",
    }
    tree = ttk.Treeview(grid, columns=tuple(fields), show="headings", selectmode="extended")
    for field, label in fields.items():
        tree.heading(field, text=label)
        tree.column(field, width=180 if field == "flight_id" else 100)
    scroll = ttk.Scrollbar(grid, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    tree.pack(fill="both", expand=True)
    ttk.Label(content, textvariable=status, wraplength=950).pack(anchor="w", pady=(8, 0))
    buttons: list[ttk.Button] = []
    busy = False

    def refresh(*_):
        selected = tree.selection()
        rows = workspace.library.search(
            phase=None if phase_filter.get() == "All phases" else phase_filter.get()
        )
        tree.delete(*tree.get_children())
        for row in rows:
            if (
                query.get().casefold()
                not in " ".join(str(row.get(k) or "") for k in list(fields)[:4]).casefold()
            ):
                continue
            values = [row.get(k) for k in fields]
            values[4] = f"{row['duration_s'] / 60:.1f}"
            tree.insert(
                "", "end", iid=row["flight_id"], values=["—" if v is None else v for v in values]
            )
        tree.selection_set([fid for fid in selected if tree.exists(fid)])
        if not busy:
            status.set(f"{len(tree.get_children())} flights in view")

    def task(label, action, open_path=None, saved_path=None):
        nonlocal busy
        if busy:
            return
        busy = True
        status.set(label)
        for button in buttons:
            button.state(["disabled"])
        pending = worker.submit(action)

        def poll():
            nonlocal busy
            if not pending.done():
                root.after(100, poll)
                return
            busy = False
            for button in buttons:
                button.state(["!disabled"])
            try:
                refresh()
                pending.result()
                if open_path:
                    webbrowser.open(open_path.resolve().as_uri())
                    status.set(str(open_path.resolve()))
                elif saved_path:
                    status.set(f"Exported {saved_path.resolve()}")
            except Exception as exc:
                status.set(str(exc))
                messagebox.showerror("Flight analysis", str(exc), parent=root)

        root.after(100, poll)

    def add():
        paths = filedialog.askopenfilenames(
            title="Import recorded flights",
            filetypes=[("Telemetry", "*.json *.csv *.parquet *.xlsx")],
        )
        items = []
        failures: list[str] = []
        for name in paths:
            sheet = None
            if name.lower().endswith(".xlsx"):
                from openpyxl import load_workbook

                try:
                    book = load_workbook(name, read_only=True)
                    names = book.sheetnames
                    book.close()
                except Exception as exc:
                    failures.append(f"{Path(name).name}: {exc}")
                    continue
                if len(names) > 1:
                    sheet = simpledialog.askstring(
                        "Worksheet", "Worksheet name (" + ", ".join(names) + ")", parent=root
                    )
                    if sheet is None:
                        return
            items.append((Path(name), sheet))

        def import_items():
            for path, worksheet in items:
                try:
                    workspace.add(path, worksheet)
                except (OSError, ValueError) as exc:
                    failures.append(f"{path.name}: {exc}")
            if failures:
                count = len(paths) - len(failures)
                raise ValueError(
                    f"Imported {count} of {len(paths)} recordings.\n" + "\n".join(failures)
                )

        if paths:
            task("Importing recordings…", import_items)

    def select_model():
        name = filedialog.askopenfilename(
            title="Open a trusted local model", filetypes=[("Trusted model", "*.joblib")]
        )
        if name:
            workspace.model = Path(name)
            model_name.set("Model: " + workspace.model.name)

    def report(save=False):
        ids = tree.selection()
        if len(ids) != 1:
            status.set("Select one flight to inspect or export")
            return
        if save:
            name = filedialog.asksaveasfilename(
                title="Export flight analysis",
                defaultextension=".pdf",
                filetypes=[
                    ("PDF", "*.pdf"),
                    ("HTML", "*.html"),
                    ("CSV", "*.csv"),
                    ("JSON", "*.json"),
                ],
            )
            if not name:
                return
            output = Path(name)
        else:
            output = workspace.new_output()
        task(
            "Analyzing flight…",
            lambda: workspace.report(ids[0], output),
            None if save else output,
            output if save else None,
        )

    def compare():
        ids = list(tree.selection()) or list(tree.get_children())
        if not ids:
            status.set("Import a recording first")
            return
        baseline = None
        if len(ids) == 1:
            baseline = ids[0]
            ids = list(tree.get_children())
        phase = phase_filter.get() if phase_filter.get() != "All phases" else None
        output = workspace.new_output()
        task(
            "Comparing historical flights…",
            lambda: workspace.compare(ids, output, baseline, phase),
            output,
        )

    def performance():
        name = filedialog.askopenfilename(
            title="Open a completed benchmark", filetypes=[("Benchmark JSON", "*.json")]
        )
        if name:
            output = workspace.new_output()
            task(
                "Rendering model evaluation…",
                lambda: workspace.command("performance", name, str(output)),
                output,
            )

    for label, callback in [
        ("Import recordings", add),
        ("Choose model", select_model),
        ("Inspect flight", report),
        ("Export", lambda: report(True)),
        ("Compare flights", compare),
        ("Model evaluation", performance),
    ]:
        button = ttk.Button(tools, text=label, command=callback)
        button.pack(side="left", padx=(0, 6))
        buttons.append(button)
    tree.bind("<Double-1>", lambda _: report())
    tree.bind("<Return>", lambda _: report())
    query.trace_add("write", refresh)
    phase_filter.trace_add("write", refresh)
    refresh()
    try:
        root.mainloop()
    finally:
        worker.shutdown(wait=True)
