"""Drive actual desktop widgets and poll the worker through the normal Tk event loop."""

import json
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

from flight_analyzer.desktop import launch


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


def wait_for(root, condition):
    deadline = time.monotonic() + 25
    while not condition():
        root.update()
        if time.monotonic() > deadline:
            raise AssertionError("Timed out waiting for a desktop action")
        time.sleep(0.01)
    root.update()


def test_native_desktop_actions(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, messagebox, simpledialog, ttk

    try:
        probe = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    probe.destroy()
    from openpyxl import Workbook

    first = tmp_path / "alpha.csv"
    first.write_text("time,ground_speed,altitude\n0,5,10\n5,8,12\n")
    broken = tmp_path / "broken.csv"
    broken.write_text("time,ground_speed,altitude\n0,5,10\n-1,9,0\n")
    second = tmp_path / "bravo.xlsx"
    book = Workbook()
    book.active.title = "Notes"
    sheet = book.create_sheet("Telemetry")
    sheet.append(["time", "ground_speed", "altitude"])
    sheet.append([0, 12, 0])
    sheet.append([5, 28, 30])
    book.save(second)
    book.close()
    work = tmp_path / "catalog"
    dest = tmp_path / "flight.json"
    notices, opened = [], []
    selection = [str(first), str(broken), str(second)]
    monkeypatch.setattr(filedialog, "askopenfilenames", lambda **kw: selection)
    monkeypatch.setattr(simpledialog, "askstring", lambda *args, **kw: "Telemetry")
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **kw: str(dest))

    def choose_file(**kwargs):
        if kwargs["title"] == "Open a completed benchmark":
            return str(Path(__file__).resolve().parents[1] / "experiments" / "benchmark.json")
        return str(tmp_path / "example-model.joblib")

    monkeypatch.setattr(filedialog, "askopenfilename", choose_file)
    monkeypatch.setattr(messagebox, "showerror", lambda title, text, **kw: notices.append(text))
    monkeypatch.setattr("flight_analyzer.desktop.webbrowser.open", lambda uri: opened.append(uri))

    def perform(root):
        try:
            root.update()
            widgets = list(descendants(root))
            buttons = {b.cget("text"): b for b in widgets if isinstance(b, ttk.Button)}
            tree = next(w for w in widgets if isinstance(w, ttk.Treeview))
            query = next(w for w in widgets if isinstance(w, ttk.Entry))

            def labels():
                return [
                    str(root.getvar(w.cget("textvariable")))
                    for w in widgets
                    if isinstance(w, ttk.Label) and w.cget("textvariable")
                ]

            def click(name):
                buttons[name].invoke()
                root.update()

            click("Inspect flight")
            assert "Select one flight to inspect or export" in labels()
            click("Compare flights")
            assert "Import a recording first" in labels()
            click("Import recordings")
            assert buttons["Export"].instate(["disabled"])
            wait_for(root, lambda: buttons["Import recordings"].instate(["!disabled"]))
            assert notices and "broken.csv" in notices[0]
            assert tree.get_children() == ("alpha", "bravo")
            query.insert(0, "RaVo")
            assert tree.get_children() == ("bravo",)
            query.delete(0, "end")
            tree.selection_set("alpha")
            click("Inspect flight")
            wait_for(root, lambda: len(opened) == 1)
            assert tree.selection() == ("alpha",)
            click("Export")
            wait_for(root, lambda: buttons["Export"].instate(["!disabled"]))
            assert dest.exists() and json.loads(dest.read_text())["flight_id"] == "alpha"
            assert any(dest.name in text for text in labels())
            tree.selection_set(["alpha", "bravo"])
            click("Compare flights")
            wait_for(root, lambda: len(opened) == 2)
            click("Model evaluation")
            wait_for(root, lambda: len(opened) == 3)
            html = [
                Path(url2pathname(urlparse(uri).path)).read_text(encoding="utf-8") for uri in opened
            ]
            assert all(
                expected in output
                for expected, output in zip(
                    ["alpha", "Historical flight comparison", "Model evaluation"], html, strict=True
                )
            )
            click("Choose model")
            assert "Model: example-model.joblib" in labels()
            assert len(notices) == 1
        finally:
            root.destroy()

    monkeypatch.setattr(tk.Tk, "mainloop", perform)
    launch(work)
