"""Read one explicitly identified flight worksheet without evaluating Excel formulas."""

from typing import BinaryIO
from zipfile import BadZipFile

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException


def read_workbook(stream: BinaryIO, sheet: str | None) -> tuple[pd.DataFrame, str]:
    try:
        book = load_workbook(stream, read_only=True, data_only=False, keep_links=False)
    except (BadZipFile, InvalidFileException, KeyError, OSError) as exc:
        raise ValueError("Invalid Excel workbook") from exc
    try:
        names = [ws.title for ws in book.worksheets]
        if sheet is None:
            if len(names) != 1:
                raise ValueError(f"Choose one telemetry worksheet with --sheet from {names}")
            sheet = names[0]
        if sheet not in names:
            raise ValueError(f"Unknown worksheet {sheet!r}. Available sheets: {names}")
        rows = iter(book[sheet].iter_rows())
        header = [c.value for c in next(rows, ())]
        if (
            not header
            or any(not isinstance(c, str) or not c.strip() for c in header)
            or len(set(header)) != len(header)
        ):
            raise ValueError("Excel headers require unique, non-empty column names")
        records = []
        for number, row in enumerate(rows, 2):
            if any(c.data_type in ("f", "e") for c in row):
                raise ValueError(
                    f"Excel row {number} contains a formula or error. Supply recorded values."
                )
            records.append([c.value for c in row])
        return pd.DataFrame(records, columns=header), sheet
    finally:
        book.close()
