"""Digital-twin CSV reader/writer and .npz simulation result cache."""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_KEY_VAL_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_.-]*),(.*)$")


@dataclass
class TwinCsv:
    """Parsed representation of a digital-twin CSV file."""

    columns: list[str]
    data: dict[str, np.ndarray]
    title: str | None = None
    notes: list[str] = field(default_factory=list)
    top_meta: dict[str, str] = field(default_factory=dict)
    bottom_meta: dict[str, str] = field(default_factory=dict)

    @property
    def meta(self) -> dict[str, str]:
        """Combined metadata dictionary (bottom_meta overrides top_meta if keys overlap)."""
        merged = dict(self.top_meta)
        merged.update(self.bottom_meta)
        return merged

    @property
    def n_rows(self) -> int:
        if not self.columns:
            return 0
        return int(len(self.data[self.columns[0]]))


def _parse_comment_kv(body: str) -> tuple[str, str] | None:
    """Parse a `# key,value` comment line body (with leading `# ` stripped)."""
    m = _KEY_VAL_RE.match(body)
    if not m:
        return None
    key = m.group(1)
    # Use csv.reader on the full body so quoted values are unescaped properly.
    row = next(csv.reader([body]))
    if len(row) == 2 and row[0] == key:
        return key, row[1]
    return key, m.group(2)


def _format_csv_cell(val: object) -> str:
    """RFC 4180 minimal quoting matching csvExport.js:csvCell."""
    if val is None:
        return ""
    s = str(val)
    if any(ch in s for ch in ('"', ",", "\n", "\r")):
        return '"' + s.replace('"', '""') + '"'
    return s


def format_num(x: float | None, decimals: int = 4) -> str:
    """Format a number to fixed decimals, returning empty string for None/NaN/Inf."""
    if x is None:
        return ""
    if not isinstance(x, (int, float, np.floating, np.integer)):
        return ""
    xf = float(x)
    if not math.isfinite(xf):
        return ""
    return f"{xf:.{decimals}f}"


def read_twin_csv(path: str | Path) -> TwinCsv:
    """Read a digital-twin CSV file with optional title, prose comments, top/bottom metadata, and NaN blanks."""
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()

    title: str | None = None
    notes: list[str] = []
    top_meta: dict[str, str] = {}
    bottom_meta: dict[str, str] = {}
    header_idx: int | None = None

    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            body = stripped[1:].lstrip()
            if title is None and not notes and not top_meta and _parse_comment_kv(body) is None:
                title = body
            else:
                kv = _parse_comment_kv(body)
                if kv is not None:
                    top_meta[kv[0]] = kv[1]
                else:
                    notes.append(body)
        else:
            header_idx = idx
            break

    if header_idx is None:
        return TwinCsv(columns=[], data={}, title=title, notes=notes, top_meta=top_meta)

    columns = next(csv.reader([lines[header_idx]]))
    col_lists: list[list[float]] = [[] for _ in columns]

    for raw in lines[header_idx + 1 :]:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            body = stripped[1:].lstrip()
            kv = _parse_comment_kv(body)
            if kv is not None:
                bottom_meta[kv[0]] = kv[1]
            continue
        cells = next(csv.reader([raw]))
        for ci in range(len(columns)):
            cell = cells[ci].strip() if ci < len(cells) else ""
            col_lists[ci].append(float(cell) if cell != "" else math.nan)

    data = {col: np.asarray(vals, dtype=np.float64) for col, vals in zip(columns, col_lists)}
    return TwinCsv(
        columns=columns,
        data=data,
        title=title,
        notes=notes,
        top_meta=top_meta,
        bottom_meta=bottom_meta,
    )


def write_twin_csv(
    path: str | Path,
    *,
    columns: list[str],
    data: dict[str, np.ndarray],
    title: str | None = None,
    notes: list[str] | None = None,
    top_meta: dict[str, object] | None = None,
    bottom_meta: dict[str, object] | None = None,
    decimals: int | dict[str, int] = 4,
) -> Path:
    """Write a digital-twin format CSV file (blank cells for NaN/Inf)."""
    out_lines: list[str] = []
    if title:
        clean_title = re.sub(r"[\r\n]+", " ", str(title))
        out_lines.append(f"# {clean_title}")
    for note in notes or []:
        clean_note = re.sub(r"[\r\n]+", " ", str(note))
        out_lines.append(f"# {clean_note}")
    for k, v in (top_meta or {}).items():
        if v is None or v == "":
            continue
        out_lines.append(f"# {_format_csv_cell(k)},{_format_csv_cell(v)}")

    out_lines.append(",".join(_format_csv_cell(c) for c in columns))

    n_rows = len(data[columns[0]]) if columns else 0
    for r in range(n_rows):
        cells: list[str] = []
        for col in columns:
            dec = decimals[col] if isinstance(decimals, dict) else decimals
            cells.append(format_num(float(data[col][r]), dec))
        out_lines.append(",".join(cells))

    if bottom_meta:
        non_empty = [(k, v) for k, v in bottom_meta.items() if v is not None and v != ""]
        if non_empty:
            out_lines.append("")
            for k, v in non_empty:
                out_lines.append(f"# {_format_csv_cell(k)},{_format_csv_cell(v)}")

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# NPZ result cache
# ---------------------------------------------------------------------------


def default_cache_dir() -> Path:
    """Return the package cache directory (`energynet-python/.cache`)."""
    # src/energynet/io.py -> parents[2] is energynet-python/
    return Path(__file__).resolve().parents[2] / ".cache"


def cache_path(name: str, key: str, cache_dir: Path | None = None) -> Path:
    root = default_cache_dir() if cache_dir is None else Path(cache_dir)
    return root / f"{name}__{key}.npz"


def load_npz_cache(
    name: str,
    key: str,
    cache_dir: Path | None = None,
) -> dict[str, np.ndarray] | None:
    """Load cached arrays from `.cache/<name>__<key>.npz`, or return None on cache miss."""
    p = cache_path(name, key, cache_dir=cache_dir)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_npz_cache(
    name: str,
    key: str,
    arrays: dict[str, np.ndarray],
    cache_dir: Path | None = None,
) -> Path:
    """Save arrays atomically to `.cache/<name>__<key>.npz`."""
    p = cache_path(name, key, cache_dir=cache_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p)
    return p
