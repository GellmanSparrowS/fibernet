"""Internal pre-conversion checks for measurement and training data."""
import numpy as np


def reject_masked(value, name):
    """Reject actual missing observations before conversion drops masks."""
    if np.ma.is_masked(value):
        raise ValueError(f"{name} must not contain masked values")
    if isinstance(value, (list, tuple)):
        for item in value:
            reject_masked(item, name)
    elif isinstance(value, np.ndarray) and value.dtype.kind == 'O':
        for item in value.flat:
            reject_masked(item, name)


def validate_csv_header(csv_path):
    """Validate raw CSV records before pandas can reinterpret malformed rows."""
    import csv
    from itertools import dropwhile

    # Validate the raw header before pandas can silently rename duplicates.
    # Match read_csv's default comma/quote and initial blank-line behavior.
    # Retain each record's raw text to distinguish blank physical lines from
    # quoted empty/whitespace fields; quoted multiline values stay one record.
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        raw_lines = []

        def tracked_lines():
            for line in dropwhile(lambda line: not line.strip(), handle):
                raw_lines.append(line)
                yield line

        try:
            reader = csv.reader(tracked_lines(), strict=True)
            header = next(reader, [])
            raw_lines.clear()
            for record_number, row in enumerate(reader, start=2):
                blank = not "".join(raw_lines).strip()
                raw_lines.clear()
                if blank:
                    continue
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV record {record_number} has {len(row)} fields; "
                        f"header has {len(header)}. Fix the CSV row width before training."
                    )
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV record near physical line {reader.line_num}: {exc}") from exc
    if not header or any(not name.strip() for name in header):
        raise ValueError("CSV header must contain nonempty column names")
    seen = set()
    duplicates = []
    for name in header:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(f"CSV header contains duplicate column names: {duplicates}")

    return header


def validate_feature_names(names, count=None, *, label="feature_names"):
    """Validate and detach the caller's declared column identity."""
    if (not isinstance(names, (list, tuple)) or not names
            or any(not isinstance(n, str) or not n.strip() for n in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"{label} must be unique nonempty string names")
    if count is not None and len(names) != count:
        raise ValueError(f"{label} length must match the number of feature columns ({count})")
    return tuple(names)


def require_r2_observations(y, context="R² evaluation"):
    """Reject an undefined R² denominator before training/scoring."""
    reject_masked(y, "target observations")
    y = np.asarray(y)
    if (y.ndim not in (1, 2) or not y.size or y.dtype.kind not in "biuf"
            or not np.isfinite(y).all()):
        raise ValueError(f"{context} requires finite real target observations")
    if len(y) < 2:
        raise ValueError(f"{context} requires at least two test rows")
    if np.any(np.all(y == y[:1], axis=0)):
        raise ValueError(f"{context} requires nonconstant targets; R² is undefined")
