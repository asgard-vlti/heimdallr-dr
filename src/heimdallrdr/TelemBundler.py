import datetime
import pathlib

import numpy as onp
import pandas as pd
from astropy.io import fits


_TT_COLUMNS = ["time", "tx", "ty", "mx", "my"]


def load_ttmet(fname, start_time=None, end_time=None):
    """Read one beam's BTT performance log into a DataFrame with UTC timestamps.

    Historical logs contain time, tx, ty, mx and my. Extended logs add servo_mode,
    ho_est_valid and indexed ho_est_* and ho_cmd_* coefficients in FITS row order.
    Use df.loc[df.ho_est_valid] to select fresh reconstructions. Bounds are
    inclusive and accept Unix seconds or datetimes. Trailing 'prev' records have
    no closing timestamp and are omitted.
    """
    def seconds(bound):
        return bound.timestamp() if isinstance(bound, datetime.datetime) else float(bound)

    start = seconds(start_time) if start_time is not None else -onp.inf
    end = seconds(end_time) if end_time is not None else onp.inf
    columns = _TT_COLUMNS
    rows = []
    pending = []
    anchor = None

    def append(timestamp, fields):
        if start <= timestamp <= end:
            rows.append((timestamp, *map(float, fields)))

    with pathlib.Path(fname).open() as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[:5] == _TT_COLUMNS:
                columns = fields
                continue
            if len(fields) != len(columns):
                continue
            if fields[0] == "prev":
                if anchor is not None:
                    pending.append(fields[1:])
                continue
            timestamp = float(fields[0])
            for i, record in enumerate(pending, 1):
                append(anchor + (timestamp - anchor) * i / (len(pending) + 1), record)
            pending.clear()
            append(timestamp, fields[1:])
            anchor = timestamp
            if timestamp > end:
                break

    df = pd.DataFrame(rows, columns=columns, dtype=float)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.round("us")
    if "ho_est_valid" in df:
        df["ho_est_valid"] = df["ho_est_valid"].astype(bool)
        df["servo_mode"] = df["servo_mode"].astype(int)
    return df


def load_ttmet_modes(log_path):
    """Load the archived DM basis for a BTT performance log as (11, 12, 12)."""
    path = pathlib.Path(log_path)
    with path.open() as stream:
        for line in stream:
            if line.startswith("# mode_file "):
                mode_path = path.with_name(line.removeprefix("# mode_file ").strip())
                break
            if line.strip() and not line.startswith("#"):
                raise ValueError(f"No mode_file reference in {path}")
        else:
            raise ValueError(f"No mode_file reference in {path}")

    data = fits.getdata(mode_path, ext=0)
    if data.ndim != 2 or data.shape[1] != 144 or not 1 <= data.shape[0] <= 11:
        raise ValueError(f"Unexpected BTT mode dimensions {data.shape} in {mode_path}")
    modes = onp.zeros((11, 12, 12))
    modes[:len(data)] = data.reshape(-1, 12, 12)
    return modes
