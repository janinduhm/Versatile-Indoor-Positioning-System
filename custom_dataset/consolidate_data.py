"""
Consolidates the three "Room B" self-collected data-collection sessions
(same physical room, same 3 named WiFi access points: Wi-Fi router,
Wi-Fi Hotspot 1, Wi-Fi Hotspot 2) into one clean CSV.

Each session recorded, at known (x, y) positions in the room: WiFi RSSI
from the 3 APs, and a single raw 3-axis accelerometer snapshot. This
script also derives two features used by the fusion model:

  dx_est, dy_est : accelerometer-based relative displacement estimate
                   since the PREVIOUS reading in the same session,
                   via basic constant-acceleration kinematics from rest
                   (0.5 * a * dt^2). This is a coarse approximation, not
                   precision dead reckoning -- these are sparse, single-
                   snapshot accelerometer readings, not a continuous
                   high-rate stream.
  prev_x, prev_y : the previous reading's TRUE position in that session,
                   fed back as an input feature (matching the original
                   project proposal's own architecture diagram, which
                   showed "previous position" feeding back into the
                   network alongside WiFi and accelerometer inputs).

The first reading in each session has no previous point to compute
dx_est/dy_est/prev_x/prev_y from, so it's dropped.

Raw source files (not included in this repo):
  FYP/data set/data set 2.xlsx          -> Sheet1        (no Time column)
  FYP/data set/initial data set.xlsx    -> Sheet1        (no Time column)
  FYP/code/New folder/fcode/new data set.xlsx -> Sheet1 (2)  (has Time column)
"""
import re
import pandas as pd

SESSIONS = [
    {
        "path": r"D:\Bachelors\Academic\semester 8\FYP\FYP\data set\data set 2.xlsx",
        "sheet": "Sheet1",
        "has_time": False,
    },
    {
        "path": r"D:\Bachelors\Academic\semester 8\FYP\FYP\data set\initial data set.xlsx",
        "sheet": "Sheet1",
        "has_time": False,
    },
    {
        "path": r"D:\Bachelors\Academic\semester 8\FYP\FYP\code\New folder\fcode\new data set.xlsx",
        "sheet": "Sheet1 (2)",
        "has_time": True,
    },
]

# Sessions with no Time column don't have a recorded elapsed-time between
# readings either. Fall back to this constant (seconds) -- a rough,
# clearly-documented assumption based on the typical reading interval
# seen in the session that DOES have a Time column.
DEFAULT_DT = 2.7


def parse_position(raw):
    """'112.5, 69.5' -> (112.5, 69.5). Also fixes the missing-comma bug
    seen in the raw data, e.g. '80120' (meant to be '80,120').

    The missing-comma case is ambiguous (e.g. '80120' could split as
    80/120 or 801/20), so try splits shortest-first-group first and keep
    the first one where both resulting values fall within this room's
    observed coordinate range (legitimate comma-separated readings here
    top out around 560-600) -- this resolved both real cases seen
    ('80120' -> 80,120 and '99305' -> 99,305, not the greedy-regex
    misreads 801,20 and 993,05)."""
    s = str(raw).strip()
    if "," in s:
        x_str, y_str = s.split(",", 1)
        return float(x_str.strip()), float(y_str.strip())
    if not re.match(r"^\d{4,6}$", s):
        raise ValueError(f"Could not parse position: {raw!r}")
    MAX_COORD = 700
    for split in range(2, len(s) - 1):
        x_val, y_val = float(s[:split]), float(s[split:])
        if x_val <= MAX_COORD and y_val <= MAX_COORD:
            return x_val, y_val
    raise ValueError(f"Could not parse position: {raw!r}")


def load_session(path, sheet, has_time):
    df = pd.read_excel(path, sheet_name=sheet, header=1)
    cols = list(df.columns)

    reading_no_col = cols[0]
    pos_col = cols[1]
    w1_col, w2_col, w3_col = cols[2], cols[3], cols[4]
    ax_col, ay_col = cols[5], cols[6]
    time_col = cols[8] if has_time else None

    rows = []
    for _, r in df.iterrows():
        # Below the actual readings, some sheets have a small unrelated
        # metadata table (per-AP WiFi channel/frequency); every real
        # reading has a numeric Reading No., so use that to stop there.
        if pd.isna(r[reading_no_col]) or not str(r[reading_no_col]).replace(".", "", 1).isdigit():
            continue
        if pd.isna(r[pos_col]):
            continue
        x, y = parse_position(r[pos_col])
        dt = float(r[time_col]) if has_time and not pd.isna(r[time_col]) else DEFAULT_DT
        rows.append({
            "x": x, "y": y,
            "w1": float(r[w1_col]), "w2": float(r[w2_col]), "w3": float(r[w3_col]),
            "ax": float(r[ax_col]), "ay": float(r[ay_col]),
            "dt": dt,
        })
    return pd.DataFrame(rows)


def add_dead_reckoning_features(df):
    """Within one session: drop the first reading, and for every other
    reading add prev_x/prev_y (previous reading's true position) and
    dx_est/dy_est (kinematic displacement estimate using THIS reading's
    own dt and acceleration)."""
    out = []
    prev = None
    for _, row in df.iterrows():
        if prev is not None:
            dx_est = 0.5 * row["ax"] * row["dt"] ** 2
            dy_est = 0.5 * row["ay"] * row["dt"] ** 2
            out.append({
                "w1": row["w1"], "w2": row["w2"], "w3": row["w3"],
                "dx_est": dx_est, "dy_est": dy_est,
                "prev_x": prev["x"], "prev_y": prev["y"],
                "x": row["x"], "y": row["y"],
            })
        prev = row
    return pd.DataFrame(out)


def main():
    all_rows = []
    for session in SESSIONS:
        df = load_session(session["path"], session["sheet"], session["has_time"])
        df = add_dead_reckoning_features(df)
        all_rows.append(df)
        print(f"{session['path']} [{session['sheet']}]: {len(df)} usable rows "
              f"(after dropping each session's first reading)")

    combined = pd.concat(all_rows, ignore_index=True)
    print(f"\nTotal combined rows: {len(combined)}")

    out_path = "custom_dataset/data/room_b_consolidated.csv"
    combined.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
