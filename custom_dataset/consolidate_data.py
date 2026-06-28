"""
Consolidates Room B's data into two CSVs:

  room_b_full_rssi.csv   -- RSSI + position only, from ALL 6 sessions
                            (352 rows). Usable for an RSSI-only model,
                            since it doesn't need accelerometer data.
  room_b_fusion.csv      -- RSSI + accelerometer-derived displacement +
                            previous-position, from the 3 sessions that
                            actually have real accelerometer readings
                            (102 rows after dropping one per session for
                            the dead-reckoning anchor). Used for the
                            controlled RSSI-only vs. fusion comparison.

Room B is a single physical room (~456x382cm, see docs/room_b_sketch.png)
sharing the same 3 physical access points (one home router + 2 phone
hotspots) across every session -- some sessions just used generic
"AP1/AP2/AP3" column labels instead of the devices' actual names.

Sessions (all read directly from the raw .xlsx files, not included in
this repo):
  home data set 2.xlsx, Sheet1      -- 17 rows, AP1/2/3, magnetic+orientation
  home data set.xlsx, Sheet1        -- 65 rows, AP1/2/3, REAL accelerometer
  HOME3.xlsx, Sheet1 (2)            -- 90 rows (18 positions x5 repeats),
                                        AP1/2/3, magnetic+orientation
  homeData4.xlsx, Sheet1 (2)        -- 140 rows (28 positions x5 repeats),
                                        AP1/2/3, magnetic+orientation
  data set 2.xlsx, Sheet1           -- 20 rows, named APs, REAL accelerometer
  initial data set.xlsx, Sheet1     -- 20 rows, named APs, REAL accelerometer

(HOME3.xlsx's Sheet1 -- not Sheet1(2) -- is excluded: it's a duplicate of
data set 2.xlsx's Sheet1, same positions and same RSSI values.)
"""
import re
import pandas as pd

ALL_SESSIONS = [
    {"path": r"D:\Bachelors\Academic\semester 8\FYP\New folder\code\New folder\fcode\final\iz- data\home data set 2.xlsx", "sheet": "Sheet1", "has_accel": False},
    {"path": r"D:\Bachelors\Academic\semester 8\FYP\New folder\code\New folder\fcode\final\iz- data\home data set.xlsx", "sheet": "Sheet1", "has_accel": True, "has_time": True, "time_col_idx": 15},
    {"path": r"D:\Bachelors\Academic\semester 8\FYP\New folder\code\New folder\fcode\final\iz- data\HOME3.xlsx", "sheet": "Sheet1 (2)", "has_accel": False},
    {"path": r"D:\Bachelors\Academic\semester 8\FYP\New folder\code\New folder\fcode\final\iz- data\homeData4.xlsx", "sheet": "Sheet1 (2)", "has_accel": False},
    {"path": r"D:\Bachelors\Academic\semester 8\FYP\FYP\data set\data set 2.xlsx", "sheet": "Sheet1", "has_accel": True, "has_time": False},
    {"path": r"D:\Bachelors\Academic\semester 8\FYP\FYP\data set\initial data set.xlsx", "sheet": "Sheet1", "has_accel": True, "has_time": False},
]

DEFAULT_DT = 2.7  # seconds; used when a session has no recorded Time column


def parse_position(raw):
    """'112.5, 69.5' -> (112.5, 69.5). Also fixes two real data-quality
    issues found in the raw spreadsheets:

    1. Missing comma, e.g. '80120' (meant to be '80,120'). Ambiguous
       (could split as 80/120 or 801/20), so try splits shortest-first-
       group first and keep the first one where both resulting values
       fall within this room's observed coordinate range (legitimate
       comma-separated readings top out around 560-600) -- this
       resolves both real cases seen ('80120' -> 80,120 and '99305' ->
       99,305, not the greedy-regex misreads 801,20 and 993,05).
    2. A cell entered as "200,25" but saved as the float 200.25 -- some
       locale setting treated the comma as a decimal separator on save;
       the comma's intended position survives as the decimal point.
    """
    s = str(raw).strip()
    if "," in s:
        x_str, y_str = s.split(",", 1)
        return float(x_str.strip()), float(y_str.strip())
    if re.match(r"^\d+\.\d+$", s) and not s.endswith(".0") and not s.endswith(".5"):
        x_str, y_str = s.split(".", 1)
        return float(x_str), float(y_str)
    if not re.match(r"^\d{4,6}$", s):
        raise ValueError(f"Could not parse position: {raw!r}")
    MAX_COORD = 700
    for split in range(2, len(s) - 1):
        x_val, y_val = float(s[:split]), float(s[split:])
        if x_val <= MAX_COORD and y_val <= MAX_COORD:
            return x_val, y_val
    raise ValueError(f"Could not parse position: {raw!r}")


def _valid_rows(df):
    """Yields rows that are real readings, skipping the small per-AP
    frequency/channel metadata table some sheets have below the data."""
    reading_col, pos_col = df.columns[0], df.columns[1]
    for _, r in df.iterrows():
        if pd.isna(r[reading_col]) or not str(r[reading_col]).replace(".", "", 1).isdigit():
            continue
        if pd.isna(r[pos_col]):
            continue
        yield r


def load_rssi_only(session):
    df = pd.read_excel(session["path"], sheet_name=session["sheet"], header=1)
    cols = list(df.columns)
    pos_col, wap1_col, wap2_col, wap3_col = cols[1], cols[2], cols[3], cols[4]
    rows = []
    for r in _valid_rows(df):
        x, y = parse_position(r[pos_col])
        rows.append({"wap1": float(r[wap1_col]), "wap2": float(r[wap2_col]), "wap3": float(r[wap3_col]), "x": x, "y": y})
    return pd.DataFrame(rows)


def load_accel_session(session):
    df = pd.read_excel(session["path"], sheet_name=session["sheet"], header=1)
    cols = list(df.columns)
    pos_col, wap1_col, wap2_col, wap3_col = cols[1], cols[2], cols[3], cols[4]
    ax_col, ay_col = cols[5], cols[6]
    time_col = cols[session["time_col_idx"]] if session.get("has_time") else None
    rows = []
    for r in _valid_rows(df):
        x, y = parse_position(r[pos_col])
        dt = float(r[time_col]) if time_col is not None and not pd.isna(r[time_col]) else DEFAULT_DT
        rows.append({
            "x": x, "y": y,
            "wap1": float(r[wap1_col]), "wap2": float(r[wap2_col]), "wap3": float(r[wap3_col]),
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
                "wap1": row["wap1"], "wap2": row["wap2"], "wap3": row["wap3"],
                "dx_est": dx_est, "dy_est": dy_est,
                "prev_x": prev["x"], "prev_y": prev["y"],
                "x": row["x"], "y": row["y"],
            })
        prev = row
    return pd.DataFrame(out)


def main():
    # Full RSSI-only dataset: all 6 sessions.
    rssi_rows = []
    for session in ALL_SESSIONS:
        df = load_rssi_only(session)
        rssi_rows.append(df)
        print(f"{session['path']} [{session['sheet']}]: {len(df)} rows (RSSI-only)")
    full_rssi = pd.concat(rssi_rows, ignore_index=True)
    print(f"\nTotal Room B RSSI-only rows: {len(full_rssi)}")
    full_rssi.to_csv("custom_dataset/data/room_b_full_rssi.csv", index=False)
    print("Wrote custom_dataset/data/room_b_full_rssi.csv")

    # Fusion dataset: only the 3 sessions with real accelerometer data.
    fusion_rows = []
    for session in ALL_SESSIONS:
        if not session["has_accel"]:
            continue
        df = load_accel_session(session)
        df = add_dead_reckoning_features(df)
        fusion_rows.append(df)
        print(f"{session['path']} [{session['sheet']}]: {len(df)} usable rows (fusion, after dropping first reading)")
    fusion = pd.concat(fusion_rows, ignore_index=True)
    print(f"\nTotal Room B fusion rows: {len(fusion)}")
    fusion.to_csv("custom_dataset/data/room_b_fusion.csv", index=False)
    print("Wrote custom_dataset/data/room_b_fusion.csv")


if __name__ == "__main__":
    main()
