"""
Consolidates Room A's data into a clean CSV, using the same methodology
as Room B (consolidate_data.py): RSSI + accelerometer-derived relative
displacement + previous-position feedback.

Room A is a different physical room from Room B (generic AP1/AP2/AP3
labels, on a 25cm position grid) with 4 self-collected sessions, but only
ONE of them includes real accelerometer readings -- the other three have
magnetic field + orientation instead. To keep the methodology identical
to Room B (and avoid mixing in a different sensor type), this script uses
only that one accelerometer-covered session:

  FYP/New folder/code/New folder/fcode/final/iz- data/home data set.xlsx
  -> Sheet1 (72 readings)

Same column layout as Room B's sessions: Reading No., position, AP1/AP2/AP3
RSSI, accelerometer x/y/z, then GRV quaternion + magnetic field columns
(skipped here), then elapsed time in the last column.
"""
import pandas as pd
from consolidate_data import parse_position, add_dead_reckoning_features

PATH = (r"D:\Bachelors\Academic\semester 8\FYP\New folder\code\New folder"
        r"\fcode\final\iz- data\home data set.xlsx")
SHEET = "Sheet1"


def load_session():
    df = pd.read_excel(PATH, sheet_name=SHEET, header=1)
    cols = list(df.columns)

    reading_no_col = cols[0]
    pos_col = cols[1]
    w1_col, w2_col, w3_col = cols[2], cols[3], cols[4]
    ax_col, ay_col = cols[5], cols[6]
    time_col = cols[15]

    rows = []
    for _, r in df.iterrows():
        if pd.isna(r[reading_no_col]) or not str(r[reading_no_col]).replace(".", "", 1).isdigit():
            continue
        if pd.isna(r[pos_col]):
            continue
        x, y = parse_position(r[pos_col])
        dt = float(r[time_col]) if not pd.isna(r[time_col]) else 2.7
        rows.append({
            "x": x, "y": y,
            "w1": float(r[w1_col]), "w2": float(r[w2_col]), "w3": float(r[w3_col]),
            "ax": float(r[ax_col]), "ay": float(r[ay_col]),
            "dt": dt,
        })
    return pd.DataFrame(rows)


def main():
    df = load_session()
    print(f"{PATH} [{SHEET}]: {len(df)} raw rows")

    combined = add_dead_reckoning_features(df)
    print(f"Usable rows after dropping the first reading: {len(combined)}")

    out_path = "custom_dataset/data/room_a_consolidated.csv"
    combined.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
