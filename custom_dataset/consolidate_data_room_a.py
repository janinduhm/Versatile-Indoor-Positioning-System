"""
Consolidates Room A's data into a clean CSV: RSSI + accelerometer-derived
relative displacement + previous-position feedback, same methodology as
Room B's fusion dataset (consolidate_data.py).

Room A is a different, larger physical room from Room B (~733x370cm, see
docs/room_a_sketch.png), with a single self-collected session that has
real accelerometer readings:

  FYP/code/New folder/fcode/new data set.xlsx -> Sheet1 (2) (83 readings)

Three access points: a home router and two phone hotspots (WAP1/WAP2/WAP3
on the room sketch) -- a different physical setup from Room B's three.
"""
import pandas as pd
from consolidate_data import parse_position, add_dead_reckoning_features, _valid_rows

PATH = r"D:\Bachelors\Academic\semester 8\FYP\FYP\code\New folder\fcode\new data set.xlsx"
SHEET = "Sheet1 (2)"


def load_session():
    df = pd.read_excel(PATH, sheet_name=SHEET, header=1)
    cols = list(df.columns)
    pos_col, wap1_col, wap2_col, wap3_col = cols[1], cols[2], cols[3], cols[4]
    ax_col, ay_col, time_col = cols[5], cols[6], cols[8]

    rows = []
    for r in _valid_rows(df):
        x, y = parse_position(r[pos_col])
        dt = float(r[time_col]) if not pd.isna(r[time_col]) else 2.7
        rows.append({
            "x": x, "y": y,
            "wap1": float(r[wap1_col]), "wap2": float(r[wap2_col]), "wap3": float(r[wap3_col]),
            "ax": float(r[ax_col]), "ay": float(r[ay_col]),
            "dt": dt,
        })
    return pd.DataFrame(rows)


def main():
    df = load_session()
    print(f"{PATH} [{SHEET}]: {len(df)} raw rows")

    combined = add_dead_reckoning_features(df)
    print(f"Usable rows after dropping the first reading: {len(combined)}")

    out_path = "custom_dataset/data/room_a_fusion.csv"
    combined.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
