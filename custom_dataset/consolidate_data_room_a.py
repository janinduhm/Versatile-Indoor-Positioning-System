"""
Consolidates Room A's data into a clean CSV: RSSI + accelerometer-derived
relative displacement + previous-position feedback, same methodology as
Room B's fusion dataset (consolidate_data.py).

Room A is a different, larger physical room from Room B (~733x370cm, see
docs/room_a_sketch.png), with a single self-collected session that has
real accelerometer readings:

  FYP/code/New folder/fcode/new data set.xlsx -> Sheet1 (2) (83 readings)

Access points: a home router ("Wi-Fi router (Dialog)") and two phone
hotspots ("Wi-Fi Hotspot 1", "Wi-Fi Hotspot 2 (P9)") -- a different
router/hotspot setup from Room B's (confirmed by the router being a
different ISP brand: Dialog here vs. SLT in Room B).
"""
import pandas as pd
from consolidate_data import parse_position, add_dead_reckoning_features, _valid_rows

PATH = r"D:\Bachelors\Academic\semester 8\FYP\FYP\code\New folder\fcode\new data set.xlsx"
SHEET = "Sheet1 (2)"


def load_session():
    df = pd.read_excel(PATH, sheet_name=SHEET, header=1)
    cols = list(df.columns)
    pos_col, w1_col, w2_col, w3_col = cols[1], cols[2], cols[3], cols[4]
    ax_col, ay_col, time_col = cols[5], cols[6], cols[8]

    rows = []
    for r in _valid_rows(df):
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

    out_path = "custom_dataset/data/room_a_fusion.csv"
    combined.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
