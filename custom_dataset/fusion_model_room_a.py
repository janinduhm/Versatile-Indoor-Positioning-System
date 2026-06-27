"""
Same RSSI-only vs. fusion comparison as fusion_model.py, run on Room A
(a different physical room, 64 rows) instead of Room B -- testing
whether the "sensor fusion helps" finding replicates in a second,
independent room, and whether the same noise-injection augmentation
that helped Room B's ANN does the same here.

Room A's hidden-layer candidates are smaller, following the same
N_h = N_s / (alpha * (N_i + N_o)) rule with N_s=51 (this room's smaller
training-fold size): RSSI-only -> {1,2,3}, fusion -> {1} (alpha=4,6,8 all
round to 1 here, so there's nothing to sweep for fusion).
"""
import pandas as pd
from fusion_model import cross_validate_knn, cross_validate_ann, RSSI_FEATURES, FUSION_FEATURES

DATA_PATH = "custom_dataset/data/room_a_consolidated.csv"
ANN_CANDIDATES = {
    "RSSI-only": [1, 2, 3],
    "fusion": [1],
}


def main():
    df = pd.read_csv(DATA_PATH)
    y = df[["x", "y"]].values

    results = []
    for augment_label, n_augment in [("with augmentation (4x)", 3)]:
        for feature_name, features in [("RSSI-only", RSSI_FEATURES), ("fusion", FUSION_FEATURES)]:
            X = df[features].values

            print(f"\n=== KNN, features={feature_name}, {augment_label} ===")
            best_knn = None
            for k in (1, 3, 5):
                mean_err, std_err = cross_validate_knn(X, y, k, features, n_augment)
                print(f"  k={k}: mean error = {mean_err:.2f} +/- {std_err:.2f} cm")
                if best_knn is None or mean_err < best_knn[1]:
                    best_knn = (k, mean_err, std_err)
            results.append(("KNN", feature_name, augment_label, f"k={best_knn[0]}", best_knn[1], best_knn[2]))

            print(f"\n=== ANN, features={feature_name}, {augment_label} ===")
            epochs, batch_size = (150, 8) if n_augment == 0 else (80, 16)
            best_ann = None
            for hidden_units in ANN_CANDIDATES[feature_name]:
                mean_err, std_err = cross_validate_ann(
                    X, y, (hidden_units,), epochs=epochs, batch_size=batch_size,
                    feature_names=features, n_augment=n_augment)
                print(f"  hidden_units={hidden_units}: mean error = {mean_err:.2f} +/- {std_err:.2f} cm")
                if best_ann is None or mean_err < best_ann[1]:
                    best_ann = (str(hidden_units), mean_err, std_err)
            results.append(("ANN", feature_name, augment_label, f"layers={best_ann[0]}", best_ann[1], best_ann[2]))

    print("\n" + "=" * 90)
    print("SUMMARY -- Room A (best config per model/feature-set, 5-fold CV)")
    print("=" * 90)
    print(f"{'Model':<6} {'Features':<10} {'Augmentation':<24} {'Best config':<14} {'Mean error (cm)':<18} {'Std (cm)'}")
    for model_name, feature_name, augment_label, config, mean_err, std_err in results:
        print(f"{model_name:<6} {feature_name:<10} {augment_label:<24} {config:<14} {mean_err:<18.2f} {std_err:.2f}")


if __name__ == "__main__":
    main()
