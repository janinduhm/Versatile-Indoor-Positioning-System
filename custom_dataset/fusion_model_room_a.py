"""
Same RSSI-only vs. fusion comparison as fusion_model.py, run on Room A
(a different, larger physical room, 82 rows) instead of Room B -- testing
whether the "sensor fusion helps" finding replicates in a second,
independent room, and whether noise-injection augmentation helps here too.

Room A's hidden-layer candidates, via N_h = N_s/(alpha*(N_i+N_o)) with
N_s=66 (this room's training-fold size under 5-fold CV on 82 rows):
RSSI-only -> {2,3} (alpha=8->1.65->2, 6->2.2->2, 4->3.3->3), fusion -> {1,2}
(alpha=8->0.92->1, 6->1.22->1, 4->1.83->2).
"""
import numpy as np
import pandas as pd
from fusion_model import cross_validate_knn, cross_validate_ann, RSSI_FEATURES, FUSION_FEATURES

DATA_PATH = "custom_dataset/data/room_a_fusion.csv"
ANN_CANDIDATES = {
    "RSSI-only": [2, 3],
    "fusion": [1, 2],
}


def main():
    df = pd.read_csv(DATA_PATH)
    y = df[["x", "y"]].values

    results = []
    for augment_label, n_augment in [("no augmentation", 0), ("with augmentation (4x)", 3)]:
        for feature_name, features in [("RSSI-only", RSSI_FEATURES), ("fusion", FUSION_FEATURES)]:
            X = df[features].values

            print(f"\n=== KNN, features={feature_name}, {augment_label} ===")
            best_knn = None
            for k in (1, 3, 5):
                mean_err, std_err, sample_errs = cross_validate_knn(X, y, k, features, n_augment)
                print(f"  k={k}: mean error = {mean_err:.2f} +/- {std_err:.2f} cm")
                if best_knn is None or mean_err < best_knn[1]:
                    best_knn = (k, mean_err, std_err, sample_errs)
            results.append(("KNN", feature_name, augment_label, f"k={best_knn[0]}", best_knn[1], best_knn[2], best_knn[3]))

            print(f"\n=== ANN, features={feature_name}, {augment_label} ===")
            epochs, batch_size = (150, 8) if n_augment == 0 else (80, 16)
            best_ann = None
            for hidden_units in ANN_CANDIDATES[feature_name]:
                mean_err, std_err, sample_errs = cross_validate_ann(
                    X, y, (hidden_units,), epochs=epochs, batch_size=batch_size,
                    feature_names=features, n_augment=n_augment)
                print(f"  hidden_units={hidden_units}: mean error = {mean_err:.2f} +/- {std_err:.2f} cm")
                if best_ann is None or mean_err < best_ann[1]:
                    best_ann = (str(hidden_units), mean_err, std_err, sample_errs)
            results.append(("ANN", feature_name, augment_label, f"layers={best_ann[0]}", best_ann[1], best_ann[2], best_ann[3]))

    pooled = np.concatenate([r[6] for r in results])
    print("\n" + "=" * 90)
    print("POOLED PER-SAMPLE ERROR DISTRIBUTION (all best configs, all folds)")
    print("=" * 90)
    for p in (10, 25, 50, 75, 90):
        print(f"  {p}th percentile: {np.percentile(pooled, p):.1f} cm")

    print("\n" + "=" * 90)
    print("SUMMARY -- Room A (best config per model/feature-set, 5-fold CV)")
    print("=" * 90)
    print(f"{'Model':<6} {'Features':<10} {'Augmentation':<24} {'Best config':<14} {'Mean error (cm)':<18} {'Std (cm)':<10} {'%<=100cm':<10} {'%<=150cm'}")
    for model_name, feature_name, augment_label, config, mean_err, std_err, sample_errs in results:
        pct_100 = float(np.mean(sample_errs <= 100)) * 100
        pct_150 = float(np.mean(sample_errs <= 150)) * 100
        print(f"{model_name:<6} {feature_name:<10} {augment_label:<24} {config:<14} {mean_err:<18.2f} {std_err:<10.2f} {pct_100:<10.1f} {pct_150:.1f}")


if __name__ == "__main__":
    main()
