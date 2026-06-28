"""
Trains and 5-fold cross-validates KNN and ANN models on Room B.

Two analyses:
  1. RSSI-only on the FULL dataset (room_b_full_rssi.csv, 352 rows, all 6
     sessions) -- the best-case baseline using everything available,
     since an RSSI-only model doesn't need accelerometer data.
  2. RSSI-only vs. fusion on the accelerometer subset (room_b_fusion.csv,
     102 rows, the 3 sessions with real accelerometer readings) -- a
     controlled, apples-to-apples comparison isolating what fusion adds,
     directly answering the original project proposal's own question:
     does fusing in accelerometer-derived motion features (plus
     previous-position feedback) actually improve position accuracy?

For KNN, sweeps k in {1, 3, 5}. For the ANN, sweeps a small set of
hidden-layer sizes sized via the N_h = N_s/(alpha*(N_i+N_o)) rule.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

N_FOLDS = 5
SEED = 0

RSSI_FEATURES = ["wap1", "wap2", "wap3"]
FUSION_FEATURES = ["wap1", "wap2", "wap3", "dx_est", "dy_est", "prev_x", "prev_y"]

# N_h = N_s / (alpha * (N_i + N_o)), alpha in {4, 6, 8} -- a data-driven
# range rather than an arbitrary architecture guess. N_s is each dataset's
# own training-fold size (80% of its row count under 5-fold CV).
ANN_CANDIDATES = {
    # room_b_full_rssi.csv: 352 rows, N_s=282, N_i+N_o=5
    ("full_rssi", "RSSI-only"): [7, 9, 14],
    # room_b_fusion.csv: 102 rows, N_s=82
    ("fusion_subset", "RSSI-only"): [2, 3, 4],   # N_i+N_o=5
    ("fusion_subset", "fusion"): [1, 2],          # N_i+N_o=9
}

# Noise-injection augmentation, applied ONLY to a fold's training data,
# never the test data -- otherwise evaluation would look artificially
# better than it really is. Magnitudes are calibrated to realistic sensor
# variability, not picked to maximize the apparent improvement:
#   RSSI: WiFi signal strength naturally fluctuates a few dBm at a fixed
#         spot (multipath/interference) -- std=2.0 dBm.
#   dx_est/dy_est: these are 0.5*a*dt^2 derived from accelerometer; a
#         realistic accelerometer noise of ~0.05 m/s^2, propagated through
#         that same formula at our typical dt (~2.7s), gives
#         0.5*0.05*2.7^2 =~ 0.18cm -- std=0.2cm.
# prev_x/prev_y and the (x,y) targets are NEVER perturbed: they're
# recorded ground truth, not noisy sensor readings.
RSSI_NOISE_STD = 2.0
ACCEL_DERIVED_NOISE_STD = 0.2


def augment_training_data(X_train, y_train, feature_names, n_augment, seed=0):
    if n_augment == 0:
        return X_train, y_train
    rng = np.random.RandomState(seed)
    aug_X, aug_y = [X_train], [y_train]
    for _ in range(n_augment):
        noisy = X_train.copy()
        for i, name in enumerate(feature_names):
            if name in ("wap1", "wap2", "wap3"):
                noisy[:, i] += rng.normal(0, RSSI_NOISE_STD, size=noisy.shape[0])
            elif name in ("dx_est", "dy_est"):
                noisy[:, i] += rng.normal(0, ACCEL_DERIVED_NOISE_STD, size=noisy.shape[0])
        aug_X.append(noisy)
        aug_y.append(y_train)
    return np.vstack(aug_X), np.vstack(aug_y)


def mean_position_error(y_true, y_pred):
    return float(np.mean(np.sqrt(np.sum((y_true - y_pred) ** 2, axis=1))))


def per_sample_errors(y_true, y_pred):
    return np.sqrt(np.sum((y_true - y_pred) ** 2, axis=1))


def cross_validate_knn(X, y, k, feature_names=None, n_augment=0):
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    errors = []
    all_sample_errors = []
    for train_idx, test_idx in kf.split(X):
        X_train_raw, y_train_raw = augment_training_data(
            X[train_idx], y[train_idx], feature_names, n_augment)
        sx = StandardScaler().fit(X_train_raw)
        X_train, X_test = sx.transform(X_train_raw), sx.transform(X[test_idx])
        model = KNeighborsRegressor(n_neighbors=k)
        model.fit(X_train, y_train_raw)
        pred = model.predict(X_test)
        sample_errs = per_sample_errors(y[test_idx], pred)
        errors.append(float(np.mean(sample_errs)))
        all_sample_errors.append(sample_errs)
    return float(np.mean(errors)), float(np.std(errors)), np.concatenate(all_sample_errors)


def cross_validate_ann(X, y, hidden_layers, epochs=150, batch_size=8,
                        feature_names=None, n_augment=0):
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    # A fixed seed alone doesn't make TF's CPU backend bit-reproducible --
    # multi-threaded op scheduling can still vary floating-point summation
    # order between identical runs (confirmed: the same config gave wildly
    # different results across runs without this). Forcing single-threaded
    # execution removes most of that variance.
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.random.set_seed(SEED)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    errors = []
    all_sample_errors = []
    for train_idx, test_idx in kf.split(X):
        X_train_raw, y_train_raw = augment_training_data(
            X[train_idx], y[train_idx], feature_names, n_augment)
        sx = StandardScaler().fit(X_train_raw)
        sy = StandardScaler().fit(y_train_raw)
        X_train, X_test = sx.transform(X_train_raw), sx.transform(X[test_idx])
        y_train = sy.transform(y_train_raw)

        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(X.shape[1],)))
        for units in hidden_layers:
            model.add(tf.keras.layers.Dense(units, activation="relu"))
        model.add(tf.keras.layers.Dense(2, activation="linear"))
        model.compile(optimizer="adam", loss="mse")
        model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

        pred = sy.inverse_transform(model.predict(X_test, verbose=0))
        sample_errs = per_sample_errors(y[test_idx], pred)
        errors.append(float(np.mean(sample_errs)))
        all_sample_errors.append(sample_errs)
    return float(np.mean(errors)), float(np.std(errors)), np.concatenate(all_sample_errors)


def run_combo(dataset_key, feature_name, features, X, y, augment_label, n_augment, results):
    print(f"\n=== KNN, dataset={dataset_key}, features={feature_name}, {augment_label} ===")
    best_knn = None
    for k in (1, 3, 5):
        mean_err, std_err, sample_errs = cross_validate_knn(X, y, k, features, n_augment)
        print(f"  k={k}: mean error = {mean_err:.2f} +/- {std_err:.2f} cm")
        if best_knn is None or mean_err < best_knn[1]:
            best_knn = (k, mean_err, std_err, sample_errs)
    results.append(("KNN", dataset_key, feature_name, augment_label, f"k={best_knn[0]}", best_knn[1], best_knn[2], best_knn[3]))

    print(f"\n=== ANN, dataset={dataset_key}, features={feature_name}, {augment_label} ===")
    if dataset_key == "full_rssi":
        epochs, batch_size = 150, 32  # larger dataset (352 rows) -> larger batch to keep step count comparable
    else:
        epochs, batch_size = (150, 8) if n_augment == 0 else (80, 16)
    best_ann = None
    for hidden_units in ANN_CANDIDATES[(dataset_key, feature_name)]:
        mean_err, std_err, sample_errs = cross_validate_ann(
            X, y, (hidden_units,), epochs=epochs, batch_size=batch_size,
            feature_names=features, n_augment=n_augment)
        print(f"  hidden_units={hidden_units}: mean error = {mean_err:.2f} +/- {std_err:.2f} cm")
        if best_ann is None or mean_err < best_ann[1]:
            best_ann = (str(hidden_units), mean_err, std_err, sample_errs)
    results.append(("ANN", dataset_key, feature_name, augment_label, f"layers={best_ann[0]}", best_ann[1], best_ann[2], best_ann[3]))


def main():
    results = []

    # 1. Full RSSI-only baseline (352 rows, no augmentation needed -- already plenty of data).
    full_df = pd.read_csv("custom_dataset/data/room_b_full_rssi.csv")
    X_full, y_full = full_df[RSSI_FEATURES].values, full_df[["x", "y"]].values
    run_combo("full_rssi", "RSSI-only", RSSI_FEATURES, X_full, y_full, "no augmentation", 0, results)

    # 2. Controlled RSSI-only vs. fusion comparison (102-row accelerometer subset),
    #    with and without augmentation.
    fusion_df = pd.read_csv("custom_dataset/data/room_b_fusion.csv")
    y_sub = fusion_df[["x", "y"]].values
    for augment_label, n_augment in [("no augmentation", 0), ("with augmentation (4x)", 3)]:
        for feature_name, features in [("RSSI-only", RSSI_FEATURES), ("fusion", FUSION_FEATURES)]:
            X = fusion_df[features].values
            run_combo("fusion_subset", feature_name, features, X, y_sub, augment_label, n_augment, results)

    # Pool every best-config's per-sample errors to look at the overall
    # distribution before picking a threshold for "% within X cm".
    pooled = np.concatenate([r[7] for r in results])
    print("\n" + "=" * 100)
    print("POOLED PER-SAMPLE ERROR DISTRIBUTION (all best configs, all folds)")
    print("=" * 100)
    for p in (10, 25, 50, 75, 90):
        print(f"  {p}th percentile: {np.percentile(pooled, p):.1f} cm")

    print("\n" + "=" * 100)
    print("SUMMARY -- Room B (best config per dataset/model/feature-set, 5-fold CV)")
    print("=" * 100)
    print(f"{'Model':<6} {'Dataset':<14} {'Features':<10} {'Augmentation':<24} {'Best config':<14} {'Mean error (cm)':<18} {'Std (cm)':<10} {'%<=100cm':<10} {'%<=150cm'}")
    for model_name, dataset_key, feature_name, augment_label, config, mean_err, std_err, sample_errs in results:
        pct_100 = float(np.mean(sample_errs <= 100)) * 100
        pct_150 = float(np.mean(sample_errs <= 150)) * 100
        print(f"{model_name:<6} {dataset_key:<14} {feature_name:<10} {augment_label:<24} {config:<14} {mean_err:<18.2f} {std_err:<10.2f} {pct_100:<10.1f} {pct_150:.1f}")


if __name__ == "__main__":
    main()
