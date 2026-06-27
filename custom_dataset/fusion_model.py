"""
Trains and 5-fold cross-validates KNN and ANN models on the Room B
custom dataset, each with two feature sets:

  RSSI-only : w1, w2, w3
  fusion    : w1, w2, w3, dx_est, dy_est, prev_x, prev_y

This directly answers the original project proposal's own research
question: does fusing in accelerometer-derived motion features (plus
previous-position feedback) actually improve position accuracy over
WiFi RSSI alone?

For KNN, sweeps k in {1, 3, 5}. For the ANN, sweeps a small set of
hidden-layer sizes. Reports mean Euclidean positioning error (cm),
averaged across folds, for the best k / layer size found per
feature-set/model combination.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

DATA_PATH = "custom_dataset/data/room_b_consolidated.csv"
N_FOLDS = 5
SEED = 0

RSSI_FEATURES = ["w1", "w2", "w3"]
FUSION_FEATURES = ["w1", "w2", "w3", "dx_est", "dy_est", "prev_x", "prev_y"]

# N_h = N_s / (alpha * (N_i + N_o)), N_s=96 (training fold size under
# 5-fold CV on 120 rows), alpha in {4, 6, 8} -- a data-driven range
# rather than an arbitrary architecture guess.
ANN_CANDIDATES = {
    "RSSI-only": [2, 3, 5],   # N_i+N_o=5: alpha=8->2.4, 6->3.2, 4->4.8
    "fusion": [1, 2, 3],      # N_i+N_o=9: alpha=8->1.3, 6->1.8, 4->2.7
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
            if name in ("w1", "w2", "w3"):
                noisy[:, i] += rng.normal(0, RSSI_NOISE_STD, size=noisy.shape[0])
            elif name in ("dx_est", "dy_est"):
                noisy[:, i] += rng.normal(0, ACCEL_DERIVED_NOISE_STD, size=noisy.shape[0])
        aug_X.append(noisy)
        aug_y.append(y_train)
    return np.vstack(aug_X), np.vstack(aug_y)


def mean_position_error(y_true, y_pred):
    return float(np.mean(np.sqrt(np.sum((y_true - y_pred) ** 2, axis=1))))


def cross_validate_knn(X, y, k, feature_names=None, n_augment=0):
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    errors = []
    for train_idx, test_idx in kf.split(X):
        X_train_raw, y_train_raw = augment_training_data(
            X[train_idx], y[train_idx], feature_names, n_augment)
        sx = StandardScaler().fit(X_train_raw)
        X_train, X_test = sx.transform(X_train_raw), sx.transform(X[test_idx])
        model = KNeighborsRegressor(n_neighbors=k)
        model.fit(X_train, y_train_raw)
        pred = model.predict(X_test)
        errors.append(mean_position_error(y[test_idx], pred))
    return float(np.mean(errors)), float(np.std(errors))


def cross_validate_ann(X, y, hidden_layers, epochs=150, batch_size=8,
                        feature_names=None, n_augment=0):
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    tf.random.set_seed(SEED)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    errors = []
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
        errors.append(mean_position_error(y[test_idx], pred))
    return float(np.mean(errors)), float(np.std(errors))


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
            # Single hidden layer, sized via N_h = N_s / (alpha * (N_i + N_o)),
            # N_s=96 (training fold size under 5-fold CV), alpha in {4,6,8}.
            # Augmented runs use more epochs*batch_size tuned so the total
            # number of gradient steps stays comparable to the baseline.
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
    print("SUMMARY (best config per model/feature-set, 5-fold CV)")
    print("=" * 90)
    print(f"{'Model':<6} {'Features':<10} {'Augmentation':<24} {'Best config':<14} {'Mean error (cm)':<18} {'Std (cm)'}")
    for model_name, feature_name, augment_label, config, mean_err, std_err in results:
        print(f"{model_name:<6} {feature_name:<10} {augment_label:<24} {config:<14} {mean_err:<18.2f} {std_err:.2f}")


if __name__ == "__main__":
    main()
