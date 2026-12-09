"""Module 7 - Support Vector machine

Trains an SVM on Module 6's split (round 1 = train, round 2 = test),
checks it on the test set and saves the trained model.

The SVM learns the four states (A, A_prime, B, C) separately.
They are grouped afterwards: A and A_prime = Present, B and C = Away.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RATE_HZ = 50                        # contract: Module 2 delivers 50 Hz
PRESENT_STATES = ["A", "A_prime"]   # every other state counts as Away
MOTION_ONLY = True                  # True = ignore how the phone is tilted
SMOOTH_WINDOWS = 6                  # majority vote over the last 6 windows (about 30 s)
MODEL_FILE = "afk_model_svm.joblib"


def train_and_test(split_dir="data/split", model_file=MODEL_FILE):
    # Load the four files Module 6 saved
    split = Path(split_dir)
    if not (split / "X_train.npy").exists():
        raise FileNotFoundError(f"No Module 6 files in '{split}'. Run Module 6 first.")
    X_train, y_train = np.load(split / "X_train.npy"), np.load(split / "y_train.npy")
    X_test, y_test = np.load(split / "X_test.npy"), np.load(split / "y_test.npy")
    _validate(X_train, y_train)
    _validate(X_test, y_test)

    # An SVM can't read raw sensor readings, so describe each window with a few numbers
    train_features = make_features(X_train)
    test_features = make_features(X_test)

    model = train(train_features, y_train)

    # Round 2 was never used for training, so this score is an honest one
    evaluate(model, test_features, y_test)

    # If this is much higher than the test accuracy, the model is memorising
    print(f"train accuracy: {np.mean(model.predict(train_features) == y_train):.1%}")

    # Save the trained model so it doesn't have to be retrained every time
    joblib.dump(model, model_file)
    print(f"saved {model_file}")
    return model


def make_features(X):
    """Turn every window into one row of summary numbers (the features)."""
    return np.array([_window_features(window) for window in np.asarray(X, dtype=float)])


def _window_features(window):
    # window = one snapshot: each row is a reading, each column a sensor channel
    # (acc x y z, gyr x y z, grav x y z - the same order as Module 3)

    # Add the overall strength of the accelerometer and gyroscope.
    # It stays the same whichever way the phone is facing.
    acc_mag = np.linalg.norm(window[:, 0:3], axis=1)
    gyr_mag = np.linalg.norm(window[:, 3:6], axis=1)
    window = np.column_stack([window, acc_mag, gyr_mag])

    centered = window - window.mean(axis=0)
    above = centered > 0

    # Strongest rhythm of each signal (walking is about 2 Hz, typing has no steady rhythm)
    strength = np.abs(np.fft.rfft(centered, axis=0))
    freqs = np.fft.rfftfreq(len(window), d=1 / RATE_HZ)
    dom_freq = freqs[strength.argmax(axis=0)]

    features = [
        window.std(axis=0),                             # how much the signal varies
        window.max(axis=0) - window.min(axis=0),        # range: the biggest swing
        np.abs(np.diff(window, axis=0)).mean(axis=0),   # jerk: jitter between readings
        (above[1:] != above[:-1]).mean(axis=0),         # how often it crosses its average
        dom_freq,                                       # strongest rhythm in Hz
    ]
    if not MOTION_ONLY:
        # These depend on how the phone is tilted, not on how it moves
        features += [window.mean(axis=0), window.min(axis=0), window.max(axis=0)]

    return np.concatenate(features)


def train(features, labels):
    # "balanced" stops a state with more windows from being favoured
    svm = SVC(kernel="rbf", class_weight="balanced")

    model = make_pipeline(
        # Put every feature on the same scale, otherwise the SVM favours the big numbers
        StandardScaler(),
        # Turn the SVM's hard answers into likelihoods, like "70% A, 20% A_prime"
        CalibratedClassifierCV(svm),
    )
    return model.fit(features, labels)


def evaluate(model, features, labels):
    guesses = model.predict(features)
    states = model.classes_.tolist()
    print(f"test accuracy ({len(states)} states): {np.mean(guesses == labels):.1%}")

    # Shows which states get mixed up: rows = true state, columns = model's answer
    print(f"confusion matrix, order {states}:")
    print(confusion_matrix(labels, guesses, labels=states))

    # Without A or A_prime in the data, everything would count as Away
    if not np.isin(PRESENT_STATES, states).any():
        print(f"Warning: none of {PRESENT_STATES} in the labels, Present/Away means nothing here")

    truly_present = np.isin(labels, PRESENT_STATES)
    correct = is_present(model, features) == truly_present
    print(f"test accuracy (Present/Away): {correct.mean():.1%}")


def is_present(model, features):
    """True = Present, False = Away. One answer per window."""
    likelihood = model.predict_proba(features)    # one column per state

    # Present likelihood = A + A_prime. 50% or more counts as Present.
    present_columns = np.isin(model.classes_, PRESENT_STATES)
    return likelihood[:, present_columns].sum(axis=1) >= 0.5


def predict_recording(model, X):
    """Verdict for ONE new recording. X = its windows, in time order."""
    present = is_present(model, make_features(X))

    # People don't flip between Present and Away every few seconds,
    # so each answer becomes a majority vote over the last few windows
    smoothed = np.array([present[max(0, i - SMOOTH_WINDOWS + 1): i + 1].mean() >= 0.5
                         for i in range(len(present))])

    verdict = "Present" if smoothed.mean() >= 0.5 else "Away"
    return verdict, smoothed


def _validate(X, y):
    # Every window needs exactly one label
    if len(X) != len(y):
        raise ValueError(f"Length mismatch: X={len(X)}, y={len(y)}")

    # Windows must be shaped (windows, readings, 9 sensor channels)
    if X.ndim != 3 or X.shape[2] != 9:
        raise ValueError(f"Expected X shaped (windows, readings, 9), got {X.shape}")


if __name__ == "__main__":
    # Uses data/split unless another folder is given: python Work.py split_test
    train_and_test(sys.argv[1] if len(sys.argv) > 1 else "data/split")
