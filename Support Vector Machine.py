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
WINDOW_SIZE = 128                   # contract: Module 4 cuts 128-sample windows
STEP = 64                           # contract: Module 4 starts a window every 64 samples
STATE_NAMES = {0: "A", 1: "A_prime", 2: "B", 3: "C"}   # same numbers as LABEL_TO_ID in DataCleaner.py
PRESENT_STATES = ["A", "A_prime"]   # every other state counts as Away
MOTION_ONLY = True                  # True = ignore how the phone is tilted
SMOOTH_SECONDS = 30                 # how far back the majority vote looks
MODEL_FILE = "afk_model_svm.joblib"


def train_and_test(split_dir="data/split", model_file=MODEL_FILE):
    """
    Input:  folder with the four .npy files from Module 6
    Output: the trained model; it is also saved to model_file
    """

    # 1. load the four files Module 6 saved
    split = Path(split_dir)
    assert (split / "X_train.npy").exists(), f"no Module 6 files in '{split}': run Module 6 first"
    X_train, y_train = np.load(split / "X_train.npy"), np.load(split / "y_train.npy")
    X_test, y_test = np.load(split / "X_test.npy"), np.load(split / "y_test.npy")

    # 2. make sure the data is what Modules 4 and 5 promised
    check_windows(X_train, y_train)
    check_windows(X_test, y_test)

    # 3. the data cleaner saves the states as numbers; turn them back into names
    y_train, y_test = name_states(y_train), name_states(y_test)

    # 4. an SVM can't read raw sensor readings, so describe each window with a few numbers
    train_features = make_features(X_train)
    test_features = make_features(X_test)

    # 5. learn from round 1
    model = train(train_features, y_train)

    # 6. test on round 2: it was never used for training, so the score is an honest one
    evaluate(model, test_features, y_test)

    # 7. if this is much higher than the test accuracy, the model is memorising
    print(f"train accuracy: {np.mean(model.predict(train_features) == y_train):.1%}")

    # 8. save the trained model so it doesn't have to be retrained every time
    joblib.dump(model, model_file)
    print(f"saved {model_file}")
    return model


def make_features(X):
    """
    Input:  windows array (n, 128, 9) from Module 4
    Output: features array, one row of summary numbers per window
    """
    return np.array([window_features(window) for window in np.asarray(X, dtype=float)])


def window_features(window):
    """
    Input:  one window (128, 9): each row is a reading, each column a sensor channel
            (acc x y z, gyr x y z, grav x y z - the same order as Modules 3 and 4)
    Output: one row of numbers describing how the phone moved in that window
    """

    # 1. add the overall strength of the accelerometer and gyroscope;
    #    it stays the same whichever way the phone is facing
    acc_mag = np.linalg.norm(window[:, 0:3], axis=1)
    gyr_mag = np.linalg.norm(window[:, 3:6], axis=1)
    window = np.column_stack([window, acc_mag, gyr_mag])

    # 2. shift every signal so its average is 0, and mark where it is above average
    centered = window - window.mean(axis=0)
    above = centered > 0

    # 3. strongest rhythm of each signal (walking is about 2 Hz, typing has no steady rhythm)
    strength = np.abs(np.fft.rfft(centered, axis=0))
    freqs = np.fft.rfftfreq(len(window), d=1 / RATE_HZ)
    dom_freq = freqs[strength.argmax(axis=0)]

    # 4. the movement features: one number per signal for each line
    features = [
        window.std(axis=0),                             # how much the signal varies
        window.max(axis=0) - window.min(axis=0),        # range: the biggest swing
        np.abs(np.diff(window, axis=0)).mean(axis=0),   # jerk: jitter between readings
        (above[1:] != above[:-1]).mean(axis=0),         # how often it crosses its average
        dom_freq,                                       # strongest rhythm in Hz
    ]

    # 5. these depend on how the phone is tilted, not on how it moves
    if not MOTION_ONLY:
        features += [window.mean(axis=0), window.min(axis=0), window.max(axis=0)]

    # 6. join everything into one row
    return np.concatenate(features)


def train(features, labels):
    """
    Input:  features from make_features and the state of each window
    Output: the trained model
    """

    # 1. the SVM itself; "balanced" stops a state with more windows from being favoured
    svm = SVC(kernel="rbf", class_weight="balanced")

    # 2. chain the steps so they always run together
    model = make_pipeline(
        # put every feature on the same scale, otherwise the SVM favours the big numbers
        StandardScaler(),
        # turn the SVM's hard answers into likelihoods, like "70% A, 20% A_prime"
        CalibratedClassifierCV(svm),
    )

    # 3. learn from the training windows
    return model.fit(features, labels)


def evaluate(model, features, labels):
    """
    Input:  trained model, features and the true state of each window
    Output: nothing returned; prints how well the model did
    """

    # 1. ask the model for the state of every window
    guesses = model.predict(features)
    states = model.classes_.tolist()
    print(f"test accuracy ({len(states)} states): {np.mean(guesses == labels):.1%}")

    # 2. show which states get mixed up: rows = true state, columns = model's answer
    print(f"confusion matrix, order {states}:")
    print(confusion_matrix(labels, guesses, labels=states))

    # 3. without A or A_prime in the data, everything would count as Away
    if not np.isin(PRESENT_STATES, states).any():
        print(f"Warning: none of {PRESENT_STATES} in the labels, Present/Away means nothing here")

    # 4. group the states and score the answer that matters: Present or Away
    truly_present = np.isin(labels, PRESENT_STATES)
    correct = is_present(model, features) == truly_present
    print(f"test accuracy (Present/Away): {correct.mean():.1%}")


def is_present(model, features):
    """
    Input:  trained model and features
    Output: one True (Present) or False (Away) per window
    """

    # 1. likelihood of each state, one column per state
    likelihood = model.predict_proba(features)

    # 2. Present likelihood = A + A_prime; 50% or more counts as Present
    present_columns = np.isin(model.classes_, PRESENT_STATES)
    return likelihood[:, present_columns].sum(axis=1) >= 0.5


def predict_recording(model, X):
    """
    Input:  trained model and the windows (n, 128, 9) of ONE new recording, in time order
    Output: verdict ("Present" or "Away") and the smoothed answer of each window
    """

    # 1. Present or Away for each window on its own
    present = is_present(model, make_features(X))

    # 2. how many windows fit in SMOOTH_SECONDS (a new window starts every STEP samples)
    span = round(SMOOTH_SECONDS * RATE_HZ / STEP)

    # 3. people don't flip between Present and Away every few seconds,
    #    so each answer becomes a majority vote over the last windows
    smoothed = np.array([present[max(0, i - span + 1): i + 1].mean() >= 0.5
                         for i in range(len(present))])

    # 4. the verdict is the answer that covers most of the recording
    verdict = "Present" if smoothed.mean() >= 0.5 else "Away"
    return verdict, smoothed


def name_states(y):
    """
    Input:  the state of each window, as numbers (0 to 3) or already as names
    Output: the state of each window as a name: A, A_prime, B or C
    """
    if np.issubdtype(y.dtype, np.number):
        return np.array([STATE_NAMES[number] for number in y])
    return y


def check_windows(X, y):
    # 1. every window needs exactly one label
    assert len(X) == len(y), f"X and y are not the same length: {len(X)} vs {len(y)}"

    # 2. same shape check as Modules 4 and 5
    assert X.ndim == 3 and X.shape[1:] == (WINDOW_SIZE, 9), f"bad shape: {X.shape}"


if __name__ == "__main__":
    # uses data/split unless another folder is given, for example:
    # python "Support Vector Machine.py" split_test
    train_and_test(sys.argv[1] if len(sys.argv) > 1 else "data/split")
