import os
import numpy as np
import librosa
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_DIR = os.path.join(
    SCRIPT_DIR,
    "dataset"
)

MODEL_DIR = os.path.join(
    SCRIPT_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hey_comet_kws_v2.keras"
)


# ============================================================
# AUDIO SETTINGS
# MUST MATCH TRAINING
# ============================================================

SAMPLE_RATE = 16000
DURATION = 2.0

NUM_SAMPLES = int(
    SAMPLE_RATE * DURATION
)


# ============================================================
# MEL SETTINGS
# ============================================================

N_MELS = 40
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400


# ============================================================
# CLASSES
# ============================================================

CLASSES = [
    "hey_comet",
    "unknown",
    "silence"
]


# ============================================================
# LOAD NORMALIZATION VALUES
# ============================================================

mean = np.load(
    os.path.join(
        MODEL_DIR,
        "feature_mean.npy"
    )
)

std = np.load(
    os.path.join(
        MODEL_DIR,
        "feature_std.npy"
    )
)


print("Feature mean:", mean)
print("Feature std :", std)


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(filepath):

    audio, _ = librosa.load(
        filepath,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) < NUM_SAMPLES:

        audio = np.pad(
            audio,
            (
                0,
                NUM_SAMPLES - len(audio)
            )
        )

    else:

        audio = audio[
            :NUM_SAMPLES
        ]

    return audio.astype(
        np.float32
    )


# ============================================================
# AUDIO → LOG MEL
# ============================================================

def audio_to_features(audio):

    mel = librosa.feature.melspectrogram(

        y=audio,

        sr=SAMPLE_RATE,

        n_fft=N_FFT,

        hop_length=HOP_LENGTH,

        win_length=WIN_LENGTH,

        n_mels=N_MELS,

        fmin=20,

        fmax=8000

    )


    log_mel = librosa.power_to_db(

        mel,

        ref=1.0

    )


    return log_mel.astype(
        np.float32
    )


# ============================================================
# LOAD DATASET
# ============================================================

filepaths = []
labels = []


print()
print("=" * 60)
print("LOADING DATASET")
print("=" * 60)


for label in CLASSES:

    folder = os.path.join(
        DATASET_DIR,
        label
    )


    files = [

        f for f in os.listdir(folder)

        if f.lower().endswith(".wav")

    ]


    print(
        label,
        ":",
        len(files)
    )


    for filename in files:

        filepaths.append(

            os.path.join(
                folder,
                filename
            )

        )

        labels.append(
            label
        )


filepaths = np.array(
    filepaths
)

labels = np.array(
    labels
)


# ============================================================
# ENCODE LABELS
# ============================================================

encoder = LabelEncoder()

y = encoder.fit_transform(
    labels
)


# ============================================================
# RECREATE EXACT SPLIT
# ============================================================

paths_train, paths_temp, y_train, y_temp = (
    train_test_split(

        filepaths,

        y,

        test_size=0.30,

        random_state=42,

        stratify=y

    )
)


paths_val, paths_test, y_val, y_test = (
    train_test_split(

        paths_temp,

        y_temp,

        test_size=0.50,

        random_state=42,

        stratify=y_temp

    )
)


# ============================================================
# CREATE TEST FEATURES
# ============================================================

X_test = []


print()
print("Creating test features...")


for filepath in paths_test:

    audio = load_audio(
        filepath
    )

    features = audio_to_features(
        audio
    )


    # IMPORTANT:
    # Same training normalization

    features = (

        features - mean

    ) / (

        std + 1e-6

    )


    X_test.append(
        features
    )


X_test = np.array(

    X_test,

    dtype=np.float32

)


X_test = np.expand_dims(

    X_test,

    axis=-1

)


# ============================================================
# LOAD MODEL
# ============================================================

model = tf.keras.models.load_model(

    MODEL_PATH

)


# ============================================================
# PREDICT
# ============================================================

predictions = model.predict(

    X_test,

    verbose=0

)


y_pred = np.argmax(

    predictions,

    axis=1

)


# ============================================================
# ACCURACY
# ============================================================

accuracy = np.mean(

    y_pred == y_test

)


print()
print("=" * 60)
print("TEST ACCURACY")
print("=" * 60)

print(

    f"{accuracy * 100:.2f}%"

)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(

    classification_report(

        y_test,

        y_pred,

        target_names=encoder.classes_

    )

)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    y_pred

)


print()
print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)


# ============================================================
# FALSE WAKE-UPS
# ============================================================

hey_robot_index = list(

    encoder.classes_

).index(

    "hey_comet"

)


false_wakeups = np.sum(

    (y_test != hey_robot_index)

    &

    (y_pred == hey_robot_index)

)


print()
print("=" * 60)
print("FALSE WAKE-UPS")
print("=" * 60)

print(

    false_wakeups,

    "out of",

    len(y_test),

    "test samples"

)


# ============================================================
# MISSED WAKE WORDS
# ============================================================

missed_wakewords = np.sum(

    (y_test == hey_robot_index)

    &

    (y_pred != hey_robot_index)

)


print()
print("=" * 60)
print("MISSED WAKE WORDS")
print("=" * 60)

print(

    missed_wakewords,

    "out of",

    np.sum(

        y_test == hey_robot_index

    ),

    "Hey Robot samples"

)


# ============================================================
# CONFUSION MATRIX GRAPH
# ============================================================

display = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=encoder.classes_

)

display.plot()

plt.title(

    "KWS V2 Confusion Matrix"

)

plt.show()