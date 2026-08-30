import os
import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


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

MODEL_PATH = os.path.join(
    SCRIPT_DIR,
    "models",
    "hey_comet_kws.keras"
)


# ============================================================
# AUDIO SETTINGS
# MUST MATCH TRAINING SCRIPT
# ============================================================

SAMPLE_RATE = 16000
DURATION = 2.0

NUM_SAMPLES = int(
    SAMPLE_RATE * DURATION
)


# ============================================================
# MEL SETTINGS
# MUST MATCH TRAINING SCRIPT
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
# AUDIO → FEATURES
# ============================================================

def audio_to_features(filepath):

    audio, sr = librosa.load(
        filepath,
        sr=SAMPLE_RATE,
        mono=True
    )


    # Force exactly 2 seconds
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


    # Mel spectrogram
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


    # Log Mel
    log_mel = librosa.power_to_db(
        mel,
        ref=np.max
    )


    # Same normalization as training
    mean = np.mean(
        log_mel
    )

    std = np.std(
        log_mel
    )

    log_mel = (
        log_mel - mean
    ) / (
        std + 1e-6
    )


    return log_mel


# ============================================================
# LOAD DATASET
# ============================================================

X = []
y = []


print("Loading dataset...")


for label in CLASSES:

    folder = os.path.join(
        DATASET_DIR,
        label
    )


    files = [

        f for f in os.listdir(folder)

        if f.lower().endswith(".wav")

    ]


    for filename in files:

        filepath = os.path.join(
            folder,
            filename
        )

        features = audio_to_features(
            filepath
        )

        X.append(
            features
        )

        y.append(
            label
        )


X = np.array(
    X,
    dtype=np.float32
)

X = np.expand_dims(
    X,
    axis=-1
)

y = np.array(
    y
)


# ============================================================
# ENCODE LABELS
# ============================================================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(
    y
)


# ============================================================
# RECREATE EXACT TEST SPLIT
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(

    X,

    y_encoded,

    test_size=0.30,

    random_state=42,

    stratify=y_encoded

)


X_val, X_test, y_val, y_test = train_test_split(

    X_temp,

    y_temp,

    test_size=0.50,

    random_state=42,

    stratify=y_temp

)


print()

print(
    "Test samples:",
    len(X_test)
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
# FALSE WAKE UPS
# ============================================================

hey_robot_index = list(
    encoder.classes_
).index(
    "hey_robot"
)


false_wakeups = np.sum(

    (y_test != hey_robot_index) &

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
# DISPLAY MATRIX
# ============================================================

display = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=encoder.classes_

)

display.plot()

plt.title(
    "KWS Confusion Matrix"
)

plt.show()