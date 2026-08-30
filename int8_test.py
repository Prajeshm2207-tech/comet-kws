import os
import numpy as np
import librosa
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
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


MODEL_DIR = os.path.join(
    SCRIPT_DIR,
    "models"
)


TFLITE_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hey_robot_kws_v2_int8.tflite"
)


MEAN_PATH = os.path.join(
    MODEL_DIR,
    "feature_mean.npy"
)


STD_PATH = os.path.join(
    MODEL_DIR,
    "feature_std.npy"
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
# LOG-MEL SETTINGS
# MUST MATCH TRAINING
# ============================================================

N_MELS = 40

N_FFT = 512

HOP_LENGTH = 160

WIN_LENGTH = 400


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "hey_robot",
    "silence",
    "unknown"
]


# ============================================================
# LOAD NORMALIZATION VALUES
# ============================================================

print()
print("=" * 60)
print("LOADING NORMALIZATION VALUES")
print("=" * 60)


feature_mean = np.load(
    MEAN_PATH
)


feature_std = np.load(
    STD_PATH
)


# ============================================================
# LOAD TFLITE MODEL
# ============================================================

print()
print("=" * 60)
print("LOADING INT8 MODEL")
print("=" * 60)


interpreter = tf.lite.Interpreter(
    model_path=TFLITE_MODEL_PATH
)


interpreter.allocate_tensors()


input_details = (
    interpreter.get_input_details()[0]
)


output_details = (
    interpreter.get_output_details()[0]
)


print()

print(
    "Input shape:",
    input_details["shape"]
)


print(
    "Input dtype:",
    input_details["dtype"]
)


print(
    "Input quantization:",
    input_details["quantization"]
)


print()

print(
    "Output shape:",
    output_details["shape"]
)


print(
    "Output dtype:",
    output_details["dtype"]
)


print(
    "Output quantization:",
    output_details["quantization"]
)


# ============================================================
# AUDIO → FEATURES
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


    features = (

        log_mel - feature_mean

    ) / (

        feature_std + 1e-6

    )


    return features.astype(
        np.float32
    )


# ============================================================
# QUANTIZE MODEL INPUT
# ============================================================

input_scale, input_zero_point = (
    input_details["quantization"]
)


def quantize_input(features):


    quantized = np.round(

        features /
        input_scale

        +

        input_zero_point

    )


    quantized = np.clip(

        quantized,

        -128,

        127

    )


    return quantized.astype(
        np.int8
    )


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("=" * 60)
print("LOADING DATASET")
print("=" * 60)


X = []

y = []


for label_index, label_name in enumerate(
    CLASS_NAMES
):


    label_folder = os.path.join(

        DATASET_DIR,

        label_name

    )


    if not os.path.exists(
        label_folder
    ):

        print(
            "WARNING: Folder not found:",
            label_folder
        )

        continue


    files = [

        f for f in os.listdir(
            label_folder
        )

        if f.lower().endswith(
            ".wav"
        )

    ]


    print(

        f"{label_name}: "
        f"{len(files)} files"

    )


    for filename in files:


        filepath = os.path.join(

            label_folder,

            filename

        )


        try:


            audio, _ = librosa.load(

                filepath,

                sr=SAMPLE_RATE,

                mono=True

            )


            # ----------------------------------------------
            # FORCE EXACTLY 2 SECONDS
            # ----------------------------------------------

            if len(audio) < NUM_SAMPLES:


                audio = np.pad(

                    audio,

                    (

                        0,

                        NUM_SAMPLES -
                        len(audio)

                    )

                )


            elif len(audio) > NUM_SAMPLES:


                audio = audio[
                    :NUM_SAMPLES
                ]


            features = audio_to_features(
                audio
            )


            X.append(
                features
            )


            y.append(
                label_index
            )


        except Exception as e:


            print(
                "Error loading:",
                filepath
            )

            print(
                e
            )


# ============================================================
# CONVERT TO NUMPY
# ============================================================

X = np.array(

    X,

    dtype=np.float32

)


y = np.array(
    y
)


print()

print(
    "Total samples:",
    len(X)
)


print(
    "Feature shape:",
    X.shape
)


# ============================================================
# RECREATE SAME TEST SPLIT
# ============================================================

print()
print("=" * 60)
print("CREATING TEST SPLIT")
print("=" * 60)


indices = np.arange(
    len(X)
)


train_indices, test_indices = train_test_split(

    indices,

    test_size=0.2,

    random_state=42,

    stratify=y

)


X_test = X[
    test_indices
]


y_test = y[
    test_indices
]


print(
    "Test samples:",
    len(X_test)
)


# ============================================================
# RUN INT8 INFERENCE
# ============================================================

print()
print("=" * 60)
print("TESTING INT8 MODEL")
print("=" * 60)


predictions = []


for i in range(
    len(X_test)
):


    features = X_test[i]


    # ----------------------------------------------
    # Add batch and channel dimensions
    #
    # (40, 201)
    # ↓
    # (1, 40, 201, 1)
    # ----------------------------------------------

    input_data = np.expand_dims(

        features,

        axis=-1

    )


    input_data = np.expand_dims(

        input_data,

        axis=0

    )


    # ----------------------------------------------
    # QUANTIZE FLOAT FEATURES → INT8
    # ----------------------------------------------

    input_int8 = quantize_input(
        input_data
    )


    # ----------------------------------------------
    # SET INPUT
    # ----------------------------------------------

    interpreter.set_tensor(

        input_details[
            "index"
        ],

        input_int8

    )


    # ----------------------------------------------
    # RUN MODEL
    # ----------------------------------------------

    interpreter.invoke()


    # ----------------------------------------------
    # GET INT8 OUTPUT
    # ----------------------------------------------

    output_int8 = interpreter.get_tensor(

        output_details[
            "index"
        ]

    )[0]


    # ----------------------------------------------
    # DEQUANTIZE OUTPUT
    # ----------------------------------------------

    output_scale, output_zero_point = (

        output_details[
            "quantization"
        ]

    )


    output_float = (

        output_int8.astype(
            np.float32
        )

        -

        output_zero_point

    ) * output_scale


    predicted_class = int(

        np.argmax(
            output_float
        )

    )


    predictions.append(
        predicted_class
    )


# ============================================================
# RESULTS
# ============================================================

accuracy = accuracy_score(

    y_test,

    predictions

)


print()

print("=" * 60)
print("INT8 TEST RESULTS")
print("=" * 60)


print()

print(
    f"Accuracy: "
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

        predictions,

        target_names=CLASS_NAMES

    )

)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)


cm = confusion_matrix(

    y_test,

    predictions

)


print(
    cm
)


# ============================================================
# FALSE WAKE-UPS
# ============================================================

false_wakeups = 0


for true_label, predicted_label in zip(

    y_test,

    predictions

):


    if (

        true_label != 0

        and

        predicted_label == 0

    ):

        false_wakeups += 1


print()

print("=" * 60)
print("FALSE WAKE-UPS")
print("=" * 60)


print(

    f"{false_wakeups} "
    f"out of "
    f"{len(y_test)} "
    f"test samples"

)


# ============================================================
# MISSED WAKE WORDS
# ============================================================

missed_wake_words = 0


for true_label, predicted_label in zip(

    y_test,

    predictions

):


    if (

        true_label == 0

        and

        predicted_label != 0

    ):

        missed_wake_words += 1


print()

print("=" * 60)
print("MISSED WAKE WORDS")
print("=" * 60)


hey_robot_count = np.sum(
    y_test == 0
)


print(

    f"{missed_wake_words} "
    f"out of "
    f"{hey_robot_count} "
    f"Hey Robot samples"

)