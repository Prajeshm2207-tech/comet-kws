import os
import numpy as np
import librosa
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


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

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# AUDIO SETTINGS
# ============================================================

SAMPLE_RATE = 16000

# All recordings are 2 seconds
DURATION = 2.0

NUM_SAMPLES = int(
    SAMPLE_RATE * DURATION
)


# ============================================================
# LOG-MEL SETTINGS
# ============================================================

N_MELS = 40

N_FFT = 512

HOP_LENGTH = 160

WIN_LENGTH = 400


# ============================================================
# CLASSES
# ============================================================

CLASSES = [
    "hey_robot",
    "unknown",
    "silence"
]


# ============================================================
# AUDIO → LOG MEL
# ============================================================

def audio_to_features(filepath):

    # Load audio
    audio, sr = librosa.load(
        filepath,
        sr=SAMPLE_RATE,
        mono=True
    )


    # --------------------------------------------------------
    # FORCE EXACTLY 2 SECONDS
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # MEL SPECTROGRAM
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # CONVERT TO LOG SCALE
    # --------------------------------------------------------

    log_mel = librosa.power_to_db(

        mel,

        ref=np.max

    )


    # --------------------------------------------------------
    # NORMALIZE
    # --------------------------------------------------------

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


    print()
    print(
        f"{label}: {len(files)} files"
    )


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


print()
print("Converting to NumPy arrays...")


X = np.array(
    X,
    dtype=np.float32
)

y = np.array(
    y
)


print("Feature shape:", X.shape)


# ============================================================
# ADD CNN CHANNEL DIMENSION
# ============================================================

X = np.expand_dims(
    X,
    axis=-1
)


# ============================================================
# ENCODE LABELS
# ============================================================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(
    y
)


print()
print("Class mapping:")

for index, label in enumerate(
    encoder.classes_
):

    print(
        index,
        "->",
        label
    )


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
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
print("=" * 60)
print("DATASET SPLIT")
print("=" * 60)

print(
    "Training:",
    len(X_train)
)

print(
    "Validation:",
    len(X_val)
)

print(
    "Testing:",
    len(X_test)
)


# ============================================================
# TINY CNN MODEL
# ============================================================

model = tf.keras.Sequential([


    tf.keras.layers.Input(
        shape=X_train.shape[1:]
    ),


    # --------------------------------------------------------
    # SMALL CONVOLUTION LAYER
    # --------------------------------------------------------

    tf.keras.layers.Conv2D(

        filters=8,

        kernel_size=(3, 3),

        activation="relu",

        padding="same"

    ),


    tf.keras.layers.MaxPooling2D(

        pool_size=(2, 2)

    ),


    # --------------------------------------------------------
    # SECOND SMALL CONVOLUTION
    # --------------------------------------------------------

    tf.keras.layers.Conv2D(

        filters=16,

        kernel_size=(3, 3),

        activation="relu",

        padding="same"

    ),


    tf.keras.layers.MaxPooling2D(

        pool_size=(2, 2)

    ),


    # --------------------------------------------------------
    # GLOBAL POOLING
    # --------------------------------------------------------

    tf.keras.layers.GlobalAveragePooling2D(),


    # --------------------------------------------------------
    # SMALL DENSE LAYER
    # --------------------------------------------------------

    tf.keras.layers.Dense(

        16,

        activation="relu"

    ),


    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    tf.keras.layers.Dense(

        3,

        activation="softmax"

    )

])


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]

)


# ============================================================
# MODEL INFORMATION
# ============================================================

print()
print("=" * 60)
print("MODEL")
print("=" * 60)

model.summary()


# ============================================================
# EARLY STOPPING
# ============================================================

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=15,

    restore_best_weights=True

)


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 60)
print("TRAINING")
print("=" * 60)


history = model.fit(

    X_train,

    y_train,

    validation_data=(

        X_val,

        y_val

    ),

    epochs=100,

    batch_size=16,

    callbacks=[

        early_stopping

    ],

    verbose=1

)


# ============================================================
# TEST MODEL
# ============================================================

print()
print("=" * 60)
print("TESTING")
print("=" * 60)


test_loss, test_accuracy = model.evaluate(

    X_test,

    y_test,

    verbose=0

)


print()

print(
    f"Test Loss: {test_loss:.4f}"
)

print(
    f"Test Accuracy: {test_accuracy * 100:.2f}%"
)


# ============================================================
# SAVE KERAS MODEL
# ============================================================

keras_model_path = os.path.join(

    MODEL_DIR,

    "hey_robot_kws.keras"

)


model.save(

    keras_model_path

)


print()
print(
    "Saved Keras model:"
)

print(
    keras_model_path
)


# ============================================================
# SAVE CLASS LABELS
# ============================================================

labels_path = os.path.join(

    MODEL_DIR,

    "labels.txt"

)


with open(

    labels_path,

    "w"

) as f:

    for label in encoder.classes_:

        f.write(
            label + "\n"
        )


print()
print(
    "Saved labels:"
)

print(
    labels_path
)


# ============================================================
# MODEL SIZE
# ============================================================

keras_size = os.path.getsize(
    keras_model_path
)

print()

print(
    "Keras model size:",
    keras_size,
    "bytes"
)


print()
print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)