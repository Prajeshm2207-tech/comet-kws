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
    "hey_comet",
    "unknown",
    "silence"
]


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(filepath):

    audio, _ = librosa.load(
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

    return audio.astype(
        np.float32
    )


# ============================================================
# AUDIO AUGMENTATION
# ============================================================

def augment_audio(audio):

    augmented = audio.copy()


    # --------------------------------------------------------
    # RANDOM TIME SHIFT
    #
    # Maximum shift approximately +/- 300 ms
    # --------------------------------------------------------

    max_shift = int(
        0.30 * SAMPLE_RATE
    )

    shift = np.random.randint(
        -max_shift,
        max_shift + 1
    )

    augmented = np.roll(
        augmented,
        shift
    )


    # Remove wrapped audio
    if shift > 0:

        augmented[:shift] = 0

    elif shift < 0:

        augmented[shift:] = 0


    # --------------------------------------------------------
    # RANDOM VOLUME
    # --------------------------------------------------------

    gain = np.random.uniform(
        0.7,
        1.3
    )

    augmented = (
        augmented * gain
    )


    # --------------------------------------------------------
    # SMALL RANDOM NOISE
    # --------------------------------------------------------

    noise_level = np.random.uniform(
        0.001,
        0.01
    )

    noise = np.random.normal(

        0,

        noise_level,

        len(augmented)

    )


    augmented = (
        augmented + noise
    )


    # Prevent clipping
    augmented = np.clip(

        augmented,

        -1.0,

        1.0

    )


    return augmented.astype(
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


    # Convert power to log scale
    log_mel = librosa.power_to_db(

        mel,

        ref=1.0

    )


    return log_mel.astype(
        np.float32
    )


# ============================================================
# LOAD FILE PATHS AND LABELS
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
        len(files),
        "files"
    )


    for filename in files:

        filepath = os.path.join(
            folder,
            filename
        )

        filepaths.append(
            filepath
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
# TRAIN / VAL / TEST SPLIT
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


print()
print("=" * 60)
print("DATASET SPLIT")
print("=" * 60)

print(
    "Training:",
    len(paths_train)
)

print(
    "Validation:",
    len(paths_val)
)

print(
    "Testing:",
    len(paths_test)
)


# ============================================================
# CREATE FEATURES
# ============================================================

def create_features(
    paths,
    augment=False
):

    features = []

    for index, filepath in enumerate(
        paths
    ):

        audio = load_audio(
            filepath
        )


        # Original
        feature = audio_to_features(
            audio
        )

        features.append(
            feature
        )


        # ----------------------------------------------------
        # TRAINING AUGMENTATION
        # ----------------------------------------------------

        if augment:

            # Create two additional versions
            for _ in range(2):

                augmented = augment_audio(
                    audio
                )

                feature_aug = (
                    audio_to_features(
                        augmented
                    )
                )

                features.append(
                    feature_aug
                )


        if (
            index + 1
        ) % 50 == 0:

            print(
                "Processed:",
                index + 1,
                "/",
                len(paths)
            )


    return np.array(

        features,

        dtype=np.float32

    )


# ============================================================
# CREATE TRAINING FEATURES
# ============================================================

print()
print("Creating training features...")


X_train = create_features(

    paths_train,

    augment=True

)


# Repeat labels three times because:
#
# Original
# Augmentation 1
# Augmentation 2

y_train_aug = np.repeat(
    y_train,
    3
)


# ============================================================
# VALIDATION FEATURES
# ============================================================

print()
print("Creating validation features...")


X_val = create_features(

    paths_val,

    augment=False

)


# ============================================================
# TEST FEATURES
# ============================================================

print()
print("Creating test features...")


X_test = create_features(

    paths_test,

    augment=False

)


# ============================================================
# GLOBAL NORMALIZATION
#
# Calculate using ONLY training data
# ============================================================

mean = np.mean(
    X_train
)

std = np.std(
    X_train
)


X_train = (
    X_train - mean
) / (
    std + 1e-6
)


X_val = (
    X_val - mean
) / (
    std + 1e-6
)


X_test = (
    X_test - mean
) / (
    std + 1e-6
)


# ============================================================
# ADD CHANNEL DIMENSION
# ============================================================

X_train = np.expand_dims(
    X_train,
    axis=-1
)

X_val = np.expand_dims(
    X_val,
    axis=-1
)

X_test = np.expand_dims(
    X_test,
    axis=-1
)


print()

print(
    "Training feature shape:",
    X_train.shape
)


# ============================================================
# IMPROVED TINY CNN
# ============================================================

model = tf.keras.Sequential([


    tf.keras.layers.Input(

        shape=X_train.shape[1:]

    ),


    # --------------------------------------------------------
    # CNN BLOCK 1
    # --------------------------------------------------------

    tf.keras.layers.Conv2D(

        12,

        (3, 3),

        activation="relu",

        padding="same"

    ),


    tf.keras.layers.MaxPooling2D(

        (2, 2)

    ),


    # --------------------------------------------------------
    # CNN BLOCK 2
    # --------------------------------------------------------

    tf.keras.layers.Conv2D(

        24,

        (3, 3),

        activation="relu",

        padding="same"

    ),


    tf.keras.layers.MaxPooling2D(

        (2, 2)

    ),


    # --------------------------------------------------------
    # CNN BLOCK 3
    # --------------------------------------------------------

    tf.keras.layers.Conv2D(

        32,

        (3, 3),

        activation="relu",

        padding="same"

    ),


    # --------------------------------------------------------
    # GLOBAL POOLING
    # --------------------------------------------------------

    tf.keras.layers.GlobalAveragePooling2D(),


    tf.keras.layers.Dropout(
        0.25
    ),


    tf.keras.layers.Dense(

        24,

        activation="relu"

    ),


    tf.keras.layers.Dropout(
        0.20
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


print()
print("=" * 60)
print("MODEL")
print("=" * 60)

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

early_stopping = (
    tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=20,

        restore_best_weights=True

    )
)


reduce_lr = (
    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=8,

        min_lr=0.00001

    )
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

    y_train_aug,

    validation_data=(

        X_val,

        y_val

    ),

    epochs=150,

    batch_size=16,

    callbacks=[

        early_stopping,

        reduce_lr

    ],

    verbose=1

)


# ============================================================
# TEST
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


print(
    f"Test Loss: {test_loss:.4f}"
)

print(
    f"Test Accuracy: {test_accuracy * 100:.2f}%"
)


# ============================================================
# SAVE MODEL
# ============================================================

MODEL_PATH = os.path.join(

    MODEL_DIR,

    "hey_comet_kws_v2.keras"

)


model.save(
    MODEL_PATH
)


print()
print(
    "Model saved:"
)

print(
    MODEL_PATH
)


# ============================================================
# SAVE NORMALIZATION VALUES
# ============================================================

np.save(

    os.path.join(

        MODEL_DIR,

        "feature_mean.npy"

    ),

    mean

)


np.save(

    os.path.join(

        MODEL_DIR,

        "feature_std.npy"

    ),

    std

)


print()
print(
    "Feature normalization values saved."
)


print()
print(
    "Model size:",
    os.path.getsize(
        MODEL_PATH
    ),
    "bytes"
)


print()
print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)