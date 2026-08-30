import os
import time
import numpy as np
import librosa
import tensorflow as tf
import sounddevice as sd


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    SCRIPT_DIR,
    "models"
)


MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hey_robot_kws_v2.keras"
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
# MEL SETTINGS
# MUST MATCH TRAINING
# ============================================================

N_MELS = 40

N_FFT = 512

HOP_LENGTH = 160

WIN_LENGTH = 400


# ============================================================
# LIVE DETECTION SETTINGS
# ============================================================

# Analyze audio every 0.5 seconds
STEP_DURATION = 0.5

STEP_SAMPLES = int(
    SAMPLE_RATE * STEP_DURATION
)


# Detection threshold
DETECTION_THRESHOLD = 0.80


# Prevent repeated detections
COOLDOWN_SECONDS = 2.0


# ============================================================
# CLASS NAMES
#
# LabelEncoder sorted them alphabetically:
#
# 0 -> hey_robot
# 1 -> silence
# 2 -> unknown
# ============================================================

CLASS_NAMES = [

    "hey_robot",

    "silence",

    "unknown"

]


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 60)
print("LOADING KWS MODEL")
print("=" * 60)


model = tf.keras.models.load_model(
    MODEL_PATH
)


print(
    "Model loaded successfully."
)


# ============================================================
# LOAD NORMALIZATION VALUES
# ============================================================

feature_mean = np.load(
    MEAN_PATH
)


feature_std = np.load(
    STD_PATH
)


print(
    "Feature mean:",
    feature_mean
)


print(
    "Feature std:",
    feature_std
)


# ============================================================
# AUDIO → LOG MEL FEATURES
# ============================================================

def audio_to_features(audio):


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
    # LOG MEL
    #
    # MUST MATCH TRAINING:
    #
    # librosa.power_to_db(mel, ref=1.0)
    # --------------------------------------------------------

    log_mel = librosa.power_to_db(

        mel,

        ref=1.0

    )


    # --------------------------------------------------------
    # SAME NORMALIZATION AS TRAINING
    # --------------------------------------------------------

    features = (

        log_mel - feature_mean

    ) / (

        feature_std + 1e-6

    )


    return features.astype(
        np.float32
    )


# ============================================================
# PREDICT AUDIO
# ============================================================

def predict_audio(audio):


    features = audio_to_features(
        audio
    )


    # Add dimensions:
    #
    # (40, 201)
    #
    # becomes
    #
    # (1, 40, 201, 1)

    features = np.expand_dims(
        features,
        axis=-1
    )


    features = np.expand_dims(
        features,
        axis=0
    )


    prediction = model.predict(

        features,

        verbose=0

    )[0]


    predicted_index = int(
        np.argmax(
            prediction
        )
    )


    predicted_label = CLASS_NAMES[
        predicted_index
    ]


    confidence = float(
        prediction[
            predicted_index
        ]
    )


    hey_robot_probability = float(
        prediction[0]
    )


    return (

        predicted_label,

        confidence,

        hey_robot_probability,

        prediction

    )


# ============================================================
# MAIN
# ============================================================

print()
print("=" * 60)
print("LIVE HEY ROBOT DETECTOR")
print("=" * 60)

print()
print(
    "Listening using laptop microphone..."
)

print(
    "Say: HEY ROBOT"
)

print(
    "Press CTRL + C to stop."
)

print()
print(
    f"Detection threshold: "
    f"{DETECTION_THRESHOLD * 100:.0f}%"
)

print(
    f"Analysis interval: "
    f"{STEP_DURATION} seconds"
)

print()


# ============================================================
# CREATE INITIAL 2-SECOND BUFFER
# ============================================================

audio_buffer = np.zeros(

    NUM_SAMPLES,

    dtype=np.float32

)


last_detection_time = 0


try:


    # ========================================================
    # OPEN MICROPHONE
    # ========================================================

    with sd.InputStream(

        samplerate=SAMPLE_RATE,

        channels=1,

        dtype="float32",

        blocksize=STEP_SAMPLES

    ) as stream:


        while True:


            # ------------------------------------------------
            # READ NEW AUDIO
            # ------------------------------------------------

            audio_block, overflowed = stream.read(

                STEP_SAMPLES

            )


            if overflowed:

                print(
                    "WARNING: Audio overflow"
                )


            # Convert (N, 1) → (N,)
            audio_block = audio_block.flatten()


            # ------------------------------------------------
            # UPDATE ROLLING BUFFER
            #
            # Remove oldest 0.5 seconds
            # Add newest 0.5 seconds
            # ------------------------------------------------

            audio_buffer = np.roll(

                audio_buffer,

                -STEP_SAMPLES

            )


            audio_buffer[
                -STEP_SAMPLES:
            ] = audio_block


            # ------------------------------------------------
            # RUN MODEL
            # ------------------------------------------------

            (

                predicted_label,

                confidence,

                hey_robot_probability,

                raw_prediction

            ) = predict_audio(

                audio_buffer

            )


            # ------------------------------------------------
            # DISPLAY CURRENT RESULT
            # ------------------------------------------------

            print(

                f"\r"

                f"HEY: "

                f"{hey_robot_probability * 100:6.2f}%   "

                f"Predicted: "

                f"{predicted_label:10s} "

                f"{confidence * 100:6.2f}%",

                end="",

                flush=True

            )


            # ------------------------------------------------
            # DETECT WAKE WORD
            # ------------------------------------------------

            current_time = time.time()


            if (

                predicted_label == "hey_robot"

                and

                hey_robot_probability >=
                DETECTION_THRESHOLD

                and

                current_time -
                last_detection_time >=
                COOLDOWN_SECONDS

            ):


                print()

                print()

                print(
                    "🚀 HEY ROBOT DETECTED!"
                )

                print(
                    f"Confidence: "
                    f"{hey_robot_probability * 100:.2f}%"
                )

                print()

                last_detection_time = (
                    current_time
                )


except KeyboardInterrupt:

    print()

    print()

    print(
        "Stopping detector..."
    )

    print(
        "Microphone closed."
    )