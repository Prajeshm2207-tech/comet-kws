import os
import time
import serial
import numpy as np
import librosa
import tensorflow as tf


# ============================================================
# ESP32 SERIAL SETTINGS
# ============================================================

PORT = "COM15"          # CHANGE TO YOUR ESP32 COM PORT
BAUD_RATE = 921600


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
    "hey_comet_kws_v2.keras"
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
# LIVE PROCESSING SETTINGS
# ============================================================

# We analyze every 0.5 seconds

BLOCK_DURATION = 0.5

BLOCK_SAMPLES = int(
    SAMPLE_RATE * BLOCK_DURATION
)


# Each sample is int16 = 2 bytes

BLOCK_BYTES = (
    BLOCK_SAMPLES * 2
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
# DETECTION SETTINGS
# ============================================================

DETECTION_THRESHOLD = 0.50

COOLDOWN_SECONDS = 2.0


# ============================================================
# CLASS NAMES
#
# LabelEncoder alphabetical order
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
    "Model loaded successfully!"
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
    "Feature Mean:",
    feature_mean
)


print(
    "Feature Std :",
    feature_std
)


# ============================================================
# AUDIO → LOG-MEL FEATURES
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
    # MUST MATCH TRAINING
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
# MODEL PREDICTION
# ============================================================

def predict_audio(audio):


    # Convert audio to Log-Mel

    features = audio_to_features(
        audio
    )


    # Original shape:
    #
    # (40, 201)
    #
    # Add channel:
    #
    # (40, 201, 1)
    #
    # Add batch:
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


    # Run model

    prediction = model.predict(

        features,

        verbose=0

    )[0]


    # Get predicted class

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


    # Probability specifically for hey_robot

    hey_probability = float(
        prediction[0]
    )


    return (

        predicted_label,

        confidence,

        hey_probability,

        prediction

    )


# ============================================================
# READ EXACT NUMBER OF BYTES
#
# Serial data can arrive in pieces.
# This function guarantees we receive
# exactly the requested number of bytes.
# ============================================================

def read_exact(
    ser,
    size
):

    data = bytearray()


    while len(data) < size:


        remaining = (
            size - len(data)
        )


        chunk = ser.read(
            remaining
        )


        if chunk:

            data.extend(
                chunk
            )


    return bytes(
        data
    )


# ============================================================
# CONNECT TO ESP32
# ============================================================

print()
print("=" * 60)
print("CONNECTING TO ESP32")
print("=" * 60)


try:

    ser = serial.Serial(

        PORT,

        BAUD_RATE,

        timeout=1

    )

except Exception as e:

    print()

    print(
        "ERROR: Cannot open ESP32 serial port."
    )

    print(
        "Check PORT value and close Arduino Serial Monitor."
    )

    print()

    print(e)

    raise SystemExit


print()

print(
    "Serial port opened."
)


# ============================================================
# ESP32 CAN RESET WHEN SERIAL PORT OPENS
# ============================================================

print(
    "Waiting for ESP32 boot..."
)


time.sleep(4)


# ============================================================
# DISPLAY ANY TEXT ALREADY RECEIVED
#
# READY is informational only.
# We do NOT depend on it.
# ============================================================

print(
    "Checking ESP32 messages..."
)


while ser.in_waiting:

    line = ser.readline()

    try:

        text = line.decode(

            errors="ignore"

        ).strip()


        if text:

            print(
                "ESP32:",
                text
            )

    except:

        pass


# ============================================================
# SEND START COMMAND
# ============================================================

print()

print(
    "Sending START command..."
)


# Clear any old data before starting

ser.reset_input_buffer()


ser.write(
    b"START\n"
)


ser.flush()


# ============================================================
# WAIT FOR STREAM_BEGIN
#
# This is the LAST text message before
# ESP32 starts sending binary PCM.
# ============================================================

print(
    "Waiting for STREAM_BEGIN..."
)


stream_started = False

start_time = time.time()


while (

    time.time() -
    start_time

    < 10

):


    line = ser.readline()


    if not line:

        continue


    try:

        text = line.decode(

            errors="ignore"

        ).strip()

    except:

        continue


    if text:

        print(
            "ESP32:",
            text
        )


    if text == "STREAM_BEGIN":

        stream_started = True

        break


# ============================================================
# CHECK STREAM STATUS
# ============================================================

if not stream_started:

    print()

    print(
        "ERROR: STREAM_BEGIN not received."
    )

    print()

    print(
        "Possible causes:"
    )

    print(
        "1. Wrong Arduino code uploaded"
    )

    print(
        "2. ESP32 COM port is wrong"
    )

    print(
        "3. Serial Monitor is still open"
    )

    print(
        "4. ESP32 did not receive START"
    )


    ser.close()

    raise SystemExit


# ============================================================
# IMPORTANT
#
# From here onward, ESP32 sends BINARY PCM.
#
# DO NOT use readline() anymore.
# ============================================================

print()

print(
    "AUDIO STREAM STARTED SUCCESSFULLY!"
)


print()

print("=" * 60)
print("LIVE ESP32 + INMP441 KWS TEST")
print("=" * 60)


print()

print(
    "Listening through INMP441..."
)


print(
    "Say: HEY ROBOT"
)


print()

print(
    f"Detection threshold: "
    f"{DETECTION_THRESHOLD * 100:.0f}%"
)


print(
    f"Analysis interval: "
    f"{BLOCK_DURATION} seconds"
)


print()

print(
    "Press CTRL + C to stop."
)


print()


# ============================================================
# CREATE INITIAL 2 SECOND BUFFER
#
# At startup it contains silence.
# ============================================================

audio_buffer = np.zeros(

    NUM_SAMPLES,

    dtype=np.float32

)


# ============================================================
# DETECTION COOLDOWN
# ============================================================

last_detection_time = 0


# ============================================================
# MAIN LIVE LOOP
# ============================================================

try:


    while True:


        # ----------------------------------------------------
        # RECEIVE 0.5 SECONDS OF PCM AUDIO
        #
        # 8000 samples
        # × 2 bytes/sample
        # =
        # 16000 bytes
        # ----------------------------------------------------

        raw_data = read_exact(

            ser,

            BLOCK_BYTES

        )


        # ----------------------------------------------------
        # BYTES → INT16 PCM
        # ----------------------------------------------------

        pcm = np.frombuffer(

            raw_data,

            dtype="<i2"

        )


        # ----------------------------------------------------
        # INT16 PCM → FLOAT32
        #
        # Range approximately:
        #
        # -32768 → -1
        # +32767 → +1
        # ----------------------------------------------------

        audio = pcm.astype(

            np.float32

        ) / 32768.0


        # ----------------------------------------------------
        # UPDATE 2 SECOND ROLLING BUFFER
        #
        # OLD:
        #
        # | A | B | C | D |
        #
        # New 0.5 sec:
        #
        # | B | C | D | NEW |
        # ----------------------------------------------------

        audio_buffer = np.roll(

            audio_buffer,

            -BLOCK_SAMPLES

        )


        audio_buffer[
            -BLOCK_SAMPLES:
        ] = audio


        # ----------------------------------------------------
        # RUN KWS MODEL
        # ----------------------------------------------------

        (

            predicted_label,

            confidence,

            hey_probability,

            raw_prediction

        ) = predict_audio(

            audio_buffer

        )


        # ----------------------------------------------------
        # LIVE DISPLAY
        # ----------------------------------------------------

        print(

            f"\r"

            f"HEY: "

            f"{hey_probability * 100:6.2f}%   "

            f"PREDICTED: "

            f"{predicted_label:10s} "

            f"{confidence * 100:6.2f}%",

            end="",

            flush=True

        )


        # ----------------------------------------------------
        # CHECK DETECTION
        # ----------------------------------------------------

        current_time = time.time()


        if (

            predicted_label == "hey_robot"

            and

            hey_probability >=
            DETECTION_THRESHOLD

            and

            (
                current_time -
                last_detection_time
            )

            >= COOLDOWN_SECONDS

        ):


            print()

            print()

            print(
                "🚀🚀🚀 HEY ROBOT DETECTED! 🚀🚀🚀"
            )


            print(

                f"Confidence: "
                f"{hey_probability * 100:.2f}%"

            )


            print()


            last_detection_time = (
                current_time
            )


# ============================================================
# STOP WITH CTRL + C
# ============================================================

except KeyboardInterrupt:


    print()

    print()

    print(
        "Stopping live detection..."
    )


    # Try to stop ESP32 stream

    try:

        ser.write(
            b"STOP\n"
        )


        ser.flush()


    except:

        pass


    # Close serial port

    ser.close()


    print(
        "ESP32 disconnected."
    )