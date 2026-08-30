import os
import time
import serial
import numpy as np
import librosa
import tensorflow as tf
import threading
import json
from http.server import SimpleHTTPRequestHandler, HTTPServer

# ============================================================
# UI SERVER STATE
# ============================================================
ui_state = {
    "hey_probability": 0.0,
    "is_detected": False
}

class UIRequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/status':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(ui_state).encode())
        else:
            if self.path == '/':
                self.path = '/index.html'
            super().do_GET()

    def log_message(self, format, *args):
        pass

def start_ui_server(script_dir):
    web_dir = os.path.join(script_dir, "web")
    os.chdir(web_dir)
    server = HTTPServer(('0.0.0.0', 8000), UIRequestHandler)
    print("\n" + "=" * 60)
    print("UI Server Started! Open http://localhost:8000 in your browser")
    print("=" * 60 + "\n")
    server.serve_forever()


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

ui_thread = threading.Thread(target=start_ui_server, args=(SCRIPT_DIR,), daemon=True)
ui_thread.start()

MODEL_DIR = os.path.join(
    SCRIPT_DIR,
    "models"
)

TFLITE_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hey_comet_kws_v2_int8.tflite"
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

BLOCK_DURATION = 0.5

BLOCK_SAMPLES = int(
    SAMPLE_RATE * BLOCK_DURATION
)

# int16 = 2 bytes per sample
BLOCK_BYTES = BLOCK_SAMPLES * 2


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


print("Mean:", feature_mean)
print("Std :", feature_std)


# ============================================================
# LOAD INT8 TFLITE MODEL
# ============================================================

print()
print("=" * 60)
print("LOADING INT8 TFLITE MODEL")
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
# GET QUANTIZATION PARAMETERS
# ============================================================

input_scale, input_zero_point = (
    input_details["quantization"]
)

output_scale, output_zero_point = (
    output_details["quantization"]
)


# ============================================================
# AUDIO → LOG-MEL FEATURES
# ============================================================

def audio_to_features(audio):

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


    # Convert power → dB

    log_mel = librosa.power_to_db(

        mel,

        ref=1.0

    )


    # Same normalization used during training

    features = (

        log_mel - feature_mean

    ) / (

        feature_std + 1e-6

    )


    return features.astype(
        np.float32
    )


# ============================================================
# FLOAT32 FEATURES → INT8
# ============================================================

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
# INT8 MODEL PREDICTION
# ============================================================

def predict_audio(audio):


    # --------------------------------------------------------
    # AUDIO → FLOAT FEATURES
    # --------------------------------------------------------

    features = audio_to_features(
        audio
    )


    # --------------------------------------------------------
    # ADD CHANNEL DIMENSION
    #
    # (40, 201)
    # →
    # (40, 201, 1)
    # --------------------------------------------------------

    features = np.expand_dims(

        features,

        axis=-1

    )


    # --------------------------------------------------------
    # ADD BATCH DIMENSION
    #
    # (40, 201, 1)
    # →
    # (1, 40, 201, 1)
    # --------------------------------------------------------

    features = np.expand_dims(

        features,

        axis=0

    )


    # --------------------------------------------------------
    # FLOAT32 → INT8
    # --------------------------------------------------------

    input_int8 = quantize_input(
        features
    )


    # --------------------------------------------------------
    # SET MODEL INPUT
    # --------------------------------------------------------

    interpreter.set_tensor(

        input_details[
            "index"
        ],

        input_int8

    )


    # --------------------------------------------------------
    # RUN INT8 INFERENCE
    # --------------------------------------------------------

    interpreter.invoke()


    # --------------------------------------------------------
    # GET INT8 OUTPUT
    # --------------------------------------------------------

    output_int8 = interpreter.get_tensor(

        output_details[
            "index"
        ]

    )[0]


    # --------------------------------------------------------
    # DEQUANTIZE OUTPUT
    #
    # float =
    #
    # (int8 - zero_point)
    # × scale
    # --------------------------------------------------------

    output_float = (

        output_int8.astype(
            np.float32
        )

        -

        output_zero_point

    ) * output_scale


    # --------------------------------------------------------
    # PREDICTED CLASS
    # --------------------------------------------------------

    predicted_index = int(

        np.argmax(
            output_float
        )

    )


    predicted_label = CLASS_NAMES[
        predicted_index
    ]


    confidence = float(

        output_float[
            predicted_index
        ]

    )


    # Probability specifically for Hey Robot

    hey_probability = float(

        output_float[0]

    )


    return (

        predicted_label,

        confidence,

        hey_probability,

        output_float

    )


# ============================================================
# READ EXACT NUMBER OF BYTES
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
        "ERROR: Cannot open serial port."
    )

    print()

    print(e)

    raise SystemExit


print()

print(
    "Serial port opened."
)


# ESP32 may reset when serial port opens

print(
    "Waiting for ESP32 boot..."
)

time.sleep(4)


# Display any startup text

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
# START AUDIO STREAM
# ============================================================

print()

print(
    "Sending START command..."
)


# Remove old serial data

ser.reset_input_buffer()


# Tell ESP32 to begin streaming

ser.write(
    b"START\n"
)

ser.flush()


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
# CHECK STREAM
# ============================================================

if not stream_started:

    print()

    print(
        "ERROR: STREAM_BEGIN not received."
    )

    ser.close()

    raise SystemExit


print()

print(
    "AUDIO STREAM STARTED SUCCESSFULLY!"
)


# ============================================================
# LIVE KWS
# ============================================================

print()

print("=" * 60)
print("LIVE INT8 ESP32 + INMP441 KWS TEST")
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


print()

print(
    "Press CTRL + C to stop."
)


print()


# ============================================================
# CREATE 2 SECOND ROLLING BUFFER
# ============================================================

audio_buffer = np.zeros(

    NUM_SAMPLES,

    dtype=np.float32

)


last_detection_time = 0


# ============================================================
# LIVE LOOP
# ============================================================

try:

    while True:


        # ----------------------------------------------------
        # RECEIVE 0.5 SECONDS OF AUDIO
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
        # INT16 → FLOAT32
        # ----------------------------------------------------

        audio = pcm.astype(

            np.float32

        ) / 32768.0


        # ----------------------------------------------------
        # UPDATE ROLLING BUFFER
        # ----------------------------------------------------

        audio_buffer = np.roll(

            audio_buffer,

            -BLOCK_SAMPLES

        )


        audio_buffer[
            -BLOCK_SAMPLES:
        ] = audio


        # ----------------------------------------------------
        # RUN INT8 MODEL
        # ----------------------------------------------------

        (

            predicted_label,

            confidence,

            hey_probability,

            probabilities

        ) = predict_audio(

            audio_buffer

        )
        
        ui_state["hey_probability"] = hey_probability
        ui_state["is_detected"] = False


        # ----------------------------------------------------
        # DISPLAY RESULTS
        # ----------------------------------------------------

        print(

            f"\r"

            f"HEY: "

            f"{hey_probability * 100:6.2f}%   "

            f"SILENCE: "

            f"{probabilities[1] * 100:6.2f}%   "

            f"UNKNOWN: "

            f"{probabilities[2] * 100:6.2f}%   "

            f"→ "

            f"{predicted_label:10s}",

            end="",

            flush=True

        )


        # ----------------------------------------------------
        # DETECTION LOGIC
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
            ui_state["is_detected"] = True


            print(

                f"Confidence: "
                f"{hey_probability * 100:.2f}%"

            )


            print()


            last_detection_time = (
                current_time
            )


# ============================================================
# STOP
# ============================================================

except KeyboardInterrupt:


    print()

    print()

    print(
        "Stopping live INT8 detection..."
    )


    try:

        ser.write(
            b"STOP\n"
        )

        ser.flush()


    except:

        pass


    ser.close()


    print(
        "ESP32 disconnected."
    )