import serial
import wave
import os
import time

# =====================================
# ESP32 SERIAL CONFIGURATION
# =====================================

PORT = "COM15"       # CHANGE if needed
BAUD = 921600

# =====================================
# AUDIO CONFIGURATION
# =====================================

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
DURATION_MS = 2000

# =====================================
# CONNECT TO ESP32
# =====================================

print("Connecting to ESP32...")

ser = serial.Serial(
    PORT,
    BAUD,
    timeout=2
)

# ESP32 may reset when serial opens
time.sleep(2)

print("Connected!")

# Read anything ESP32 sends after reset
ser.reset_input_buffer()

print()
print("ESP32 KWS DATA COLLECTOR")
print("=" * 40)


# =====================================
# READ EXACT NUMBER OF BYTES
# =====================================

def read_exact(size):

    data = bytearray()

    while len(data) < size:

        remaining = size - len(data)

        chunk = ser.read(remaining)

        if chunk:
            data.extend(chunk)
        else:
            print(
                "Waiting for audio data..."
            )

    return data


# =====================================
# RECORD AUDIO
# =====================================

def record_audio(label):

    folder = os.path.join(
        "dataset",
        label
    )

    os.makedirs(
        folder,
        exist_ok=True
    )

    existing_files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(".wav")
    ]

    file_number = len(existing_files) + 1

    filename = (
        f"{label}_{file_number:04d}.wav"
    )

    filepath = os.path.join(
        folder,
        filename
    )

    print()
    print("=" * 40)
    print("LABEL:", label.upper())
    print("FILE :", filename)
    print("=" * 40)

    input("Press ENTER when ready...")

    print("3")
    time.sleep(1)

    print("2")
    time.sleep(1)

    print("1")
    time.sleep(1)

    print()
    print("RECORDING...")
    print("SPEAK NOW!")

    # Clear any old incoming data
    ser.reset_input_buffer()

    # Send command to ESP32
    command = (
        f"RECORD {DURATION_MS}\n"
    )

    ser.write(
        command.encode()
    )

    ser.flush()

    # =================================
    # WAIT FOR AUDIO_BEGIN
    # =================================

    print("Waiting for ESP32 audio...")

    start_time = time.time()

    while True:

        line_bytes = ser.readline()

        if not line_bytes:

            if time.time() - start_time > 5:
                print(
                    "ERROR: ESP32 did not respond."
                )
                return

            continue

        line = (
            line_bytes
            .decode(errors="ignore")
            .strip()
        )

        print("ESP32:", line)

        if line == "AUDIO_BEGIN":
            break

    # =================================
    # EXPECTED PCM SIZE
    # =================================

    total_samples = (
        SAMPLE_RATE *
        DURATION_MS
    ) // 1000

    expected_bytes = (
        total_samples *
        SAMPLE_WIDTH
    )

    print(
        f"Receiving {expected_bytes} bytes..."
    )

    # Receive raw binary PCM
    audio_data = read_exact(
        expected_bytes
    )

    print(
        "Received:",
        len(audio_data),
        "bytes"
    )

    # =================================
    # SAVE WAV
    # =================================

    with wave.open(
        filepath,
        "wb"
    ) as wav:

        wav.setnchannels(
            CHANNELS
        )

        wav.setsampwidth(
            SAMPLE_WIDTH
        )

        wav.setframerate(
            SAMPLE_RATE
        )

        wav.writeframes(
            audio_data
        )

    print()
    print("SAVED SUCCESSFULLY!")
    print(filepath)


# =====================================
# MAIN MENU
# =====================================

try:

    while True:

        print()
        print("=" * 40)
        print("SELECT RECORDING TYPE")
        print("=" * 40)

        print("1 - HEY COMET")
        print("2 - UNKNOWN")
        print("3 - SILENCE")
        print("q - QUIT")

        choice = input(
            "\nSelect: "
        ).strip()

        if choice.lower() == "q":
            break

        elif choice == "1":
            record_audio(
                "hey_comet"
            )

        elif choice == "2":
            record_audio(
                "unknown"
            )

        elif choice == "3":
            record_audio(
                "silence"
            )

        else:
            print(
                "Invalid selection!"
            )

finally:

    ser.close()

    print("Serial port closed.")