import os
import wave
import numpy as np

DATASET_DIR = "dataset"

EXPECTED_RATE = 16000
EXPECTED_CHANNELS = 1
EXPECTED_DURATION = 2.0

classes = [
    "hey_comet",
    "unknown",
    "silence"
]


def check_wav(filepath):

    try:

        with wave.open(
            filepath,
            "rb"
        ) as wav:

            channels = (
                wav.getnchannels()
            )

            sample_width = (
                wav.getsampwidth()
            )

            sample_rate = (
                wav.getframerate()
            )

            frames = (
                wav.getnframes()
            )

            duration = (
                frames /
                sample_rate
            )

            raw_data = (
                wav.readframes(
                    frames
                )
            )

            audio = np.frombuffer(
                raw_data,
                dtype=np.int16
            )


        peak = int(
            np.max(
                np.abs(
                    audio.astype(
                        np.int32
                    )
                )
            )
        )

        rms = float(
            np.sqrt(
                np.mean(
                    audio.astype(
                        np.float32
                    ) ** 2
                )
            )
        )

        clipping = int(
            np.sum(
                np.abs(
                    audio.astype(
                        np.int32
                    )
                ) >= 32760
            )
        )

        return {
            "valid": True,
            "channels": channels,
            "sample_width": sample_width,
            "sample_rate": sample_rate,
            "duration": duration,
            "peak": peak,
            "rms": rms,
            "clipping": clipping
        }

    except Exception as e:

        return {
            "valid": False,
            "error": str(e)
        }


total_files = 0
bad_files = 0

print()
print("=" * 60)
print("ESP32 KWS DATASET CHECK")
print("=" * 60)


for label in classes:

    folder = os.path.join(
        DATASET_DIR,
        label
    )

    print()
    print(
        f"Checking: {label}"
    )

    if not os.path.exists(folder):

        print(
            "ERROR: Folder not found:",
            folder
        )

        continue


    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(".wav")
    ]

    print(
        "Files:",
        len(files)
    )


    for filename in files:

        filepath = os.path.join(
            folder,
            filename
        )

        total_files += 1

        result = check_wav(
            filepath
        )


        if not result["valid"]:

            print(
                "BAD FILE:",
                filename,
                result["error"]
            )

            bad_files += 1

            continue


        problems = []


        if (
            result["channels"] !=
            EXPECTED_CHANNELS
        ):
            problems.append(
                f"channels={result['channels']}"
            )


        if (
            result["sample_width"] !=
            2
        ):
            problems.append(
                f"sample_width={result['sample_width']}"
            )


        if (
            result["sample_rate"] !=
            EXPECTED_RATE
        ):
            problems.append(
                f"sample_rate={result['sample_rate']}"
            )


        if abs(
            result["duration"] -
            EXPECTED_DURATION
        ) > 0.1:

            problems.append(
                f"duration={result['duration']:.2f}"
            )


        # Very low signal warning
        if (
            label != "silence" and
            result["rms"] < 100
        ):

            problems.append(
                f"VERY_LOW_RMS={result['rms']:.1f}"
            )


        # Excessive clipping warning
        if (
            result["clipping"] > 10
        ):

            problems.append(
                f"CLIPPING={result['clipping']}"
            )


        if problems:

            print(
                "WARNING:",
                filename,
                "|",
                ", ".join(
                    problems
                )
            )


print()
print("=" * 60)
print("CHECK COMPLETE")
print("=" * 60)

print(
    "Total files:",
    total_files
)

print(
    "Unreadable files:",
    bad_files
)