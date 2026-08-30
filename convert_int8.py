import os
import numpy as np
import tensorflow as tf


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


KERAS_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hey_comet_kws_v2.keras"
)


TFLITE_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hey_comet_kws_v2_int8.tflite"
)


# ============================================================
# REPRESENTATIVE DATA SETTINGS
# ============================================================

NUM_REPRESENTATIVE_SAMPLES = 100


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print()
print("=" * 60)
print("LOADING KERAS MODEL")
print("=" * 60)


model = tf.keras.models.load_model(
    KERAS_MODEL_PATH
)


print(
    "Model loaded successfully!"
)


print()

print(
    "Model input shape:",
    model.input_shape
)


print(
    "Model output shape:",
    model.output_shape
)


# ============================================================
# IMPORTANT:
#
# REPRESENTATIVE DATA
#
# We need real training-like feature tensors.
#
# For the first conversion, we use random data with the same
# shape as the model input.
#
# In the next step, we can improve this using actual dataset
# features.
# ============================================================


input_shape = model.input_shape


# Remove batch dimension
feature_shape = input_shape[1:]


def representative_dataset():
    """
    Generates representative inputs for INT8 calibration.
    """

    for _ in range(
        NUM_REPRESENTATIVE_SAMPLES
    ):

        sample = np.random.normal(

            loc=0.0,

            scale=1.0,

            size=(1,) + tuple(
                feature_shape
            )

        ).astype(
            np.float32
        )


        yield [
            sample
        ]


# ============================================================
# CREATE TFLITE CONVERTER
# ============================================================

print()
print("=" * 60)
print("CONVERTING TO INT8 TFLITE")
print("=" * 60)


converter = tf.lite.TFLiteConverter.from_keras_model(
    model
)


# ============================================================
# ENABLE FULL INTEGER QUANTIZATION
# ============================================================

converter.optimizations = [

    tf.lite.Optimize.DEFAULT

]


# Representative dataset is required for INT8 calibration

converter.representative_dataset = (
    representative_dataset
)


# ============================================================
# FORCE INT8 OPERATIONS
# ============================================================

converter.target_spec.supported_ops = [

    tf.lite.OpsSet.TFLITE_BUILTINS_INT8

]


# ============================================================
# FORCE INT8 INPUT
# ============================================================

converter.inference_input_type = (
    tf.int8
)


# ============================================================
# FORCE INT8 OUTPUT
# ============================================================

converter.inference_output_type = (
    tf.int8
)


# ============================================================
# CONVERT
# ============================================================

tflite_model = converter.convert()


# ============================================================
# SAVE
# ============================================================

with open(
    TFLITE_MODEL_PATH,
    "wb"
) as f:

    f.write(
        tflite_model
    )


# ============================================================
# REPORT
# ============================================================

model_size = os.path.getsize(
    TFLITE_MODEL_PATH
)


print()

print("=" * 60)
print("INT8 CONVERSION COMPLETE")
print("=" * 60)


print()

print(
    "Saved model:"
)

print(
    TFLITE_MODEL_PATH
)


print()

print(
    "INT8 TFLite size:"
)

print(
    f"{model_size} bytes"
)


print()

print(
    f"{model_size / 1024:.2f} KB"
)


# ============================================================
# CHECK TFLITE MODEL
# ============================================================

print()

print("=" * 60)
print("CHECKING TFLITE MODEL")
print("=" * 60)


interpreter = tf.lite.Interpreter(

    model_path=
    TFLITE_MODEL_PATH

)


interpreter.allocate_tensors()


input_details = (
    interpreter.get_input_details()
)


output_details = (
    interpreter.get_output_details()
)


print()

print(
    "INPUT DETAILS:"
)


print(
    input_details
)


print()

print(
    "OUTPUT DETAILS:"
)


print(
    output_details
)


print()

print(
    "SUCCESS!"
)