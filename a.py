import tensorflow as tf
import sys
print("Python version:", sys.version)

print("TensorFlow version:", tf.__version__)

# Force TF to print where it places operations
tf.debugging.set_log_device_placement(True)

a = tf.constant([[1.0, 2.0]])
b = tf.constant([[3.0, 4.0]])
c = tf.matmul(a, b, transpose_b=True)
print(c)
print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))
