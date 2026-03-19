import tensorflow as tf
import sys
from datasets import load_pinto_dataset
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


print("Python version:", sys.version)

print("TensorFlow version:", tf.__version__)

# Force TF to print where it places operations
tf.debugging.set_log_device_placement(True)

a = tf.constant([[1.0, 2.0]])
b = tf.constant([[3.0, 4.0]])
c = tf.matmul(a, b, transpose_b=True)
print(c)
print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))



train_set, val_set, test_set = load_pinto_dataset(
    "saved_dataset/full_dataset_3d.npz",
    "saved_dataset/pinto_split_indices_3d.npz"
    )

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# -------------------------
# choose one training example
# -------------------------
# b = 0        # index within TRAIN SET
# H = W = D = 8

# u_ic = train_set["ic_values"][b].reshape(H, W, D)

# -------------------------
# build coordinates
# -------------------------
# x, y, z = np.indices((H, W, D))

# x = x.flatten()
# y = y.flatten()
# z = z.flatten()
# u = u_ic.flatten()

# # -------------------------
# # plot
# # -------------------------
# fig = plt.figure(figsize=(6, 6))
# ax = fig.add_subplot(111, projection="3d")

# sc = ax.scatter(
#     x, y, z,
#     c=u,
#     cmap="viridis",
#     s=40,
# )

# ax.set_xlabel("x")
# ax.set_ylabel("y")
# ax.set_zlabel("z")
# ax.set_title(f"Training IC example {b}")

# fig.colorbar(sc, ax=ax, label="u value")

# plt.show()

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

b = 0        # index within TRAIN SET
H = W = D = 8

u_ic = train_set["ic_values"][b].reshape(H, W, D)
print(u_ic[0])
idx = np.unravel_index(np.argmax(u_ic), u_ic.shape)
print("max index:", idx)
print("max value:", u_ic[idx])

# -------------------------
# normalize values → [0, 1]
# -------------------------
u_min, u_max = u_ic.min(), u_ic.max()
print(u_min, u_max)

u_norm = (u_ic - u_min) / (u_max - u_min + 1e-8)
print("u_norm[0, :, :]:")
print(u_norm[0])
# -------------------------
# voxel occupancy
# -------------------------
filled = np.ones((H, W, D), dtype=bool)

# -------------------------
# colors with alpha
# -------------------------
cmap = cm.get_cmap("viridis")
colors = cmap(u_ic)          # RGBA
colors[..., 3] =  0.1 + 0.9 * u_ic        # alpha = value

# -------------------------
# plot
# -------------------------
fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(111, projection="3d")

ax.voxels(
    filled,
    facecolors=colors,
    edgecolor="k",   # remove or set to None for smoother look
)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title(f"Training IC example {b}")

# colorbar (manual)
mappable = cm.ScalarMappable(cmap="viridis")
mappable.set_array(u_ic)
fig.colorbar(mappable, ax=ax, label="u value")

plt.show()

