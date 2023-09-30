# %% [markdown]
# # Chapter 3 TensorFlow Probability

# %%
import glob
from PIL import Image
import time
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import tensorflow as tf

import tensorflow_probability as tfp

dist = tfp.distributions


# %% [markdown]
# # Load data

# %%
image_paths = glob.glob("./shrunken_baby_ds/*.png")
images_ = [np.array(Image.open(im)) for im in image_paths]

# add extra dimension to each image (126,126) --> (126,126,1)
images_ = [np.expand_dims(image, -1) for image in images_]
images_ = np.array(images_)  #  convert list of images to single array [(126,126,1)] --> (836, 126, 126, 1)

print(images_[0].shape)

# %%
labels = pd.read_csv("./shrunken_baby_ds/shrunken_baby_labels.csv")

# %%
labels

# %%
plt.imshow(np.squeeze(images_[0]))

# %% [markdown]
# # Build model

# %%
tf.keras.backend.clear_session()


def kl_divergence_function(q, p, _): return dist.kl_divergence(q, p) / tf.cast(836, dtype=tf.float32)


model = tf.keras.Sequential([
    tf.keras.Input(shape=(126, 126, 1), name="basket"),

    tfp.layers.Convolution2DFlipout(16, kernel_size=5, strides=(1, 1), data_format="channels_last",
                                    padding="same", activation=tf.nn.relu, name="conv_tfp_1a",
                                    kernel_divergence_fn=kl_divergence_function),
    tf.keras.layers.MaxPool2D(strides=(4, 4), pool_size=(4, 4), padding="same"),

    tfp.layers.Convolution2DFlipout(32, kernel_size=3, strides=(1, 1), data_format="channels_last",
                                    padding="same", activation=tf.nn.relu, name="conv_tfp_1b",
                                    kernel_divergence_fn=kl_divergence_function),
    tf.keras.layers.MaxPool2D(strides=(4, 4), pool_size=(4, 4), padding="same"),

    tf.keras.layers.Flatten(),
    tfp.layers.DenseFlipout(1, kernel_divergence_fn=kl_divergence_function),
])

learning_rate = 1.0e-3

model.compile(loss='mse',
              optimizer=tf.keras.optimizers.Adam(learning_rate),
              metrics=['mse'])

# %% [markdown]
# # Train

# %%
batch_size = 5
history = model.fit(x=images_,
                    y=np.array(labels),
                    epochs=250,
                    verbose=1,
                    batch_size=batch_size,
                    validation_split=0.1,
                    validation_freq=5)

# %%
batch_size = 50
history = model.fit(x=images_,
                    y=np.array(labels),
                    epochs=250,
                    verbose=1,
                    batch_size=batch_size,
                    validation_split=0.1,
                    validation_freq=5)

# %%
history = model.fit(x=images_,
                    y=np.array(labels),
                    epochs=50,
                    verbose=1,
                    batch_size=10,
                    use_multiprocessing=False,
                    validation_split=0.1,
                    validation_freq=5)

# %% [markdown]
# # Predict test example and spider

# %%
model.predict(images_[0:2])  # example out for predictions

# %%
spider = np.array(Image.open("test_spider.png"), dtype=np.int)
spider = spider // 255  # normalise to same range as the baby images

# %%
plt.imshow(spider)

# %%
spider_predictions = [model.predict(np.expand_dims(spider, [0, -1]))[0, 0] for i in range(1000)]

# %%
baby_predictions = [model.predict(np.expand_dims(test_image, [0]))[0, 0] for i in range(1000)]

# %%
plt.hist(baby_predictions, color='g', alpha=0.4, histtype='step', label='Babies', fill=True, linewidth=4, density=True)
plt.hist(spider_predictions, color='r', alpha=0.4, histtype='step',
         label='Spiders', fill=True, linewidth=4, density=True)

plt.xlabel('Predicted Height (pixels)')
plt.ylabel("Density")
plt.legend()

# %%
plt.hist(baby_predictions, color='g', alpha=0.4, histtype='step',
         label='Babies', fill=True, linewidth=4, bins=20, density=True)
plt.hist(spider_predictions, color='r', alpha=0.4, histtype='step',
         label='Spiders', fill=True, linewidth=4, bins=20, density=True)

plt.xlabel('Predicted Height (pixels)')
plt.ylabel("Density")
plt.legend()

# %%
print(np.mean(spider_predictions))
print(np.std(spider_predictions))

# %%
print(max(spider_predictions))

# %%
print(min(spider_predictions))

# %%
print(np.mean(baby_predictions))
print(np.std(baby_predictions))
