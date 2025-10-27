import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import os

# Define paths and parameters
train_dir = "D:\\BrainTumorDataset\\train"  # Use double backslashes or a raw string
val_dir = "D:\\BrainTumorDataset\\val"

img_size = (224, 224)
batch_size = 32
epochs_transfer = 20
epochs_finetune = 10
lr_transfer = 1e-4
lr_finetune = 1e-5

# Stage 1: Data Preparation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical"
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical"
)

# Stage 2: Model Construction
# Load the pre-trained InceptionResNetV2 model
base_model = InceptionResNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Add custom top layers for the new task
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
predictions = Dense(4, activation="softmax")(x)

# Create the final model
model = Model(inputs=base_model.input, outputs=predictions)

# Stage 3: Two-Phase Training
## Phase 1: Transfer Learning
print("🔹 Stage 1: Training only top layers...")

# Freeze the base model layers
for layer in base_model.layers:
    layer.trainable = False

# Compile and train the model
model.compile(
    optimizer=Adam(learning_rate=lr_transfer),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history1 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs_transfer
)

## Phase 2: Fine-Tuning
print("🔹 Stage 2: Fine-tuning last 50 layers...")

# Unfreeze the last 50 layers of the base model
for layer in base_model.layers[-50:]:
    layer.trainable = True

# Re-compile and train the model with a lower learning rate
model.compile(
    optimizer=Adam(learning_rate=lr_finetune),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs_finetune
)

# Stage 4: Save Final Model
os.makedirs("models", exist_ok=True)
model.save("models/brain_tumor_finetuned.h5")
print("✅ Model saved as models/brain_tumor_finetuned.h5")