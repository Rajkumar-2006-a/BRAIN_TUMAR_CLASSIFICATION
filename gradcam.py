# gradcam_fixed.py
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image
import os
from PIL import Image


def rebuild_model():
    """Rebuild the exact model architecture from your training"""
    print("🔧 Rebuilding model architecture...")

    # Build the base model (same as your training code)
    base_model = InceptionResNetV2(
        weights=None,  # Don't load ImageNet weights
        include_top=False,
        input_shape=(224, 224, 3)
    )

    # Add custom layers (same as your training code)
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    predictions = Dense(4, activation="softmax")(x)  # 4 classes for brain tumor

    # Create the complete model
    model = Model(inputs=base_model.input, outputs=predictions)
    return model


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    heatmap = cv2.resize(heatmap, (img_array.shape[2], img_array.shape[1]))
    return heatmap


def overlay_heatmap(img, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """Overlay heatmap on image - FIXED VERSION"""
    # Convert PIL Image to numpy array if needed
    if hasattr(img, 'size'):  # It's a PIL Image
        img = np.array(img)
        img = img / 255.0  # Normalize to [0,1]

    heatmap_uint = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint, colormap)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = heatmap_color_rgb.astype('float32') / 255.0 * alpha + img.astype('float32')
    overlay = np.clip(overlay, 0, 1.0)
    return overlay


def load_and_preprocess_image(img_path, target_size=(224, 224)):
    """Load and preprocess image - returns both array and PIL Image"""
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array, img


# Main execution
if __name__ == "__main__":
    # Rebuild and load model
    model = rebuild_model()

    # Load the weights (not the whole model)
    print("📥 Loading weights...")
    model.load_weights('models/brain_tumor_finetuned.h5')
    print("✅ Model loaded successfully!")

    # Compile the model
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Use the correct layer we found
    last_conv_layer_name = 'conv_7b'
    print(f"🎯 Using layer: {last_conv_layer_name}")

    # Define class names based on your dataset
    class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']  # Update if different

    # Test with a sample image - REPLACE WITH YOUR ACTUAL IMAGE PATH
    test_image_path = r"D:\TUMOR DATA SETS\BrainTumorDataset\meningioma\Te-me_0220.jpg"

    try:
        # Load and preprocess image
        img_array, original_img = load_and_preprocess_image(test_image_path)

        # Get prediction
        prediction = model.predict(img_array, verbose=0)
        predicted_class = np.argmax(prediction[0])
        confidence = prediction[0][predicted_class]

        print(f"📊 Prediction: {class_names[predicted_class]} (Class {predicted_class}), Confidence: {confidence:.4f}")
        print(f"📈 All predictions: {[f'{p:.4f}' for p in prediction[0]]}")

        # Generate heatmap
        print("🔥 Generating Grad-CAM heatmap...")
        heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

        # Create overlay
        overlay = overlay_heatmap(original_img, heatmap)

        # Display results
        plt.figure(figsize=(18, 6))

        # Original Image
        plt.subplot(1, 4, 1)
        plt.imshow(original_img)
        plt.title(f'Original Image\n{class_names[predicted_class]} ({confidence:.3f})', fontweight='bold')
        plt.axis('off')

        # Heatmap
        plt.subplot(1, 4, 2)
        plt.imshow(heatmap, cmap='hot')
        plt.title('Grad-CAM Heatmap', fontweight='bold')
        plt.axis('off')
        plt.colorbar()

        # Overlay
        plt.subplot(1, 4, 3)
        plt.imshow(overlay)
        plt.title('Heatmap Overlay', fontweight='bold')
        plt.axis('off')

        # Prediction confidence bar chart
        plt.subplot(1, 4, 4)
        colors = ['red' if i == predicted_class else 'blue' for i in range(len(class_names))]
        bars = plt.barh(class_names, prediction[0], color=colors)
        plt.xlabel('Confidence')
        plt.title('Prediction Confidence', fontweight='bold')
        plt.xlim(0, 1)

        # Add confidence values on bars
        for i, (bar, val) in enumerate(zip(bars, prediction[0])):
            plt.text(val + 0.01, i, f'{val:.3f}', va='center', fontweight='bold')

        plt.tight_layout()
        plt.show()

        # Print interpretation
        print(f"\n💡 Interpretation:")
        print(f"The model is {confidence * 100:.1f}% confident this is {class_names[predicted_class]}")
        print("The red/yellow areas in the heatmap show where the model 'looked' to make this decision.")
        print("If the heatmap highlights the tumor region, the model is working correctly!")

    except FileNotFoundError:
        print(f"❌ Image not found: {test_image_path}")
        print("Please update the 'test_image_path' variable with the correct path to your test image.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()