import numpy as np
import tensorflow as tf
import cv2
import os

def get_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    # Dynamic discovery of the last convolutional layer
    target_layer = None
    
    # helper to find last conv layer in a model/submodel
    def find_last_conv(m):
        for layer in reversed(m.layers):
            # Check by type or by class name for resilience
            layer_type = str(type(layer)).lower()
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D)) or "conv" in layer_type:
                return layer
            if hasattr(layer, 'layers'): # nested model
                res = find_last_conv(layer)
                if res: return res
        return None

    print(f"DEBUG: Searching for last convolution layer...", flush=True)
    conv_layer = find_last_conv(model)
    if not conv_layer:
        print(f"DEBUG: Dynamic search failed, trying name search for '{last_conv_layer_name}'", flush=True)
        # Fallback to name search if dynamic discovery fails
        try:
            target_layer = model.get_layer(last_conv_layer_name).output
        except ValueError:
            for layer in model.layers:
                if hasattr(layer, 'get_layer'):
                    try:
                        target_layer = layer.get_layer(last_conv_layer_name).output
                        break
                    except ValueError: continue
    else:
        print(f"DEBUG: Found target layer: {conv_layer.name}", flush=True)
        target_layer = conv_layer.output
    
    if target_layer is None:
        raise ValueError(f"Could not find a convolutional layer in the model.")

    grad_model = tf.keras.models.Model(
        [model.inputs], [target_layer, model.output]
    )

    # Then, we compute the gradient of the top predicted class for our input image
    # with respect to the activations of the last conv layer
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    # This is the gradient of the output neuron (top predicted or chosen)
    # with regard to the output feature map of the last conv layer
    grads = tape.gradient(class_channel, last_conv_layer_output)

    # This is a vector where each entry is the mean intensity of the gradient
    # over a specific feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # We multiply each channel in the feature map array
    # by "how important this channel is" with regard to the top predicted class
    # then sum all the channels to obtain the heatmap class activation
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # For visualization purpose, we will also normalize the heatmap between 0 & 1
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def save_gradcam(img_path, heatmap, cam_path, alpha=0.4):
    # Load the original image
    img = cv2.imread(img_path)
    
    # Rescale heatmap to a range 0-255
    heatmap = np.uint8(255 * heatmap)

    # Use jet colormap to colorize heatmap
    jet = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Resize heatmap to match original image size
    jet = cv2.resize(jet, (img.shape[1], img.shape[0]))

    # Superimpose the heatmap on original image
    superimposed_img = jet * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

    # Save the superimposed image
    cv2.imwrite(cam_path, superimposed_img)
    return cam_path
