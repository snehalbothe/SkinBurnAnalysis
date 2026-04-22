import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import cv2

# Ensure we can import utils
sys.path.append(os.path.join(os.getcwd(), 'app'))
try:
    from app.utils import get_gradcam_heatmap, save_gradcam
except ImportError:
    try:
        from utils import get_gradcam_heatmap, save_gradcam
    except ImportError:
        print("Could not import utils.py. Please run from the project root.")
        sys.exit(1)

def run_diagnostics():
    print("="*60)
    print(" SKIN BURN ANALYZER - SYSTEM DIAGNOSTICS")
    print("="*60)
    
    # 1. Check Model
    model_path = "cnn_model_vgg16.h5"
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        return
    
    print(f"[OK] Model found. Loading...")
    try:
        model = load_model(model_path)
        print(f"[OK] Model loaded successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return

    # 2. Inspect Layers
    print("\n--- Model Architecture Inspection ---")
    conv_layers = []
    for layer in model.layers:
        print(f"Layer: {layer.name} | Type: {type(layer)}")
        if "conv" in layer.name.lower() or "conv2d" in str(type(layer)).lower():
            conv_layers.append(layer.name)
        if hasattr(layer, 'layers'):
            print(f"  -> Nested Layers detected in {layer.name}:")
            for sublayer in layer.layers:
                print(f"     Sub-Layer: {sublayer.name} | Type: {type(sublayer)}")
                if "conv" in sublayer.name.lower() or "conv2d" in str(type(sublayer)).lower():
                    conv_layers.append(f"{layer.name} > {sublayer.name}")

    if conv_layers:
        print(f"[OK] Found {len(conv_layers)} convolutional layers.")
        print(f"Last detected conv layer: {conv_layers[-1]}")
    else:
        print("[FAIL] No convolutional layers detected. Grad-CAM will not work.")

    # 3. Test Grad-CAM Generation
    print("\n--- Grad-CAM Heatmap Test ---")
    dummy_input = np.random.random((1, 224, 224, 3))
    try:
        heatmap = get_gradcam_heatmap(dummy_input, model, "block5_conv3", pred_index=0)
        print("[OK] Heatmap array generated successfully.")
        
        # Test Saving
        test_cam_path = "static/uploads/diagnostics_test.jpg"
        os.makedirs("static/uploads", exist_ok=True)
        
        # Create a dummy original image for cv2
        dummy_original = np.uint8(np.random.random((224, 224, 3)) * 255)
        cv2.imwrite("static/uploads/dummy_orig.jpg", dummy_original)
        
        save_gradcam("static/uploads/dummy_orig.jpg", heatmap, test_cam_path)
        if os.path.exists(test_cam_path):
            print(f"[OK] Heatmap image saved at {test_cam_path}")
        else:
            print("[FAIL] Heatmap image file was NOT created.")
    except Exception as e:
        print(f"[FAIL] Grad-CAM logic failed: {e}")

    # 4. Data Check
    print("\n--- Data Permissions Check ---")
    history_path = "data/history.json"
    if os.path.exists(history_path):
        print(f"[OK] History file exists.")
        if os.access(history_path, os.W_OK):
            print(f"[OK] History file is Writable.")
        else:
            print(f"[FAIL] History file is NOT writable.")
    else:
        print(f"[WARN] History file missing. Will be created on next scan.")

    print("\n" + "="*60)
    print(" DIAGNOSTICS COMPLETE")
    print("="*60)

if __name__ == "__main__":
    run_diagnostics()
