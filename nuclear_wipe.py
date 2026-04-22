import os
import json
import shutil

# Paths
BASE_DIR = r'c:\Users\Snehal\OneDrive\Documents\SkinBurn'
HISTORY_FILE = os.path.join(BASE_DIR, 'data', 'history.json')
UPLOADS_DIR = os.path.join(BASE_DIR, 'uploads')

print(f"Initiating nuclear wipe in {BASE_DIR}...")

# 1. Clear history.json
try:
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump([], f)
    print(f"SUCCESS: {HISTORY_FILE} has been cleared.")
except Exception as e:
    print(f"ERROR clearing history: {e}")

# 2. Clear uploads folder
if os.path.exists(UPLOADS_DIR):
    try:
        # Delete all files and subdirectories inside uploads
        for filename in os.listdir(UPLOADS_DIR):
            file_path = os.path.join(UPLOADS_DIR, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
                print(f"Deleted: {filename}")
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")
        print(f"SUCCESS: {UPLOADS_DIR} has been emptied.")
    except Exception as e:
        print(f"ERROR clearing uploads: {e}")
else:
    print(f"NOTICE: {UPLOADS_DIR} does not exist.")

print("\n!!! NUCLEAR WIPE COMPLETE !!!")
print("CRITICAL: You MUST restart the Python application (run.py) for the reset to take effect.")
