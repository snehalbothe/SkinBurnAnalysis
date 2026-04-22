import os

base_path = r"C:\Users\Snehal\OneDrive\Documents\SkinBurn\dataset"

classes = ["first_degree", "second_degree", "third_degree"]

for cls in classes:
    folder = os.path.join(base_path, cls)
    if os.path.exists(folder):
        files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"{cls}: {len(files)} images")
    else:
        print(f"⚠️ Folder not found: {cls}")
