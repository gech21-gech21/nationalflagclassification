import zipfile
import os

zip_path = r"C:\Users\fikad\Documents\nationalflag\data.zip"
extract_path = r"C:\Users\fikad\Documents\nationalflag\data"

os.makedirs(extract_path, exist_ok=True)

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print("✅ Extraction complete!")