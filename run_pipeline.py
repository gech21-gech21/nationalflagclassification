import os
import subprocess
import sys

def run_command(command):
    print(f"\n>>> Running: {command}")
    process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end='')
    process.wait()
    if process.returncode != 0:
        print(f"\n[ERROR] Command failed with return code {process.returncode}")
        return False
    return True

def main():
    print("=" * 70)
    print("NATIONAL FLAG IDENTIFICATION - TWO-STAGE PIPELINE")
    print("=" * 70)
    
    # Step 1: Prepare Data
    if not run_command(f"{sys.executable} scripts/prepare_data.py"):
        return
        
    # Step 2: Train Detector
    if not run_command(f"{sys.executable} scripts/train_detector.py"):
        return
        
    # Step 3: Train Classifier
    if not run_command(f"{sys.executable} scripts/train_classifier.py"):
        return
        
    print("\n" + "=" * 70)
    print("ALL STAGES COMPLETE!")
    print("You can now use scripts/pipeline_predict.py for unified predictions.")
    print("=" * 70)

if __name__ == "__main__":
    main()
