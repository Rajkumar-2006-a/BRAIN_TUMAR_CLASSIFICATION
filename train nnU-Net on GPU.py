import os
import json
import torch

# -----------------------------
# Set nnU-Net environment paths
# -----------------------------
os.environ['nnUNet_raw'] = r'D:\nnUnet_raw'
os.environ['nnUNet_preprocessed'] = r'D:\nnUnet_preprocessed'
os.environ['nnUNet_results'] = r'D:\nnUNet_results'

# -----------------------------
# Check GPU
# -----------------------------
if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available! Make sure your RTX 3050 drivers and CUDA toolkit are installed.")

print("Using GPU:", torch.cuda.get_device_name(0))

# -----------------------------
# Configuration
# -----------------------------
dataset_id = 1
configuration = "2d"
folds = [0, 1, 2, 3, 4]
test_input_folder = r"D:\nnUnet_raw\Dataset001_BrainTumor\imagesTs"
output_folder = r"D:\nnUNet_results\ensemble_predictions"

# -----------------------------
# Check if fold is finished
# -----------------------------
def fold_finished(fold):
    final_checkpoint = os.path.join(
        os.environ['nnUNet_results'],
        'nnUNet',
        configuration,
        f'fold_{fold}',
        'model_final_checkpoint.model'
    )
    return os.path.exists(final_checkpoint)

# -----------------------------
# Train/resume folds
# -----------------------------
for fold in folds:
    if fold_finished(fold):
        print(f"Fold {fold} already finished. Skipping...")
        continue

    print(f"\n--- Training/resuming fold {fold} ---\n")
    command = f"nnUNetv2_train {dataset_id} {configuration} {fold} -device cuda"
    os.system(command)
    print(f"\n--- Fold {fold} finished ---\n")

# -----------------------------
# Find best fold based on validation dice
# -----------------------------
best_fold = None
best_dice = 0.0

for fold in folds:
    summary_file = os.path.join(
        os.environ['nnUNet_results'],
        'nnUNet',
        configuration,
        f'fold_{fold}',
        'summary.json'
    )
    if os.path.exists(summary_file):
        with open(summary_file, 'r') as f:
            summary = json.load(f)
        val_dice = summary.get('validation_mean_dice', 0)
        print(f"Fold {fold} validation dice: {val_dice:.4f}")
        if val_dice > best_dice:
            best_dice = val_dice
            best_fold = fold

print(f"\n>>> Best fold: {best_fold} with validation dice = {best_dice:.4f} <<<")

# -----------------------------
# Ensemble inference on test set
# -----------------------------
print("\n--- Running ensemble inference on test set ---\n")
folds_str = " ".join(str(f) for f in folds)
command = f"nnUNetv2_predict -i {test_input_folder} -o {output_folder} -t {dataset_id} -m {configuration} -f {folds_str} --save_npz -device cuda"
os.system(command)
print("\n--- Ensemble inference completed ---\n")
