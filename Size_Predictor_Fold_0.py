import os
import nibabel as nib

# -----------------------------
# Set nnU-Net environment paths
# -----------------------------
os.environ['nnUNet_raw'] = r'D:\nnUnet_raw'
os.environ['nnUNet_preprocessed'] = r'D:\nnUnet_preprocessed'
os.environ['nnUNet_results'] = r'D:\nnUNet_results'

# -----------------------------
# Configuration
# -----------------------------
dataset_id = 1
configuration = "2d"
fold = 0  # only fold 0
test_input_folder = r"D:\nnUnet_raw\Dataset001_BrainTumor\imagesTs"
output_folder = r"D:\nnUNet_results\pred_fold0"

# -----------------------------
# Run prediction (CLI command)
# -----------------------------
print("\n--- Running prediction on fold 0 ---\n")
command = f'nnUNetv2_predict -i {test_input_folder} -o {output_folder} -d {dataset_id} -c {configuration} -f {fold} -device cuda'
os.system(command)
print("\n--- Prediction completed ---\n")

# -----------------------------
# Calculate tumor volumes
# -----------------------------
print("\n--- Calculating tumor volumes ---\n")
for pred_file in os.listdir(output_folder):
    if pred_file.endswith(".nii.gz"):
        file_path = os.path.join(output_folder, pred_file)
        img = nib.load(file_path)
        data = img.get_fdata()

        # Tumor voxels (non-zero labels)
        tumor_voxels = (data > 0).sum()

        voxel_spacing = img.header.get_zooms()  # (x_size, y_size, z_size) in mm
        voxel_volume_mm3 = voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2]
        tumor_volume_mm3 = tumor_voxels * voxel_volume_mm3  # ✅ CORRECT

        print(f"{pred_file} -> Tumor voxels: {tumor_voxels}, Volume: {tumor_volume_mm3:.2f} mm³")

print("\n--- All volumes calculated ---\n")
