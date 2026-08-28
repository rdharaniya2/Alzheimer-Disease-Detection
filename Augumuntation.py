import os
import cv2
import random
import numpy as np
from tqdm import tqdm
import albumentations as A


# class_name = os.path.basename(os.path.dirname(img_path))
# class_folder = os.path.join(OUTPUT_DIR, class_name)
# os.makedirs(class_folder, exist_ok=True)
#
# save_path = os.path.join(class_folder, f"aug_{i}.jpg")


# ===============================
# SETTINGS
# ===============================
INPUT_DIR = './Dataset/Dataset 1/Combined Dataset/test/Mild Impairment'
OUTPUT_DIR = "augmented_dataset/Dataset 1"
TARGET_COUNT = 150  # number of images to generate

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# ECG SAFE AUGMENTATIONS
# ===============================
transform = A.Compose([
    A.Rotate(limit=5, p=0.7),  # small rotation
    A.Affine(scale=(0.95, 1.05), shear=(-3, 3), p=0.5),
    A.RandomBrightnessContrast(0.1, 0.1, p=0.5),
    A.GaussNoise(var_limit=(5.0, 20.0), p=0.5),
    A.MotionBlur(blur_limit=3, p=0.3),
    A.ShiftScaleRotate(shift_limit=0.02,
                       scale_limit=0.05,
                       rotate_limit=3, p=0.5)
])

# ===============================
# COLLECT ALL IMAGE PATHS
# ===============================
image_paths = []
for root, _, files in os.walk(INPUT_DIR):
    for file in files:
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_paths.append(os.path.join(root, file))

print(f"Found {len(image_paths)} base images")

# ===============================
# GENERATE AUGMENTED IMAGES
# ===============================
count = 0

for i in tqdm(range(TARGET_COUNT)):
    img_path = random.choice(image_paths)
    image = cv2.imread(img_path)

    augmented = transform(image=image)
    aug_image = augmented["image"]

    save_path = os.path.join(OUTPUT_DIR, f"augument_{i}.jpg")
    cv2.imwrite(save_path, aug_image)

    count += 1

print(f"\nGenerated {count} augmented images successfully!")


# ===============================
# SETTINGS
# ===============================
INPUT_DIR = './Dataset/Dataset 2/Alzheimer 5 classes/test/Mild'
OUTPUT_DIR = "augmented_dataset/Dataset 2"
TARGET_COUNT = 150  # number of images to generate

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# ECG SAFE AUGMENTATIONS
# ===============================
transform = A.Compose([
    A.Rotate(limit=5, p=0.7),  # small rotation
    A.Affine(scale=(0.95, 1.05), shear=(-3, 3), p=0.5),
    A.RandomBrightnessContrast(0.1, 0.1, p=0.5),
    A.GaussNoise(var_limit=(5.0, 20.0), p=0.5),
    A.MotionBlur(blur_limit=3, p=0.3),
    A.ShiftScaleRotate(shift_limit=0.02,
                       scale_limit=0.05,
                       rotate_limit=3, p=0.5)
])

# ===============================
# COLLECT ALL IMAGE PATHS
# ===============================
image_paths = []
for root, _, files in os.walk(INPUT_DIR):
    for file in files:
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_paths.append(os.path.join(root, file))

print(f"Found {len(image_paths)} base images")

# ===============================
# GENERATE AUGMENTED IMAGES
# ===============================
count = 0

for i in tqdm(range(TARGET_COUNT)):
    img_path = random.choice(image_paths)
    image = cv2.imread(img_path)

    augmented = transform(image=image)
    aug_image = augmented["image"]

    save_path = os.path.join(OUTPUT_DIR, f"augument_{i}.jpg")
    cv2.imwrite(save_path, aug_image)

    count += 1

print(f"\nGenerated {count} augmented images successfully!")