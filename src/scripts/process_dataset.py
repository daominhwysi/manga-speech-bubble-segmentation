import os
import shutil
import random
from tqdm import tqdm
from sklearn.model_selection import train_test_split

def prepare_dataset(source_dir, output_dir, split_ratio=0.2):
    # 1. Create directory structure
    for split in ['train', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'masks'), exist_ok=True)

    # 2. Find all image files (excluding masks)
    all_files = os.listdir(source_dir)
    image_files = [f for f in all_files if f.endswith('.jpg') and not f.endswith('_mask.jpg')]
    
    # 3. Pair images with masks
    valid_pairs = []
    for img_name in image_files:
        base_name = os.path.splitext(img_name)[0]
        mask_name = f"{base_name}_mask.png"
        
        if mask_name in all_files:
            valid_pairs.append((img_name, mask_name))
        else:
            print(f"Warning: Mask not found for {img_name}")

    print(f"Found {len(valid_pairs)} valid image-mask pairs.")

    # 4. Split into train and test
    train_pairs, test_pairs = train_test_split(valid_pairs, test_size=split_ratio, random_state=42)

    # 5. Copy files to new structure
    def copy_files(pairs, split):
        for img_name, mask_name in tqdm(pairs, desc=f"Processing {split}"):
            # Source paths
            src_img = os.path.join(source_dir, img_name)
            src_mask = os.path.join(source_dir, mask_name)
            
            # Destination paths (renaming mask to match image name for simplicity)
            dest_img = os.path.join(output_dir, split, 'images', img_name)
            # We save the mask with the same basename but .png extension
            dest_mask = os.path.join(output_dir, split, 'masks', os.path.splitext(img_name)[0] + ".png")
            
            shutil.copy2(src_img, dest_img)
            shutil.copy2(src_mask, dest_mask)

    copy_files(train_pairs, 'train')
    copy_files(test_pairs, 'test')
    print("Dataset preparation complete!")

if __name__ == "__main__":
    # Change these paths to match your local setup
    SOURCE = "My-First-Project-9/train"
    OUTPUT = "processed_dataset"
    prepare_dataset(SOURCE, OUTPUT)