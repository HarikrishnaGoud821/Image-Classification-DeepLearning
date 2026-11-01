import os
import shutil

# Master list is the train folder (26 fruits)
train_dir = 'dataset/train'
test_dir = 'dataset/test'
val_dir = 'dataset/validation'

# Get the 26 fruit names
train_fruits = set(os.listdir(train_dir))
print(f"Master list from 'train' has {len(train_fruits)} fruits.")

def clean_extra(target_path, master_set):
    if not os.path.exists(target_path): 
        print(f"Folder {target_path} not found.")
        return
    count = 0
    for folder in os.listdir(target_path):
        if folder not in master_set:
            folder_path = os.path.join(target_path, folder)
            if os.path.isdir(folder_path):
                shutil.rmtree(folder_path)
                count += 1
    print(f"Removed {count} extra folders from {target_path}")

# Run the cleaning
clean_extra(val_dir, train_fruits)
clean_extra(test_dir, train_fruits)
print("Synchronization complete! All folders now have the same 26 fruits.")