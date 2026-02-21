import os
import json
import shutil
import re
import pandas as pd
import imagehash
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
from tqdm import tqdm

# ==============================================================================
# CONFIGURATION
# ==============================================================================
class Config:
    # UPDATE THESE PATHS
    PATH_MANUAL_DATASET = "/home/aryan/cvmi_latest/all_stages" 
    PATH_WHOLE_DATASET = "/home/aryan/cvmi_latest/CVMI_Latest_images" 
    PATH_OUTPUT = "/home/aryan/cvmi_latest/CVMI_Split_Folds"
    
    SEED = 42
    VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
    
    # FOLD SETTINGS
    N_FOLDS = 5            # Number of Outer Folds
    VAL_SIZE = 0.1         # 10% of the Training bucket becomes Validation
                           # (Effective split: 20% Test, 72% Train, 8% Val)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def get_clean_stage_name(folder_name):
    digits = re.findall(r'\d+', folder_name)
    if digits:
        return digits[0] 
    return folder_name 

def compute_hash(image_path):
    try:
        with Image.open(image_path) as img:
            return str(imagehash.phash(img.convert('L')))
    except Exception:
        return None

def print_stats(fold_name, split_name, df):
    # Calculate manual count for verify
    manual_count = df['is_manual'].sum()
    print(f"  [{fold_name} - {split_name}] Total: {len(df)} | Manual (Ground Truth): {manual_count}")

# ==============================================================================
# DATA INDEXING (UNCHANGED)
# ==============================================================================

def index_datasets():
    print("--- Step 1: Reading Manual Data ---")
    manual_map = {} 
    base_coco = {}  
    
    for root, dirs, files in os.walk(Config.PATH_MANUAL_DATASET):
        for file in files:
            if file.endswith('.json'):
                json_path = os.path.join(root, file)
                try:
                    with open(json_path, 'r') as f:
                        data = json.load(f)
                    
                    if not base_coco:
                        base_coco = {
                            'info': data.get('info', {}),
                            'licenses': data.get('licenses', []),
                            'categories': data.get('categories', [])
                        }

                    anns_by_img = {}
                    for ann in data.get('annotations', []):
                        anns_by_img.setdefault(ann['image_id'], []).append(ann)
                    
                    for img_meta in data.get('images', []):
                        full_path = os.path.join(root, img_meta['file_name'])
                        if not os.path.exists(full_path):
                            full_path = os.path.join(root, os.path.basename(img_meta['file_name']))

                        if os.path.exists(full_path):
                            h = compute_hash(full_path)
                            if h:
                                manual_map[h] = {
                                    'image_info': img_meta,
                                    'annotations': anns_by_img.get(img_meta['id'], [])
                                }
                except Exception: pass
    
    print("--- Step 2: Reading Whole Dataset ---")
    dataset_rows = []
    for root, dirs, files in os.walk(Config.PATH_WHOLE_DATASET):
        for file in files:
            if file.lower().endswith(Config.VALID_EXTS):
                whole_path = os.path.join(root, file)
                clean_stage = get_clean_stage_name(os.path.basename(os.path.dirname(whole_path)))
                h = compute_hash(whole_path)
                if not h: continue
                
                dataset_rows.append({
                    'hash': h,
                    'whole_path': whole_path,
                    'clean_stage': clean_stage,
                    'is_manual': h in manual_map,
                    'manual_data': manual_map.get(h, None)
                })
                
    return pd.DataFrame(dataset_rows), base_coco

# ==============================================================================
# COCO GENERATOR
# ==============================================================================

def generate_coco_json(subset_df, output_path, base_coco):
    coco_out = {
        "info": base_coco.get('info', {}),
        "licenses": base_coco.get('licenses', []),
        "categories": base_coco.get('categories', []),
        "images": [],
        "annotations": []
    }
    img_id_counter = 0
    ann_id_counter = 0
    
    # We only generate JSON for items that actually have manual data
    manual_df = subset_df[subset_df['is_manual'] == True]
    
    for _, row in manual_df.iterrows():
        man_data = row['manual_data']
        original_fname = os.path.basename(row['whole_path'])
        # Structure: Stage_Folder/Image.jpg
        final_filename = os.path.join(str(row['clean_stage']), original_fname)
        
        img_info = man_data['image_info'].copy()
        img_info['id'] = img_id_counter
        img_info['file_name'] = final_filename 
        coco_out['images'].append(img_info)
        
        for ann in man_data['annotations']:
            new_ann = ann.copy()
            new_ann['id'] = ann_id_counter
            new_ann['image_id'] = img_id_counter
            coco_out['annotations'].append(new_ann)
            ann_id_counter += 1
        img_id_counter += 1
        
    with open(output_path, 'w') as f:
        json.dump(coco_out, f, indent=4)

def save_fold_data(df, base_path, base_coco, desc="Saving"):
    """
    Creates 'Whole_Dataset' and 'Manual_Annotated' inside base_path.
    """
    path_whole = os.path.join(base_path, "Whole_Dataset")
    path_manual = os.path.join(base_path, "Manual_Annotated")
    
    # We iterate over the dataframe to copy files
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc, leave=False):
        fname = os.path.basename(row['whole_path'])
        stage = str(row['clean_stage'])
        
        # 1. Copy to Whole_Dataset (For Inference later)
        dest_whole = os.path.join(path_whole, stage)
        os.makedirs(dest_whole, exist_ok=True)
        shutil.copy2(row['whole_path'], os.path.join(dest_whole, fname))
        
        # 2. Copy to Manual_Annotated (For Training Segmentation Model)
        if row['is_manual']:
            dest_manual = os.path.join(path_manual, stage)
            os.makedirs(dest_manual, exist_ok=True)
            shutil.copy2(row['whole_path'], os.path.join(dest_manual, fname))
            
    # 3. Generate COCO JSON for the Manual subset
    if not os.path.exists(path_manual):
        os.makedirs(path_manual) 
    json_path = os.path.join(path_manual, "_annotations.coco.json")
    generate_coco_json(df, json_path, base_coco)

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    df, base_coco = index_datasets()
    print(f"Total Unique Images: {len(df)}")
    
    # Clean up output directory if it exists to avoid mixing
    if os.path.exists(Config.PATH_OUTPUT):
        print(f"Cleaning previous output at {Config.PATH_OUTPUT}...")
        shutil.rmtree(Config.PATH_OUTPUT)
    
    # ==========================================
    # STRATEGY: 5 Outer Folds
    # ==========================================
    outer_skf = StratifiedKFold(n_splits=Config.N_FOLDS, shuffle=True, random_state=Config.SEED)
    
    fold_num = 1
    
    # Outer Loop: Creates Test Set vs (Train + Val)
    for train_val_idx, test_idx in outer_skf.split(df['hash'], df['clean_stage']):
        print(f"\n[Fold {fold_num}/{Config.N_FOLDS}] Processing...")
        
        # 1. Isolate Test Set
        test_df = df.iloc[test_idx]
        
        # 2. Isolate Remaining Data (to be split into Train/Val)
        train_val_df = df.iloc[train_val_idx]
        
        # 3. Inner Split: Separate Train and Val (Stratified)
        # We split the 'train_val_df' into Train (90%) and Val (10%)
        train_df, val_df = train_test_split(
            train_val_df, 
            test_size=Config.VAL_SIZE, 
            random_state=Config.SEED,
            stratify=train_val_df['clean_stage'] # Ensures Val set has balanced stages
        )
        
        # Define Paths
        fold_path = os.path.join(Config.PATH_OUTPUT, f"Fold_{fold_num}")
        
        # --- SAVE TEST ---
        print_stats(f"Fold {fold_num}", "TEST", test_df)
        save_fold_data(test_df, os.path.join(fold_path, "Test"), base_coco, desc="Saving Test")
        
        # --- SAVE TRAIN ---
        print_stats(f"Fold {fold_num}", "TRAIN", train_df)
        save_fold_data(train_df, os.path.join(fold_path, "Train"), base_coco, desc="Saving Train")
        
        # --- SAVE VAL ---
        print_stats(f"Fold {fold_num}", "VAL", val_df)
        save_fold_data(val_df, os.path.join(fold_path, "Val"), base_coco, desc="Saving Val")
        
        fold_num += 1

    print("\nStratified 5-Fold Generation Complete.")

if __name__ == "__main__":
    main()