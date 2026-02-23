import os
import pandas as pd
import torch
import gc
import config 
from src.segmentation.train import main_train_segmentation
from src.segmentation.predict import main_run_inference
from src.utils.results_manager import ResultsManager
from src.classification.approach1.train import main_train_classification as train_class_app1
from src.classification.individual_classification.train import main_train_individual as train_class_individual
from src.classification.ensemble_classification.train import main_train_ensemble as train_class_ensemble 
from src.classification.hierarchical_ensemble.train import main_train_hierarchical as train_class_hierarchical 
from src.combined_e2e.train import main_train_combined
from src.classification.regression.train import main_train_regression 

# ---> IMPORT NEW EMD TRAINING SCRIPT <---
from src.classification.individual_emd.train import main_train_emd 

def update_config_for_outer_fold(fold_num):
    config.CURRENT_FOLD = fold_num
    fold_dir = os.path.join(config.PATH_OUTPUT_ROOT, f"Fold_{fold_num}")
    config.PATH_FOLD_ROOT = fold_dir
    config.PATH_FOLD_OUTPUT = os.path.join(config.PATH_METRICS_ROOT, f"Fold_{fold_num}")
    os.makedirs(config.PATH_FOLD_OUTPUT, exist_ok=True)
    
    config.PATH_SEG_DATASET_TRAIN = os.path.join(fold_dir, "Train", "Manual_Annotated")
    config.PATH_SEG_TRAIN_JSON = os.path.join(config.PATH_SEG_DATASET_TRAIN, "_annotations.coco.json")
    config.PATH_SEG_DATASET_VALID = os.path.join(fold_dir, "Val", "Manual_Annotated")
    config.PATH_SEG_VALID_JSON = os.path.join(config.PATH_SEG_DATASET_VALID, "_annotations.coco.json")
    config.PATH_SEG_DATASET_TEST = os.path.join(fold_dir, "Test", "Manual_Annotated")
    config.PATH_SEG_TEST_JSON = os.path.join(config.PATH_SEG_DATASET_TEST, "_annotations.coco.json")
    config.PATH_SEG_MODEL_BEST = os.path.join(config.PATH_FOLD_OUTPUT, "seg_model_best.pth")
    config.PATH_SEG_INFERENCE_DIR = os.path.join(config.PATH_FOLD_OUTPUT, "seg_inference_masks")
    config.PATH_SEG_INFERENCE_CSV = os.path.join(config.PATH_FOLD_OUTPUT, "segmentation_report.csv")
    config.PATH_RAW_INFERENCE = fold_dir 

    config.PATH_FOLD_CLASS_OUTPUT = os.path.join(config.PATH_FOLD_OUTPUT, "classification_approach1")
    config.PATH_CLASS_MODEL_BEST = os.path.join(config.PATH_FOLD_CLASS_OUTPUT, "class_model_best.pth")

    config.PATH_CLASS_INDIVIDUAL_OUTPUT = os.path.join(config.PATH_FOLD_OUTPUT, "classification_individual")
    os.makedirs(config.PATH_CLASS_INDIVIDUAL_OUTPUT, exist_ok=True)
    
    config.PATH_CLASS_INDIVIDUAL_REG_OUTPUT = os.path.join(config.PATH_FOLD_OUTPUT, "regression_individual")
    os.makedirs(config.PATH_CLASS_INDIVIDUAL_REG_OUTPUT, exist_ok=True)
    
    # ---> NEW DEDICATED DIRECTORY FOR EMD <---
    config.PATH_CLASS_INDIVIDUAL_EMD_OUTPUT = os.path.join(config.PATH_FOLD_OUTPUT, "classification_individual_emd")
    os.makedirs(config.PATH_CLASS_INDIVIDUAL_EMD_OUTPUT, exist_ok=True)
    
    # Reusing these paths dynamically based on approach run (you can isolate if needed)
    config.PATH_CLASS_INDIVIDUAL_DATA = os.path.join(config.PATH_CLASS_INDIVIDUAL_EMD_OUTPUT, "cropped_data")
    config.PATH_CLASS_PROCESSED_CSV = os.path.join(config.PATH_CLASS_INDIVIDUAL_EMD_OUTPUT, "processed_masks.csv")
    config.PATH_CLASS_FEATURES_CSV = os.path.join(config.PATH_CLASS_INDIVIDUAL_EMD_OUTPUT, "vertebrae_features.csv")
    
    config.PATH_FOLD_ENSEMBLE_OUTPUT = os.path.join(config.PATH_FOLD_OUTPUT, "classification_ensemble")
    os.makedirs(config.PATH_FOLD_ENSEMBLE_OUTPUT, exist_ok=True)

    config.PATH_FOLD_HIERARCHICAL_OUTPUT = os.path.join(config.PATH_FOLD_OUTPUT, "classification_hierarchical")
    os.makedirs(config.PATH_FOLD_HIERARCHICAL_OUTPUT, exist_ok=True)

    config.PATH_COMBINED_OUTPUT = os.path.join(config.PATH_FOLD_OUTPUT, "combined_e2e")
    os.makedirs(config.PATH_COMBINED_OUTPUT, exist_ok=True)
    config.PATH_COMBINED_MODEL_BEST = os.path.join(config.PATH_COMBINED_OUTPUT, "best_e2e_model.pth")
    config.PATH_PRETRAINED_SEG_WEIGHTS = config.PATH_SEG_MODEL_BEST
    config.PATH_PRETRAINED_CLASS_WEIGHTS = os.path.join(config.PATH_CLASS_INDIVIDUAL_OUTPUT, "best_individual_model.pth")

    config.PATH_FOLD_SHAPE_OUTPUT = os.path.join(config.PATH_FOLD_OUTPUT, "classification_shape_sig")
    os.makedirs(config.PATH_FOLD_SHAPE_OUTPUT, exist_ok=True)


def get_classification_dataframes(fold_num):
    if not os.path.exists(config.PATH_SEG_INFERENCE_CSV): raise FileNotFoundError(f"Seg CSV missing")
    df = pd.read_csv(config.PATH_SEG_INFERENCE_CSV)
    df = df[df['has_predictions'] == True] 
    train_df = df[df['input_image_path'].str.contains(f"Fold_{fold_num}/Train", regex=False)]
    val_df   = df[df['input_image_path'].str.contains(f"Fold_{fold_num}/Val", regex=False)]
    test_df  = df[df['input_image_path'].str.contains(f"Fold_{fold_num}/Test", regex=False)]
    return train_df, val_df, test_df

def calculate_stats_for_all_csvs():
    csvs = [
        config.PATH_SEG_TRAIN_CSV, config.PATH_SEG_VAL_CSV, config.PATH_SEG_TEST_CSV,
        config.PATH_CLASS_TRAIN_CSV, config.PATH_CLASS_VAL_CSV, config.PATH_CLASS_TEST_CSV,
        config.PATH_INDIV_TRAIN_CSV, config.PATH_INDIV_VAL_CSV, config.PATH_INDIV_TEST_CSV,
        config.PATH_INDIV_REG_TRAIN_CSV, config.PATH_INDIV_REG_VAL_CSV, config.PATH_INDIV_REG_TEST_CSV,
        config.PATH_INDIV_EMD_TRAIN_CSV, config.PATH_INDIV_EMD_VAL_CSV, config.PATH_INDIV_EMD_TEST_CSV, # NEW
        config.PATH_ENSEMBLE_TRAIN_CSV, config.PATH_ENSEMBLE_VAL_CSV, config.PATH_ENSEMBLE_TEST_CSV,
        config.PATH_HIERARCHICAL_TRAIN_CSV, config.PATH_HIERARCHICAL_VAL_CSV, config.PATH_HIERARCHICAL_TEST_CSV,
        config.PATH_E2E_CLASS_TRAIN_CSV, config.PATH_E2E_CLASS_VAL_CSV, config.PATH_E2E_CLASS_TEST_CSV,
        config.PATH_E2E_SEG_TRAIN_CSV, config.PATH_E2E_SEG_VAL_CSV, config.PATH_E2E_SEG_TEST_CSV
    ]
    for csv_file in csvs:
        if os.path.exists(csv_file): ResultsManager(csv_file).calculate_final_statistics()

def main():
    print(f"=== PIPELINE START ===")
    print(f"Current Approach: {config.CURRENT_APPROACH}")
    
    for fold in range(1, config.NUM_FOLDS + 1):
        print(f"\n>>> Processing Fold {fold}")
        torch.cuda.empty_cache()
        gc.collect()
        update_config_for_outer_fold(fold)
        
        if config.RUN_SEGMENTATION_TRAIN:
            print("--- Running Segmentation Training ---")
            torch.cuda.empty_cache()
            main_train_segmentation(config)
        if config.RUN_SEGMENTATION_INFER:
            print("--- Running Segmentation Inference ---")
            torch.cuda.empty_cache()
            main_run_inference(config)
        if config.RUN_CLASSIFICATION_TRAIN:
            torch.cuda.empty_cache()
            if config.CURRENT_APPROACH == "approach1":
                print("--- Running Classification (Approach 1) ---")
                train_df, val_df, test_df = get_classification_dataframes(fold)
                train_class_app1(config)
            elif config.CURRENT_APPROACH == "individual_classification":
                print("--- Running Classification (Individual) ---")
                train_class_individual(config)
            elif config.CURRENT_APPROACH == "ensemble_classification":
                print("--- Running Classification (Stacking Ensemble) ---")
                train_class_ensemble(config)
            elif config.CURRENT_APPROACH == "hierarchical_ensemble":
                print("--- Running Classification (Hierarchical Ensemble) ---")
                train_class_hierarchical(config)
            elif config.CURRENT_APPROACH == "combined_e2e":
                print("--- Running Combined E2E ---")
                if not os.path.exists(config.PATH_PRETRAINED_SEG_WEIGHTS) or not os.path.exists(config.PATH_PRETRAINED_CLASS_WEIGHTS):
                    print("[WARNING] Pretrained weights missing! Ensure Segmentation & Individual Class are run first.")
                main_train_combined(config)
            elif config.CURRENT_APPROACH == "indvidual_regression":
                print("--- Running individual regression ---")
                main_train_regression(config)
            
            # ---> ADD NEW ROUTE FOR EMD <---
            elif config.CURRENT_APPROACH == "indvidual_emd":
                print("--- Running individual EMD ---")
                main_train_emd(config)
                
            else:
                raise ValueError(f"Unknown Approach: {config.CURRENT_APPROACH}")


        print(f"\n[STATS] Updating Aggregate Statistics for Fold {fold}...")
        calculate_stats_for_all_csvs()

    print("\n=== PIPELINE COMPLETE ===")

if __name__ == "__main__":
    main()