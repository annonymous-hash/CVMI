import os
import torch

# ==============================================================================
# 1. RUN SETTINGS
# ==============================================================================
CURRENT_APPROACH = "indvidual_emd" 
RUN_SEGMENTATION_TRAIN = False
RUN_SEGMENTATION_INFER = False
RUN_CLASSIFICATION_TRAIN = True

NUM_FOLDS = 5
CURRENT_FOLD = 1
RANDOM_SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================================================================
# 2. PATHS
# ==============================================================================
PATH_MANUAL_DATASET = "/home/cvpr_ug_4/dhruv/cvmi_latest/all_stages" 
PATH_WHOLE_DATASET = "/home/cvpr_ug_4/dhruv/cvmi_latest/CVMI_Latest_images" 
PATH_OUTPUT_ROOT = "/home/cvpr_ug_4/dhruv/cvmi_latest/CVMI_Split_Folds"
PATH_METRICS_ROOT = "outputs" 

# ==============================================================================
# 3. PATHS
# ==============================================================================
PATH_FOLD_ROOT = "" 
PATH_FOLD_OUTPUT = ""
PATH_SEG_DATASET_TRAIN = ""
PATH_SEG_TRAIN_JSON = ""
PATH_SEG_DATASET_VALID = ""
PATH_SEG_VALID_JSON = ""
PATH_SEG_DATASET_TEST = "" 
PATH_SEG_TEST_JSON = ""
PATH_SEG_MODEL_BEST = ""
PATH_SEG_INFERENCE_DIR = ""
PATH_SEG_INFERENCE_CSV = "" 
PATH_RAW_INFERENCE = ""
PATH_FOLD_CLASS_OUTPUT = ""
PATH_CLASS_MODEL_BEST = ""
PATH_CLASS_INDIVIDUAL_OUTPUT = ""
PATH_CLASS_INDIVIDUAL_DATA = ""
PATH_CLASS_PROCESSED_CSV = ""
PATH_CLASS_FEATURES_CSV = ""
PATH_FOLD_ENSEMBLE_OUTPUT = ""
PATH_FOLD_HIERARCHICAL_OUTPUT = ""
PATH_COMBINED_OUTPUT = ""
PATH_COMBINED_MODEL_BEST = ""
PATH_PRETRAINED_SEG_WEIGHTS = ""
PATH_PRETRAINED_CLASS_WEIGHTS = ""

# ==============================================================================
# 4. RESULTS CSV PATHS
# ==============================================================================
PATH_SEG_TRAIN_CSV = os.path.join(PATH_METRICS_ROOT, "segmentation_results", "seg_train_results.csv")
PATH_SEG_VAL_CSV   = os.path.join(PATH_METRICS_ROOT, "segmentation_results", "seg_val_results.csv")
PATH_SEG_TEST_CSV  = os.path.join(PATH_METRICS_ROOT, "segmentation_results", "seg_test_results.csv")

PATH_CLASS_TRAIN_CSV = os.path.join(PATH_METRICS_ROOT, "classification_results", "approach1", "class_train_results.csv")
PATH_CLASS_VAL_CSV   = os.path.join(PATH_METRICS_ROOT, "classification_results", "approach1", "class_val_results.csv")
PATH_CLASS_TEST_CSV  = os.path.join(PATH_METRICS_ROOT, "classification_results", "approach1", "class_test_results.csv")

PATH_INDIV_TRAIN_CSV = os.path.join(PATH_METRICS_ROOT, "classification_results", "individual", "class_train_results.csv")
PATH_INDIV_VAL_CSV   = os.path.join(PATH_METRICS_ROOT, "classification_results", "individual", "class_val_results.csv")
PATH_INDIV_TEST_CSV  = os.path.join(PATH_METRICS_ROOT, "classification_results", "individual", "class_test_results.csv")

PATH_INDIV_REG_TRAIN_CSV = os.path.join(PATH_METRICS_ROOT, "classification_results", "individual_regression", "class_train_results.csv")
PATH_INDIV_REG_VAL_CSV   = os.path.join(PATH_METRICS_ROOT, "classification_results", "individual_regression", "class_val_results.csv")
PATH_INDIV_REG_TEST_CSV  = os.path.join(PATH_METRICS_ROOT, "classification_results", "individual_regression", "class_test_results.csv")

# ---> NEW EMD CSV PATHS <---
PATH_INDIV_EMD_TRAIN_CSV = os.path.join(PATH_METRICS_ROOT, "classification_results", "individual_emd", "class_train_results.csv")
PATH_INDIV_EMD_VAL_CSV   = os.path.join(PATH_METRICS_ROOT, "classification_results", "individual_emd", "class_val_results.csv")
PATH_INDIV_EMD_TEST_CSV  = os.path.join(PATH_METRICS_ROOT, "classification_results", "individual_emd", "class_test_results.csv")

PATH_ENSEMBLE_TRAIN_CSV = os.path.join(PATH_METRICS_ROOT, "classification_results", "ensemble", "class_train_results.csv")
PATH_ENSEMBLE_VAL_CSV   = os.path.join(PATH_METRICS_ROOT, "classification_results", "ensemble", "class_val_results.csv")
PATH_ENSEMBLE_TEST_CSV  = os.path.join(PATH_METRICS_ROOT, "classification_results", "ensemble", "class_test_results.csv")

PATH_HIERARCHICAL_TRAIN_CSV = os.path.join(PATH_METRICS_ROOT, "classification_results", "hierarchical", "class_train_results.csv")
PATH_HIERARCHICAL_VAL_CSV   = os.path.join(PATH_METRICS_ROOT, "classification_results", "hierarchical", "class_val_results.csv")
PATH_HIERARCHICAL_TEST_CSV  = os.path.join(PATH_METRICS_ROOT, "classification_results", "hierarchical", "class_test_results.csv")

PATH_E2E_CLASS_TRAIN_CSV = os.path.join(PATH_METRICS_ROOT, "combined_results", "e2e_class_train_results.csv")
PATH_E2E_CLASS_VAL_CSV   = os.path.join(PATH_METRICS_ROOT, "combined_results", "e2e_class_val_results.csv")
PATH_E2E_CLASS_TEST_CSV  = os.path.join(PATH_METRICS_ROOT, "combined_results", "e2e_class_test_results.csv")

PATH_E2E_SEG_TRAIN_CSV = os.path.join(PATH_METRICS_ROOT, "combined_results", "e2e_seg_train_results.csv")
PATH_E2E_SEG_VAL_CSV   = os.path.join(PATH_METRICS_ROOT, "combined_results", "e2e_seg_val_results.csv")
PATH_E2E_SEG_TEST_CSV  = os.path.join(PATH_METRICS_ROOT, "combined_results", "e2e_seg_test_results.csv")

# ==============================================================================
# 5. SEGMENTATION HYPERPARAMETERS
# ==============================================================================
SEG_IMG_SIZE = 512
SEG_NUM_CLASSES = 4 
SEG_BATCH_SIZE = 4
SEG_EPOCHS = 150
SEG_LR = 3e-4
SEG_VALIDATION_SPLIT_RATIO = 0.1 
SEG_INFER_CLAHE_CLIP_LIMIT = 2.0
SEG_INFER_MIN_INSTANCE_AREA = 50
SEG_INFER_MORPH_KERNEL_SIZE = (3, 3)
SEG_INFER_MORPH_ITERATIONS = 2

# ==============================================================================
# 6. CLASSIFICATION SHARED PARAMETERS
# ==============================================================================
CLASS_NUM_CLASSES = 6
CLASS_IMG_SIZE = (224, 224) 
CLASS_CROP_SIZE = (224, 224)
CLASS_BATCH_SIZE = 16
CLASS_EPOCHS = 150
CLASS_LR = 1e-4
CLASS_WEIGHT_DECAY = 1e-3      
CLASS_DROPOUT_RATE = 0.6       
DROPOUT_RATE = 0.6
CLASS_LABEL_SMOOTHING = 0.2    
CLASS_GRAD_CLIP = 1.0
CLASS_VALIDATION_SPLIT_RATIO = 0.2 

# ==============================================================================
# 7. APPROACH 1 SPECIFIC
# ==============================================================================
CLASS_PATIENCE_ES = 30
CLASS_PATIENCE_LR = 15
CLASS_REDUCELR_FACTOR = 0.5
CLASS_FOCAL_ALPHA = 0.25
CLASS_FOCAL_GAMMA = 2.0
ADVANCED_FEATURES = True
USE_EXISTING_WEIGHTS = False

# ==============================================================================
# 8. INDIVIDUAL (APPROACH 2) SPECIFIC
# ==============================================================================
SKIP_TRAINING_IF_WEIGHTS_EXIST = False
CLASS_ROTATION_DEGREES = 15
CLASS_TRANSLATE = (0.1, 0.1)
CLASS_SCALE = (0.8, 1.2)
CLASS_BRIGHTNESS = 0.2
CLASS_CONTRAST = 0.2
CONF_LOSS_LAMBDA = 1.0

# ==============================================================================
# 9. HIERARCHICAL ENSEMBLE SPECIFIC (APPROACH 4)
# ==============================================================================
MIN_GLOBAL_WEIGHT = 0.10
MAX_GLOBAL_WEIGHT = 0.75
UQ_ENTROPY_WEIGHT = 0.5
UQ_DISAGREEMENT_WEIGHT = 0.5

# ==============================================================================
# 10. COMBINED E2E (APPROACH 5) SPECIFIC
# ==============================================================================
E2E_NUM_CLASSES = 6
E2E_TOTAL_EPOCHS = 150
E2E_WARMUP_EPOCHS = 5
E2E_BATCH_SIZE_L = 4
E2E_BATCH_SIZE_U = 4  
E2E_LR_WARMUP = 1e-3
E2E_LR_FINETUNE = 1e-4
E2E_SEG_WEIGHT = 0.25
E2E_CLASS_WEIGHT = 0.75
E2E_USE_SEMI_SUPERVISED = True
E2E_ACCUMULATION_STEPS = 8
E2E_GRAD_CLIP = 1.0
E2E_LABEL_SMOOTHING = 0.1
E2E_FOCAL_ALPHA = 0.25
E2E_FOCAL_GAMMA = 2.0
E2E_PATIENCE = 30
E2E_USE_PRETRAINED_SEG_WEIGHTS = True 
E2E_USE_PRETRAINED_CLASS_WEIGHTS = True