import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# ============================================================
# 0. SETUP PATHS & IMPORTS
# ============================================================
# Ensure we can find the config file in the project root
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

# Now import config and project modules
import config
from src.classification.individual_classification.dataset import CvmMultiInputDataset
from src.classification.individual_classification.model import CVMGlobalClassifier
from src.classification.individual_classification.data_prep import run_data_prep

# ============================================================
# 1. HELPER: CONFIG UPDATER
# ============================================================
def update_config_for_outer_fold(fold_num):
    """
    Explicitly updates the config module variables for the specific fold.
    """
    print(f"[DEBUG] Updating config for Fold {fold_num}...")
    
    config.CURRENT_FOLD = fold_num
    
    # Construct Paths
    fold_dir = os.path.join(config.PATH_OUTPUT_ROOT, f"Fold_{fold_num}")
    config.PATH_FOLD_ROOT = fold_dir
    config.PATH_FOLD_OUTPUT = os.path.join(config.PATH_METRICS_ROOT, f"Fold_{fold_num}")
    
    # Ensure directories exist
    os.makedirs(config.PATH_FOLD_OUTPUT, exist_ok=True)
    
    # Update Data Paths
    config.PATH_SEG_DATASET_TRAIN = os.path.join(fold_dir, "Train", "Manual_Annotated")
    config.PATH_SEG_TRAIN_JSON = os.path.join(config.PATH_SEG_DATASET_TRAIN, "_annotations.coco.json")
    config.PATH_SEG_DATASET_VALID = os.path.join(fold_dir, "Val", "Manual_Annotated")
    config.PATH_SEG_VALID_JSON = os.path.join(config.PATH_SEG_DATASET_VALID, "_annotations.coco.json")
    config.PATH_SEG_DATASET_TEST = os.path.join(fold_dir, "Test", "Manual_Annotated")
    config.PATH_SEG_TEST_JSON = os.path.join(config.PATH_SEG_DATASET_TEST, "_annotations.coco.json")
    
    # CRITICAL: Update Segmentation Inference CSV Path (The source of your error)
    config.PATH_SEG_INFERENCE_CSV = os.path.join(config.PATH_FOLD_OUTPUT, "segmentation_report.csv")
    
    # Update Classification Output Paths
    config.PATH_CLASS_INDIVIDUAL_OUTPUT = os.path.join(config.PATH_FOLD_OUTPUT, "classification_individual")
    config.PATH_CLASS_INDIVIDUAL_DATA = os.path.join(config.PATH_CLASS_INDIVIDUAL_OUTPUT, "cropped_data")
    config.PATH_CLASS_PROCESSED_CSV = os.path.join(config.PATH_CLASS_INDIVIDUAL_OUTPUT, "processed_masks.csv")
    config.PATH_CLASS_FEATURES_CSV = os.path.join(config.PATH_CLASS_INDIVIDUAL_OUTPUT, "vertebrae_features.csv")

    print(f"[DEBUG] Config Updated. PATH_SEG_INFERENCE_CSV is now: '{config.PATH_SEG_INFERENCE_CSV}'")

# ============================================================
# 2. UTILS
# ============================================================
def logits_to_probs(logits):
    probas = torch.sigmoid(logits)
    B, _ = probas.shape
    ones  = torch.ones ((B, 1), device=logits.device)
    zeros = torch.zeros((B, 1), device=logits.device)
    extended   = torch.cat([ones, probas, zeros], dim=1)
    class_probs = extended[:, :-1] - extended[:, 1:]
    class_probs = torch.clamp(class_probs, min=0.0)
    class_probs = class_probs / (class_probs.sum(dim=1, keepdim=True) + 1e-8)
    return class_probs

def enable_mc_dropout(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()
        else:
            m.eval()

def compute_risk_coverage(uncertainty_score, correct_mask, min_coverage=0.1):
    order = np.argsort(uncertainty_score)
    correct_sorted = correct_mask[order]
    N = len(correct_sorted)
    cumulative_correct = np.cumsum(correct_sorted)
    ks = np.arange(1, N + 1)
    accuracies = cumulative_correct / ks
    risks = 1.0 - accuracies
    coverages = ks / N
    mask = coverages >= min_coverage
    return coverages[mask], risks[mask]

def compute_ece(y_true, y_pred, y_pred_probs, n_bins=10):
    bin_edges  = np.linspace(0, 1, n_bins + 1)
    bin_counts = np.zeros(n_bins)
    bin_correct= np.zeros(n_bins)
    bin_conf   = np.zeros(n_bins)

    for i in range(n_bins):
        if i == n_bins - 1:
            in_bin = (y_pred_probs >= bin_edges[i]) & (y_pred_probs <= bin_edges[i + 1])
        else:
            in_bin = (y_pred_probs >= bin_edges[i]) & (y_pred_probs <  bin_edges[i + 1])
        bin_counts[i] = in_bin.sum()
        if bin_counts[i] > 0:
            bin_correct[i] = (y_true[in_bin] == y_pred[in_bin]).sum()
            bin_conf[i]    = y_pred_probs[in_bin].mean()

    prob_true = np.zeros(n_bins)
    nz = bin_counts > 0
    prob_true[nz] = bin_correct[nz] / bin_counts[nz]
    weights = bin_counts / len(y_true)
    ece     = np.sum(weights * np.abs(prob_true - bin_conf))
    valid = bin_counts > 0
    return ece, prob_true[valid], bin_conf[valid]

def bootstrap_auroc(error_labels, uncertainty_scores, n_bootstrap=1000, confidence=0.95):
    n = len(error_labels)
    samples = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        try:
            val = roc_auc_score(error_labels[idx], uncertainty_scores[idx])
            samples.append(val)
        except ValueError:
            pass 
    samples  = np.array(samples)
    alpha    = (1 - confidence) / 2
    auroc_ci = np.percentile(samples, [alpha * 100, (1 - alpha) * 100])
    return samples.mean(), auroc_ci

# ============================================================
# 3. MAIN LOGIC
# ============================================================
@torch.no_grad()
def run_mc_dropout_confidence(target_fold=1, mc_samples=30):
    
    # 0. UPDATE CONFIG
    update_config_for_outer_fold(target_fold)
    
    # Check explicitly if file exists (Optional but helpful for debugging)
    if config.PATH_SEG_INFERENCE_CSV == "" or not os.path.exists(config.PATH_SEG_INFERENCE_CSV):
        print(f"[WARNING] Segmentation CSV not found at: '{config.PATH_SEG_INFERENCE_CSV}'")
        print("Ensuring data prep runs anyway, assuming it might generate it or use defaults...")

    # 1. Load Data
    print(f"\n[1/10] Loading data for Fold {target_fold}...")
    # PASS THE CONFIG MODULE EXPLICITLY
    feature_csv_path = run_data_prep(config)
    df = pd.read_csv(feature_csv_path)

    # Filter for TEST set
    fold_str = f"Fold_{config.CURRENT_FOLD}"
    test_df = df[df["input_image_path"].str.contains(f"{fold_str}/Test")].reset_index(drop=True)
    test_df["stage_label"] = test_df["stage_label"].astype(int)
    test_df["label"] = test_df["stage_label"]
    test_df["label_idx"] = (test_df["stage_label"] - 1).clip(lower=0)
    print(f"   Test samples : {len(test_df)}")

    # 2. DataLoader
    loader_df = test_df.copy()
    loader_df["label"] = loader_df["label_idx"] 
    dl_test = DataLoader(
        CvmMultiInputDataset(loader_df, config, is_train=False),
        batch_size  = config.CLASS_BATCH_SIZE,
        shuffle     = False,
        num_workers = 2,
        pin_memory  = True,
    )

    # 3. Load Model
    BACKBONE_NAME = 'convnext_base' 
    print(f"\n[3/10] Loading model ({BACKBONE_NAME})...")
    model = CVMGlobalClassifier(
        num_classes   = config.CLASS_NUM_CLASSES,
        backbone_type = BACKBONE_NAME,
    ).to(config.DEVICE)

    model_path = os.path.join(
        config.PATH_CLASS_INDIVIDUAL_OUTPUT,
        f"best_individual_model_2step_{BACKBONE_NAME}.pth"
    )
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")

    print(f"   Loading weights from: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    model.eval()
    enable_mc_dropout(model)

    # 4. Inference Loop
    print(f"\n[4/10] Running {mc_samples} MC-Dropout passes...")
    mc_probs_list = []      
    learned_conf_list = []  

    for _ in tqdm(range(mc_samples), desc="   Sampling"):
        pass_probs = []
        pass_confs = []
        for batch in dl_test:
            batch_gpu = {k: v.to(config.DEVICE) for k, v in batch.items() if k != "label"}
            logits, confidence_score = model(batch_gpu)
            probs = logits_to_probs(logits)
            pass_probs.append(probs.cpu().numpy())
            pass_confs.append(confidence_score.cpu().numpy())
        mc_probs_list.append(np.vstack(pass_probs))
        learned_conf_list.append(np.vstack(pass_confs))

    mc_probs = np.stack(mc_probs_list, axis=0)       
    mc_confs = np.stack(learned_conf_list, axis=0)   

    # 5. Metrics
    print("\n[5/10] Computing metrics...")
    mean_probs = mc_probs.mean(axis=0)   
    mean_learned_conf = mc_confs.mean(axis=0).flatten() 
    std_learned_conf  = mc_confs.std(axis=0).flatten()

    y_pred_idx = mean_probs.argmax(axis=1)
    y_true_idx = test_df["label_idx"].values
    correct_mask = (y_pred_idx == y_true_idx)
    y_pred = y_pred_idx + 1
    y_true = test_df["label"].values

    max_prob_confidence = mean_probs.max(axis=1)
    predictive_entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-8), axis=1)
    expected_entropy = -np.mean(np.sum(mc_probs * np.log(mc_probs + 1e-8), axis=2), axis=0)
    mutual_information = predictive_entropy - expected_entropy

    accuracy = correct_mask.mean()
    print(f"   Accuracy            : {accuracy:.4f}")
    print(f"   Mean Learned Conf   : {mean_learned_conf.mean():.4f}")

    # 6. AUROC
    print("\n[6/10] Computing AUROC...")
    error_labels = (~correct_mask).astype(int)
    entropy_auroc, entropy_ci = bootstrap_auroc(error_labels, predictive_entropy)
    learned_conf_auroc, _ = bootstrap_auroc(error_labels, 1 - mean_learned_conf)
    print(f"   Entropy AUROC       : {entropy_auroc:.4f}")
    print(f"   Learned Conf AUROC  : {learned_conf_auroc:.4f}")

    # 7. Risk-Coverage
    print("\n[7/10] Computing Risk-Coverage...")
    coverages, risks = compute_risk_coverage(predictive_entropy, correct_mask, min_coverage=0.1)
    if len(coverages) > 0:
        idx_sort = np.argsort(coverages)
        aurc = np.trapz(risks[idx_sort], coverages[idx_sort])
        print(f"   AURC : {aurc:.4f}")
    else:
        print("   AURC : N/A (Insufficient coverage)")

    # 8. ECE
    print("\n[8/10] Computing Calibration (ECE)...")
    y_pred_probs_max = mean_probs[np.arange(len(y_true_idx)), y_pred_idx]
    ece, prob_true, prob_pred = compute_ece(y_true_idx, y_pred_idx, y_pred_probs_max)
    print(f"   ECE : {ece:.4f}")

    # 9. Save
    print("\n[9/10] Saving results...")
    out_dir = os.path.join(config.PATH_CLASS_INDIVIDUAL_OUTPUT, f"mc_dropout_fold_{config.CURRENT_FOLD}")
    os.makedirs(out_dir, exist_ok=True)

    # Plot Auditor vs Entropy
    plt.figure(figsize=(6, 5))
    plt.scatter(mean_learned_conf[correct_mask], predictive_entropy[correct_mask], alpha=0.6, label="Correct", color='g')
    plt.scatter(mean_learned_conf[~correct_mask], predictive_entropy[~correct_mask], alpha=0.6, label="Incorrect", color='r')
    plt.xlabel("Learned Confidence (Auditor)")
    plt.ylabel("Predictive Entropy")
    plt.title(f"Auditor Confidence vs Entropy (Fold {config.CURRENT_FOLD})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "auditor_vs_entropy.png"))
    plt.close()

    # Save CSV
    results_df = test_df.copy()
    results_df["true_stage"] = y_true
    results_df["predicted_stage"] = y_pred
    results_df["correct"] = correct_mask
    results_df["softmax_confidence"] = max_prob_confidence
    results_df["predictive_entropy"] = predictive_entropy
    results_df["mutual_information"] = mutual_information
    results_df["learned_confidence"] = mean_learned_conf
    results_df["learned_confidence_std"] = std_learned_conf

    for stage in range(1, config.CLASS_NUM_CLASSES + 1):
        i = stage - 1
        results_df[f"prob_stage_{stage}"] = mean_probs[:, i]

    csv_path = os.path.join(out_dir, "per_sample_results_auditor.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"   Saved per-sample CSV to: {csv_path}")
    print("   Done!")

if __name__ == "__main__":
    TARGET_FOLD_TO_RUN = 1 
    MC_SAMPLES = 30
    run_mc_dropout_confidence(target_fold=TARGET_FOLD_TO_RUN, mc_samples=MC_SAMPLES)