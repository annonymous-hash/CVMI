import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.utils.data import DataLoader

from .dataset import CvmMultiInputDataset
from .model import CVMGlobalClassifier
from .data_prep import run_data_prep
from sklearn.metrics import roc_auc_score
from scipy import stats

# ============================================================
# Matplotlib Publication Settings
# ============================================================
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ============================================================
# CORAL logits → class probabilities
# ============================================================
def logits_to_probs(logits):
    """
    Convert CORAL ordinal logits to class probabilities.

    Args:
        logits: (B, K-1) ordinal regression logits
    Returns:
        class_probs: (B, K) normalised class probabilities
    """
    probas = torch.sigmoid(logits)          # (B, K-1)
    B, _ = probas.shape

    ones  = torch.ones ((B, 1), device=logits.device)
    zeros = torch.zeros((B, 1), device=logits.device)

    extended   = torch.cat([ones, probas, zeros], dim=1)
    class_probs = extended[:, :-1] - extended[:, 1:]

    class_probs = torch.clamp(class_probs, min=0.0)
    class_probs = class_probs / (class_probs.sum(dim=1, keepdim=True) + 1e-8)

    return class_probs


# ============================================================
# Enable MC Dropout  (Dropout ON, everything else eval)
# ============================================================
def enable_mc_dropout(model):
    """Keep dropout active at inference time for MC sampling."""
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()
        else:
            m.eval()


# ============================================================
# Risk-Coverage Computation
# ============================================================
def compute_risk_coverage(entropy, correct_mask, min_coverage=0.1):
    """
    Build the risk-coverage curve.

    Samples are sorted from LEAST uncertain to MOST uncertain.
    We iterate keeping the k most-certain samples and compute
    their error rate (risk).  As k shrinks the coverage drops
    and the risk should fall — that's the desired behaviour.

    Args:
        entropy      : (N,) uncertainty score per sample
        correct_mask : (N,) bool — True when prediction is correct
        min_coverage : float, minimum coverage fraction to return
    Returns:
        coverages : 1-D array, ascending from min_coverage to 1.0
        risks     : 1-D array, error rate at each coverage level
    """
    # Sort ascending = least uncertain first
    order          = np.argsort(entropy)
    correct_sorted = correct_mask[order]

    N = len(correct_sorted)

    cumulative_correct = np.cumsum(correct_sorted)
    ks         = np.arange(1, N + 1)
    accuracies = cumulative_correct / ks
    risks      = 1.0 - accuracies
    coverages  = ks / N

    mask = coverages >= min_coverage
    return coverages[mask], risks[mask]


# ============================================================
# Multi-Class ECE
# ============================================================
def compute_ece(y_true, y_pred, y_pred_probs, n_bins=10):
    """
    Expected Calibration Error for multi-class problems.

    Bins samples by their *max confidence* and compares mean
    confidence vs actual accuracy within each bin.

    Args:
        y_true       : (N,) true class indices (0-indexed)
        y_pred       : (N,) predicted class indices (0-indexed)
        y_pred_probs : (N,) confidence = max probability
        n_bins       : number of equal-width bins in [0, 1]
    Returns:
        ece              : scalar ECE value
        prob_true_plot   : per-bin accuracy   (non-empty bins only)
        prob_pred_plot   : per-bin confidence (non-empty bins only)
    """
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


# ============================================================
# Bootstrap CI for AUROC
# ============================================================
def bootstrap_auroc(error_labels, uncertainty_scores,
                    n_bootstrap=1000, confidence=0.95):
    """
    Bootstrap 95 % CI for the AUROC (uncertainty → error detection).

    Args:
        error_labels       : (N,) int  1 = wrong prediction
        uncertainty_scores : (N,) float
        n_bootstrap        : resample iterations
        confidence         : CI width
    Returns:
        auroc_mean : float
        auroc_ci   : [lower, upper]
    """
    n = len(error_labels)
    samples = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        try:
            samples.append(roc_auc_score(error_labels[idx],
                                         uncertainty_scores[idx]))
        except ValueError:
            pass   # skip if only one class in resample

    samples   = np.array(samples)
    alpha     = (1 - confidence) / 2
    auroc_ci  = np.percentile(samples, [alpha * 100, (1 - alpha) * 100])
    return samples.mean(), auroc_ci


# ============================================================
# MAIN
# ============================================================
@torch.no_grad()
def run_mc_dropout_confidence(config, mc_samples=30):
    print("\n[1/10] Loading data and preparing vertebrae...")
    feature_csv_path = run_data_prep(config)
    df = pd.read_csv(feature_csv_path)

    # FIX: Helper to handle non-numeric folder names like 'selected_images'
    def safe_label_convert(val):
        try:
            return int(val)
        except (ValueError, TypeError):
            # Default to 1 (or any integer) for unknown stages in external images
            return 1 

    if getattr(config, 'RUN_EXTERNAL_INFERENCE', False):
        test_df = df.copy().reset_index(drop=True)
        # Prevent ValueError by safely converting labels
        test_df["stage_label"] = test_df["stage_label"].apply(safe_label_convert)
    else:
        fold_str = f"Fold_{config.CURRENT_FOLD}"
        test_df = df[df["input_image_path"].str.contains(f"{fold_str}/Test")].reset_index(drop=True)
        test_df["stage_label"] = test_df["stage_label"].astype(int)

    # Set numeric labels for the model
    test_df["label"] = test_df["stage_label"]
    test_df["label_idx"] = (test_df["stage_label"] - 1).clip(lower=0)

    print(f"   Fold         : {config.CURRENT_FOLD}")
    print(f"   Test samples : {len(test_df)}")
    print(f"   Stages       : 1–{config.CLASS_NUM_CLASSES}")
    for stage in sorted(test_df["label"].unique()):
        count = (test_df["label"] == stage).sum()
        print(f"      Stage {stage}: {count} samples")

    # ----------------------------------------------------------
    # 2. DataLoader  (model needs 0-indexed labels)
    # ----------------------------------------------------------
    print("\n[2/10] Creating DataLoader...")
    loader_df              = test_df.copy()
    loader_df["label"]     = loader_df["label_idx"]

    dl_test = DataLoader(
        CvmMultiInputDataset(loader_df, config, is_train=False),
        batch_size  = config.CLASS_BATCH_SIZE,
        shuffle     = False,
        num_workers = 2,
        pin_memory  = True,
    )

    # ----------------------------------------------------------
    # 3. Model
    # ----------------------------------------------------------
    print("\n[3/10] Loading model...")
    BACKBONE_NAME = config.BACKBONE_NAME

    model = CVMGlobalClassifier(
        num_classes   = config.CLASS_NUM_CLASSES,
        backbone_type = BACKBONE_NAME,
    ).to(config.DEVICE)

    model_path = os.path.join(
        config.PATH_CLASS_INDIVIDUAL_OUTPUT,
        f"best_individual_model_{config.BACKBONE_NAME}.pth"
    )
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")

    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    model.eval()
    enable_mc_dropout(model)
    print(f"   Loaded: {BACKBONE_NAME}")

    # ----------------------------------------------------------
    # 4. MC Dropout inference
    # ----------------------------------------------------------
    print(f"\n[4/10] Running {mc_samples} MC-Dropout passes...")
    mc_probs = []

    for _ in tqdm(range(mc_samples), desc="   MC Samples"):
        pass_probs = []
        for batch in dl_test:
            batch_gpu = {k: v.to(config.DEVICE)
                         for k, v in batch.items() if k != "label"}
            logits = model(batch_gpu)
            probs  = logits_to_probs(logits)
            pass_probs.append(probs.cpu().numpy())
        mc_probs.append(np.vstack(pass_probs))

    mc_probs = np.stack(mc_probs, axis=0)   # (T, N, C)
    print(f"   MC probs shape: {mc_probs.shape}  [T={mc_samples}, "
          f"N={mc_probs.shape[1]}, C={mc_probs.shape[2]}]")

    # ----------------------------------------------------------
    # 5. Aggregate predictions & uncertainty metrics
    # ----------------------------------------------------------
    print("\n[5/10] Computing uncertainty metrics...")

    mean_probs = mc_probs.mean(axis=0)   # (N, C) — mean over T passes
    std_probs  = mc_probs.std(axis=0)    # (N, C) — std  over T passes

    # Predictions
    y_pred_idx = mean_probs.argmax(axis=1)          # 0-indexed
    y_true_idx = test_df["label_idx"].values         # 0-indexed
    correct_mask = (y_pred_idx == y_true_idx)

    y_pred = y_pred_idx + 1                          # 1-indexed for display
    y_true = test_df["label"].values                 # 1-indexed for display

    # Confidence  = max probability across classes
    max_confidence = mean_probs.max(axis=1)          # (N,)

    # Predictive entropy  H[p̄]  — total uncertainty
    predictive_entropy = -np.sum(
        mean_probs * np.log(mean_probs + 1e-8), axis=1
    )

    # Expected entropy  E[H[p_t]]  — aleatoric uncertainty
    expected_entropy = -np.mean(
        np.sum(mc_probs * np.log(mc_probs + 1e-8), axis=2),
        axis=0,
    )

    # Mutual information  — epistemic uncertainty
    mutual_information = predictive_entropy - expected_entropy

    accuracy = correct_mask.mean()
    print(f"   Accuracy         : {accuracy:.4f}")
    print(f"   Mean confidence  : {max_confidence.mean():.4f}")
    print(f"   Mean entropy     : {predictive_entropy.mean():.4f}")
    print(f"   Mean MI          : {mutual_information.mean():.4f}")

    # ----------------------------------------------------------
    # 6. AUROC  (uncertainty → error detection)
    # ----------------------------------------------------------
    print("\n[6/10] Computing AUROC for error detection...")
    error_labels = (~correct_mask).astype(int)

    entropy_auroc, entropy_ci = bootstrap_auroc(
        error_labels, predictive_entropy, n_bootstrap=1000)
    mi_auroc, mi_ci = bootstrap_auroc(
        error_labels, mutual_information,  n_bootstrap=1000)

    print(f"   Entropy AUROC : {entropy_auroc:.4f}  "
          f"[{entropy_ci[0]:.4f}, {entropy_ci[1]:.4f}]")
    print(f"   MI AUROC      : {mi_auroc:.4f}  "
          f"[{mi_ci[0]:.4f}, {mi_ci[1]:.4f}]")

    # ----------------------------------------------------------
    # 7. Risk-Coverage
    # ----------------------------------------------------------
    print("\n[7/10] Computing risk-coverage curve...")
    coverages, risks = compute_risk_coverage(
        predictive_entropy, correct_mask, min_coverage=0.1)

    idx_sort         = np.argsort(coverages)
    coverages_sorted = coverages[idx_sort]
    risks_sorted     = risks[idx_sort]
    aurc             = np.trapz(risks_sorted, coverages_sorted)
    print(f"   AURC : {aurc:.4f}")

    # ----------------------------------------------------------
    # 8. Calibration
    # ----------------------------------------------------------
    print("\n[8/10] Computing calibration metrics...")
    y_pred_probs = mean_probs[np.arange(len(y_true_idx)), y_pred_idx]
    ece, prob_true, prob_pred = compute_ece(
        y_true_idx, y_pred_idx, y_pred_probs, n_bins=10)
    print(f"   ECE : {ece:.4f}")

    # ----------------------------------------------------------
    # 9. Per-stage analysis
    # ----------------------------------------------------------
    print("\n[9/10] Per-stage analysis...")
    class_stats = []
    for stage in range(1, config.CLASS_NUM_CLASSES + 1):
        mask = (y_true == stage)
        if mask.sum() == 0:
            continue
        class_stats.append({
            "Stage"            : stage,
            "Count"            : int(mask.sum()),
            "Accuracy"         : float(correct_mask[mask].mean()),
            "Mean_Entropy"     : float(predictive_entropy[mask].mean()),
            "Mean_MI"          : float(mutual_information[mask].mean()),
            "Mean_Confidence"  : float(max_confidence[mask].mean()),
        })
        print(f"   Stage {stage}: "
              f"Acc={class_stats[-1]['Accuracy']:.3f}  "
              f"Entropy={class_stats[-1]['Mean_Entropy']:.3f}  "
              f"MI={class_stats[-1]['Mean_MI']:.3f}  "
              f"Conf={class_stats[-1]['Mean_Confidence']:.3f}  "
              f"(n={class_stats[-1]['Count']})")

    # ----------------------------------------------------------
    # 10. Save everything
    # ----------------------------------------------------------
    print("\n[10/10] Saving results...")
    out_dir = os.path.join(
        config.PATH_CLASS_INDIVIDUAL_OUTPUT,
        f"mc_dropout_fold_{config.CURRENT_FOLD}",
    )
    os.makedirs(out_dir, exist_ok=True)

    # ── PLOT 1 : Entropy vs Confidence ────────────────────────
    plt.figure(figsize=(6, 5))
    plt.scatter(max_confidence[ correct_mask],
                predictive_entropy[ correct_mask],
                alpha=0.6, label="Correct")
    plt.scatter(max_confidence[~correct_mask],
                predictive_entropy[~correct_mask],
                alpha=0.6, label="Incorrect")
    plt.xlabel("Confidence")
    plt.ylabel("Predictive Entropy")
    plt.title(f"Confidence vs Uncertainty (Fold {config.CURRENT_FOLD})")
    plt.grid(alpha=0.25)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "entropy_vs_confidence.png"),
                dpi=600, bbox_inches="tight")
    plt.close()

    # ── PLOT 2 : Entropy boxplot ───────────────────────────────
    plt.figure(figsize=(6, 5))
    plt.boxplot(
        [predictive_entropy[correct_mask],
         predictive_entropy[~correct_mask]],
        labels=["Correct", "Incorrect"],
        showfliers=False,
    )
    plt.ylabel("Predictive Entropy")
    plt.title(f"Entropy Distribution by Correctness (Fold {config.CURRENT_FOLD})")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "entropy_boxplot.png"),
                dpi=600, bbox_inches="tight")
    plt.close()

    # ── PLOT 3 : Risk-Coverage ────────────────────────────────
    plt.figure(figsize=(6, 5))
    plt.plot(coverages_sorted, risks_sorted,
             linewidth=2.5, marker="o", markersize=4,
             markevery=max(1, len(coverages_sorted) // 20),
             label="Selective Model")
    plt.axhline(y=1 - accuracy, linestyle="--", linewidth=2,
                label=f"Baseline Error ({(1-accuracy)*100:.1f} %)")
    plt.xlabel("Coverage")
    plt.ylabel("Risk (Error Rate)")
    plt.title(f"Risk-Coverage Curve (Fold {config.CURRENT_FOLD})\n"
              f"AURC = {aurc:.4f}")
    plt.xlim(coverages_sorted.min(), 1.0)
    plt.ylim(0, max(risks_sorted) * 1.1)
    plt.grid(alpha=0.25)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "risk_coverage_curve.png"),
                dpi=600, bbox_inches="tight")
    plt.close()

    # ── PLOT 4 : Calibration curve ────────────────────────────
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=2,
             label="Perfect Calibration")
    plt.plot(prob_pred, prob_true,
             marker="o", linewidth=2.5, markersize=7, label="Model")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(f"Calibration Curve (Fold {config.CURRENT_FOLD})\n"
              f"ECE = {ece:.4f}")
    plt.grid(alpha=0.25)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "calibration_curve.png"),
                dpi=600, bbox_inches="tight")
    plt.close()

    # ── PLOT 5 : Uncertainty decomposition ───────────────────
    plt.figure(figsize=(6, 5))
    ale_c = expected_entropy[ correct_mask].mean()
    ale_i = expected_entropy[~correct_mask].mean()
    epi_c = mutual_information[ correct_mask].mean()
    epi_i = mutual_information[~correct_mask].mean()
    x = np.arange(2)
    plt.bar(x, [ale_c, ale_i], label="Aleatoric (Data)")
    plt.bar(x, [epi_c, epi_i], bottom=[ale_c, ale_i], label="Epistemic (Model)")
    for i, (a, e) in enumerate([(ale_c, epi_c), (ale_i, epi_i)]):
        plt.text(i, a + e + 0.005, f"{a+e:.3f}",
                 ha="center", va="bottom", fontsize=10)
    plt.xticks(x, ["Correct", "Incorrect"])
    plt.ylabel("Uncertainty")
    plt.title(f"Uncertainty Decomposition (Fold {config.CURRENT_FOLD})")
    plt.legend(frameon=False)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "uncertainty_decomposition.png"),
                dpi=600, bbox_inches="tight")
    plt.close()

    # ── PLOT 6 : Per-stage accuracy + uncertainty ─────────────
    if class_stats:
        class_df = pd.DataFrame(class_stats)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.bar(class_df["Stage"], class_df["Accuracy"])
        ax1.axhline(y=accuracy, linestyle="--", label="Overall")
        ax1.set_xlabel("Stage")
        ax1.set_ylabel("Accuracy")
        ax1.set_title("Per-Stage Accuracy")
        ax1.set_xticks(class_df["Stage"])
        ax1.set_ylim(0, 1.05)
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(frameon=False)

        w = 0.35
        x = class_df["Stage"]
        ax2.bar(x - w/2, class_df["Mean_Entropy"], w, label="Predictive Entropy")
        ax2.bar(x + w/2, class_df["Mean_MI"],      w, label="Mutual Information")
        ax2.set_xlabel("Stage")
        ax2.set_ylabel("Uncertainty")
        ax2.set_title("Per-Stage Uncertainty")
        ax2.set_xticks(x)
        ax2.legend(frameon=False)
        ax2.grid(axis="y", alpha=0.25)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "per_stage_analysis.png"),
                    dpi=600, bbox_inches="tight")
        plt.close()

    # ── CSV 1 : per-sample results ────────────────────────────
    results_df = test_df.copy()
    # Keep all original columns (includes input_image_path, etc.)

    # Core prediction info
    results_df["true_stage"]         = y_true          # 1-indexed
    results_df["predicted_stage"]    = y_pred           # 1-indexed
    results_df["correct"]            = correct_mask

    # Per-sample uncertainty
    results_df["confidence"]         = max_confidence
    results_df["predictive_entropy"] = predictive_entropy
    results_df["expected_entropy"]   = expected_entropy
    results_df["mutual_information"] = mutual_information

    # Per-stage mean probability + std across all T MC passes
    for stage in range(1, config.CLASS_NUM_CLASSES + 1):
        i = stage - 1
        results_df[f"prob_stage_{stage}"] = mean_probs[:, i]
        results_df[f"std_stage_{stage}"]  = std_probs [:, i]

    results_df.to_csv(
        os.path.join(out_dir, "per_sample_results.csv"), index=False)
    print("   Saved: per_sample_results.csv")
    print(f"          Columns: {list(results_df.columns)}")

    # ── CSV 2 : per-stage statistics ──────────────────────────
    if class_stats:
        pd.DataFrame(class_stats).to_csv(
            os.path.join(out_dir, "per_stage_statistics.csv"), index=False)
        print("   Saved: per_stage_statistics.csv")

    # ── CSV 3 : fold summary ──────────────────────────────────
    summary_df = pd.DataFrame([{
        "Fold"                              : config.CURRENT_FOLD,
        "Accuracy"                          : accuracy,
        "MC_Samples"                        : mc_samples,
        "Mean_Max_Confidence"               : max_confidence.mean(),
        "Std_Max_Confidence"                : max_confidence.std(),
        "Mean_Predictive_Entropy"           : predictive_entropy.mean(),
        "Std_Predictive_Entropy"            : predictive_entropy.std(),
        "Mean_Expected_Entropy"             : expected_entropy.mean(),
        "Mean_Mutual_Information"           : mutual_information.mean(),
        "Std_Mutual_Information"            : mutual_information.std(),
        "Entropy_Correct_Mean"              : predictive_entropy[ correct_mask].mean(),
        "Entropy_Incorrect_Mean"            : predictive_entropy[~correct_mask].mean(),
        "MI_Correct_Mean"                   : mutual_information[ correct_mask].mean(),
        "MI_Incorrect_Mean"                 : mutual_information[~correct_mask].mean(),
        "Entropy_Error_AUROC"               : entropy_auroc,
        "Entropy_AUROC_CI_Lower"            : entropy_ci[0],
        "Entropy_AUROC_CI_Upper"            : entropy_ci[1],
        "MI_Error_AUROC"                    : mi_auroc,
        "MI_AUROC_CI_Lower"                 : mi_ci[0],
        "MI_AUROC_CI_Upper"                 : mi_ci[1],
        "AURC"                              : aurc,
        "ECE"                               : ece,
        "Uncertainty_Ratio_Epistemic_Total" :
            mutual_information.mean() / (predictive_entropy.mean() + 1e-8),
    }])
    summary_df.to_csv(
        os.path.join(out_dir, "mc_dropout_summary.csv"), index=False)
    print("   Saved: mc_dropout_summary.csv")

    # ----------------------------------------------------------
    # Final console summary
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Accuracy           : {accuracy:.4f}")
    print(f"  Entropy AUROC      : {entropy_auroc:.4f}  "
          f"[{entropy_ci[0]:.4f}, {entropy_ci[1]:.4f}]")
    print(f"  AURC               : {aurc:.4f}  (lower is better)")
    print(f"  ECE                : {ece:.4f}  (lower is better)")
    print(f"  Mean Entropy       : {predictive_entropy.mean():.4f}")
    print(f"  Mean MI            : {mutual_information.mean():.4f}")
    print(f"  Epistemic/Total    : "
          f"{mutual_information.mean()/(predictive_entropy.mean()+1e-8):.4f}")
    print("=" * 60)
    print(f"\nResults saved to: {out_dir}\n")

    return {
        "accuracy"       : accuracy,
        "entropy_auroc"  : entropy_auroc,
        "aurc"           : aurc,
        "ece"            : ece,
        "mean_entropy"   : predictive_entropy.mean(),
        "mean_mi"        : mutual_information.mean(),
    }


# ============================================================
# Entry Point
# ============================================================
if __name__ == "__main__":
    from config import Config

    config              = Config()
    config.CURRENT_FOLD = 0

    results = run_mc_dropout_confidence(config, mc_samples=30)
    print("Done!")
