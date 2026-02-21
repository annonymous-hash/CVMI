import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, accuracy_score, confusion_matrix
import itertools

# 1. Define output directory and file paths
out_dir = "/home/cvpr_ug_4/dhruv/cvmi_latest/cvmi/inference_outputs"
os.makedirs(out_dir, exist_ok=True)

ai_file = "/home/cvpr_ug_4/dhruv/cvmi_latest/cvmi/inference_outputs/final_ensemble_results_5folds.csv"
clinic_file = "/home/cvpr_ug_4/dhruv/cvmi_latest/cvmi/Clinical_Reviews.csv"

# 2. Load the datasets
df_ai = pd.read_csv(ai_file)
df_clinic = pd.read_csv(clinic_file)

# 3. Preprocess Image_Name to match both DataFrames
df_ai['Image_Name_clean'] = df_ai['Image_Name'].astype(str).str.replace(r'\.jpg$', '', regex=True)
df_clinic['Image_Name_clean'] = df_clinic['Image_Name'].astype(str)

# 4. Merge datasets
df_merged = pd.merge(
    df_ai[['Image_Name_clean', 'Ensemble_Stage']], 
    df_clinic[['Image_Name_clean', 'Junior1', 'Junior2', 'Dr Vinay', 'Dr Manoj']], 
    on='Image_Name_clean', 
    how='inner'
)
# Rename AI to Model
df_merged.rename(columns={'Ensemble_Stage': 'Model'}, inplace=True)

# 5. CALCULATE THE CONSENSUS AVERAGES
df_merged['Avg_Juniors'] = np.round((df_merged['Junior1'] + df_merged['Junior2']) / 2.0).astype(int)
df_merged['Avg_Doctors'] = np.round((df_merged['Dr Vinay'] + df_merged['Dr Manoj']) / 2.0).astype(int)

# 6. Define strict order for raters as requested
raters = ['Junior1', 'Junior2', 'Dr Manoj', 'Dr Vinay', 'Model']
df_merged.dropna(subset=raters, inplace=True)

for r in raters:
    df_merged[r] = df_merged[r].astype(int)

# 7. Metric Function
def calculate_metrics(y1, y2):
    metrics = {}
    metrics['Pearson_R'], _ = pearsonr(y1, y2)
    metrics['Spearman_Rho'], _ = spearmanr(y1, y2)
    metrics['Cohen_Kappa_Unweighted'] = cohen_kappa_score(y1, y2)
    metrics['Cohen_Kappa_Linear'] = cohen_kappa_score(y1, y2, weights='linear')
    metrics['Cohen_Kappa_Quadratic'] = cohen_kappa_score(y1, y2, weights='quadratic')
    diffs = np.abs(y1 - y2)
    metrics['Mean_Abs_Diff'] = mean_absolute_error(y1, y2)
    metrics['Exact_Match_Acc'] = accuracy_score(y1, y2)
    metrics['Tol_1_Acc'] = np.mean(diffs <= 1)
    metrics['Tol_2_Acc'] = np.mean(diffs <= 2)
    return metrics

results = []
cms = {}
all_stages = np.sort(np.unique(df_merged[raters].values))

# 8. Calculate Pairwise Comparisons (keeping combinations for the CSV/Excel)
for rater1, rater2 in itertools.combinations(raters, 2):
    y1, y2 = df_merged[rater1], df_merged[rater2]
    m = calculate_metrics(y1, y2)
    m['Rater_1'], m['Rater_2'] = rater1, rater2
    results.append(m)
    
    # Generate and Save Confusion Matrices
    cm = confusion_matrix(y1, y2, labels=all_stages)
    pair_name = f"{rater1}_vs_{rater2}"
    cms[pair_name] = cm
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=all_stages, yticklabels=all_stages)
    plt.title(f'Confusion Matrix: {rater1} vs {rater2}')
    plt.xlabel(f'{rater2} Predicted Stage')
    plt.ylabel(f'{rater1} Predicted Stage')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"cm_{rater1}_{rater2}.png"))
    plt.close()

# 9. MICCAI Matrix Generation with Masked Diagonal
def save_publication_matrix(matrix_data, title, filename, label_top, label_bottom):
    plt.figure(figsize=(10, 8))
    # Create mask for the diagonal (True where we want to hide data)
    mask = np.eye(len(raters), dtype=bool)
    
    sns.set_theme(style="white")
    # Added linewidths=.5 and linecolor='lightgrey' to create the subtle boundary
    ax = sns.heatmap(matrix_data, mask=mask, annot=True, fmt=".3f", cmap="YlGnBu", 
                     xticklabels=raters, yticklabels=raters,
                     linewidths=0.5, linecolor='#EEEEEE', 
                     cbar_kws={"shrink": .8}, square=True)
    
    # Optional: Add a thin black spine/border around the entire plot area
    for _, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_color('#CCCCCC')
        spine.set_linewidth(1)

    plt.title(f"{title}\n({label_top} | {label_bottom})", fontsize=14, pad=20)
    plt.tight_layout()
    # Save as PDF for high-quality publication vector graphics
    plt.savefig(os.path.join(out_dir, f"{filename}.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(out_dir, f"{filename}.png"), dpi=300)
    plt.close()

# Prepare Data Matrices
n = len(raters)
mat_kappa_spearman = np.zeros((n, n))
mat_agreement = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        if i == j: continue
        r1, r2 = raters[i], raters[j]
        m = calculate_metrics(df_merged[r1], df_merged[r2])
        
        if i < j: # Upper Triangle
            mat_kappa_spearman[i, j] = m['Cohen_Kappa_Quadratic']
            mat_agreement[i, j] = m['Exact_Match_Acc']
        else: # Lower Triangle
            mat_kappa_spearman[i, j] = m['Spearman_Rho']
            mat_agreement[i, j] = m['Tol_1_Acc']

# Generate the two requested consolidated heatmaps
save_publication_matrix(mat_kappa_spearman, "Inter-Rater Reliability", 
                        "MICCAI_Kappa_Spearman_Matrix", "Top: Quad Kappa", "Bottom: Spearman")

save_publication_matrix(mat_agreement, "Inter-Rater Agreement Rates", 
                        "MICCAI_Agreement_Matrix", "Top: Exact Match (Diff=0)", "Bottom: Tol-1 (Diff<=1)")

# 10. Compile and Save Final Outputs
df_results = pd.DataFrame(results)
cols = ['Rater_1', 'Rater_2', 'Exact_Match_Acc', 'Tol_1_Acc', 'Tol_2_Acc', 'Mean_Abs_Diff', 
        'Cohen_Kappa_Unweighted', 'Cohen_Kappa_Linear', 'Cohen_Kappa_Quadratic', 'Pearson_R', 'Spearman_Rho']
df_results = df_results[cols]
df_results.to_csv(os.path.join(out_dir, "pairwise_metrics_results.csv"), index=False)

# Multi-sheet Excel
output_excel = os.path.join(out_dir, "pairwise_metrics_and_cms.xlsx")
with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
    df_results.to_excel(writer, sheet_name='Summary_Metrics', index=False)
    for pair_name, cm in cms.items():
        rater_1, rater_2 = pair_name.split('_vs_')
        cm_df = pd.DataFrame(cm, index=[f"{rater_1}_{s}" for s in all_stages], columns=[f"{rater_2}_{s}" for s in all_stages])
        cm_df.to_excel(writer, sheet_name=pair_name[:31])

print(f"Success! MICCAI PDFs, CM images, and reports saved to: {out_dir}")