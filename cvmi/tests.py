import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, ttest_rel
import os

# 1. Paths
ai_file = "/home/cvpr_ug_4/dhruv/cvmi_latest/cvmi/inference_outputs/final_ensemble_results_5folds.csv"
clinic_file = "/home/cvpr_ug_4/dhruv/cvmi_latest/cvmi/Clinical_Reviews.csv"
out_dir = "/home/cvpr_ug_4/dhruv/cvmi_latest/cvmi/inference_outputs"

# 2. Data Loading & Cleaning
df_ai = pd.read_csv(ai_file)
df_clinic = pd.read_csv(clinic_file)
df_ai['Image_Name_clean'] = df_ai['Image_Name'].astype(str).str.replace(r'\.jpg$', '', regex=True)
df_clinic['Image_Name_clean'] = df_clinic['Image_Name'].astype(str)

df_merged = pd.merge(
    df_ai[['Image_Name_clean', 'Ensemble_Stage']], 
    df_clinic[['Image_Name_clean', 'Junior1', 'Junior2', 'Dr Vinay', 'Dr Manoj']], 
    on='Image_Name_clean', how='inner'
)
df_merged.rename(columns={'Ensemble_Stage': 'Model'}, inplace=True)

# 3. Statistical Testing
reviewers = ['Junior1', 'Junior2', 'Dr Manoj', 'Dr Vinay']
target = 'Model'
stats_results = []

for rater in reviewers:
    data = df_merged[[target, rater]].dropna()
    t_stat, p_t = ttest_rel(data[target], data[rater])
    u_stat, p_u = mannwhitneyu(data[target], data[rater], alternative='two-sided')
    
    stats_results.append({
        'Comparison': f'Model vs {rater}',
        'Paired_T_P_Value': p_t,
        'MannWhitney_U_P_Value': p_u,
        'Mean_Diff': (data[target] - data[rater]).mean()
    })

df_stats = pd.DataFrame(stats_results)

# 5. Pointplot - FIXED WARNINGS
plt.figure(figsize=(10, 5))
# Fixed: Changed join=False to linestyle='none'
sns.pointplot(
    data=df_stats, 
    x='Comparison', 
    y='Mean_Diff', 
    linestyle='none', 
    capsize=.1
)
plt.axhline(0, ls='--', color='red', alpha=0.5)
plt.title("Mean Difference from Model (Bias Check)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Mean_Difference_Plot_Fixed.pdf"), format='pdf')

print(f"Stats and plots saved successfully to: {out_dir}")