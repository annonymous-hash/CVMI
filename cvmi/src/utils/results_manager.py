import os
import pandas as pd
import numpy as np

class ResultsManager:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        # Force creation of the directory immediately upon init
        self._ensure_dir()
        
        # Initialize with 'Fold' column if file doesn't exist
        if not os.path.exists(self.csv_path):
            pd.DataFrame(columns=["Fold"]).to_csv(self.csv_path, index=False)

    def _ensure_dir(self):
        """Helper to ensure parent directory exists"""
        if self.csv_path:
            parent_dir = os.path.dirname(self.csv_path)
            if parent_dir and not os.path.exists(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)

    def save_fold_metrics(self, fold_num, results_dict):
        try:
            # Double check directory exists before writing
            self._ensure_dir()
            
            # Read existing or create new DF if file was deleted
            if os.path.exists(self.csv_path):
                df = pd.read_csv(self.csv_path)
            else:
                df = pd.DataFrame(columns=["Fold"])
            
            # Prepare row
            row_data = {"Fold": f"Fold_{fold_num}"}
            row_data.update(results_dict)
            
            # Remove existing row for this fold (to allow re-runs)
            df = df[df["Fold"] != f"Fold_{fold_num}"]
            
            # Add new row
            df_new = pd.DataFrame([row_data])
            df = pd.concat([df, df_new], ignore_index=True)
            
            # Sort
            df.sort_values(by="Fold", inplace=True)
            
            df.to_csv(self.csv_path, index=False)
            print(f"[RESULTS] Saved Fold {fold_num} to {os.path.basename(self.csv_path)}")
            
        except Exception as e:
            print(f"[ERROR] Could not save metrics to {self.csv_path}: {e}")

    def calculate_final_statistics(self):
        if not os.path.exists(self.csv_path): return

        print(f"[STATS] Aggregating {os.path.basename(self.csv_path)}...")
        df = pd.read_csv(self.csv_path)
        
        # Clean old stats
        df = df[~df["Fold"].isin(["AVERAGE", "STD_DEV", "VARIANCE"])]
        
        # Select numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols: return
        
        # Calculate Stats
        mean_s = df[numeric_cols].mean()
        var_s = df[numeric_cols].var()
        std_s = df[numeric_cols].std()
        
        # Create rows
        mean_row = {"Fold": "AVERAGE"}
        mean_row.update(mean_s.to_dict())
        
        var_row = {"Fold": "VARIANCE"}
        var_row.update(var_s.to_dict())

        std_row = {"Fold": "STD_DEV"}
        std_row.update(std_s.to_dict())
        
        # Append
        df_final = pd.concat([
            df, 
            pd.DataFrame([mean_row]), 
            pd.DataFrame([var_row]), 
            pd.DataFrame([std_row])
        ], ignore_index=True)
        
        df_final.to_csv(self.csv_path, index=False)
        print(f"[STATS] Added Mean/Var/SD to {os.path.basename(self.csv_path)}")