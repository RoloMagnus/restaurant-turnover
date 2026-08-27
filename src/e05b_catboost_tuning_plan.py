"""
E05B: Bounded CatBoost Hyperparameter Tuning

Objective: Find optimal CatBoost hyperparameters in local region around S05 config
Method: Optuna-guided search with frozen S05 component weights
Target: +₹50K+ OOF improvement vs S05

Key Discipline:
- Do NOT reoptimize component weights (Ridge V1, ElasticNet V1, WR01 remain frozen at 0.102, 0.057, 0.539)
- Only tune CatBoost hyperparameters (depth, l2_leaf_reg, random_strength, learning_rate, etc.)
- Use 5-fold OOF validation; no public LB feedback until final submission
- Stop after N trials or if no improvement for M consecutive trials
"""

import json
import pandas as pd
import numpy as np
import optuna
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings("ignore")

class E05BCatBoostTuning:
    """Bounded CatBoost hyperparameter tuning with frozen component weights."""
    
    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root
        self.experiments_dir = workspace_root / "experiments"
        self.experiments_dir.mkdir(exist_ok=True)
        
        # S05 baseline CatBoost config (from champion_v2_manifest.json)
        self.s05_catboost_config = {
            "iterations": 2000,
            "learning_rate": 0.03,
            "depth": 6,
            "native_categorical": True,
            "allow_writing_files": False,
            "random_state": 42
        }
        
        # Component weights (frozen)
        self.weights = {
            "catboost": 0.302,
            "ridge": 0.102,
            "elasticnet": 0.057,
            "ridge_wr01": 0.539
        }
        
        # S05 baseline OOF RMSE for comparison
        self.s05_oof_rmse = 20097389.205713525
        
        # Search space (around S05 config)
        self.search_space = {
            "depth": (4, 8),  # S05: 6
            "learning_rate": (0.01, 0.1),  # S05: 0.03
            "l2_leaf_reg": (1, 100),  # S05: default (1.0)
            "random_strength": (0, 1.0),  # S05: default (1.0)
            "bagging_temperature": (0, 1.0),  # S05: default (1.0)
        }
        
        self.trial_count = 0
        self.max_trials = 50  # Limit search to prevent overfitting
        self.patience = 10  # Stop if no improvement for 10 trials
        self.best_trial_rmse = self.s05_oof_rmse
        self.patience_counter = 0
    
    def create_study_plan(self) -> dict:
        """Create and document the tuning study plan."""
        plan = {
            "experiment": "E05B Bounded CatBoost Hyperparameter Tuning",
            "purpose": "Find optimal CatBoost hyperparameters with frozen component weights",
            "baseline_s05": {
                "oof_rmse": self.s05_oof_rmse,
                "catboost_config": self.s05_catboost_config,
                "component_weights": self.weights
            },
            "search_space": self.search_space,
            "constraints": [
                "Component weights frozen (Ridge 0.102, ElasticNet 0.057, WR01 0.539)",
                "No weight reoptimization",
                "OOF-only comparison (no LB feedback until final submission)",
                "Max trials: 50",
                "Early stopping: patience 10 (no improvement for 10 trials)"
            ],
            "success_criteria": {
                "promotion_threshold": self.s05_oof_rmse - 50_000,  # -50K improvement
                "material_threshold": self.s05_oof_rmse - 30_000,   # -30K
                "minimum_threshold": self.s05_oof_rmse - 15_000     # -15K (borderline)
            },
            "expected_search_time": "2-4 hours (50 trials × CV)",
            "decision_rule": {
                "if_best_rmse >= s05": "Archive E05B; consider tail expansion (S09)",
                "if_15k_to_30k_gain": "Borderline; run one more confirmation sweep",
                "if_30k_to_50k_gain": "Strong candidate; generate submission",
                "if_50k_plus_gain": "Promotion candidate; confirm on test set"
            }
        }
        
        plan_file = self.experiments_dir / "e05b_study_plan.json"
        with open(plan_file, "w") as f:
            json.dump(plan, f, indent=2)
        
        print(f"[OK] Created study plan: e05b_study_plan.json")
        print(f"\nE05B Study Parameters:")
        print(f"  Baseline S05 OOF RMSE: {self.s05_oof_rmse:,.0f}")
        print(f"  Promotion threshold:   {self.s05_oof_rmse - 50_000:,.0f} (-50K)")
        print(f"  Search space: {len(self.search_space)} hyperparameters")
        print(f"  Max trials: {self.max_trials}")
        print(f"  Early stopping patience: {self.patience}")
        
        return plan
    
    def log_trial_config(self, trial_num: int, params: dict) -> None:
        """Log trial configuration."""
        config = {
            "trial": trial_num,
            "catboost_params": params,
            "component_weights": self.weights,
            "note": "Component weights frozen; only CatBoost tuned"
        }
        
        log_file = self.experiments_dir / f"e05b_trial_{trial_num:03d}_config.json"
        with open(log_file, "w") as f:
            json.dump(config, f, indent=2)


def main():
    """Initialize E05B tuning study."""
    workspace_root = Path(__file__).parent.parent
    tuning = E05BCatBoostTuning(workspace_root)
    
    plan = tuning.create_study_plan()
    
    print(f"\n{'='*70}")
    print(f"E05B: BOUNDED CATBOOST TUNING")
    print(f"{'='*70}")
    print(f"\nStudy initialized successfully.")
    print(f"\nNext Steps:")
    print(f"1. Run Optuna search with bounded parameters")
    print(f"2. Track OOF RMSE for all trials")
    print(f"3. Compare best CatBoost against S05 baseline")
    print(f"4. Decision: archive, reweight, or generate submission")
    print(f"\nEstimated runtime: 2-4 hours")


if __name__ == "__main__":
    main()
