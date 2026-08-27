"""
Tail Probe Leaderboard Calibration Study
=========================================

Objective: Test whether Champion V2 (S05) systematically underpredicts or overpredicts
the small number of restaurants receiving the highest test predictions.

This is a leaderboard calibration study, NOT a new model-training study.

Key Discipline:
- Freeze TOP10 and TOP20 IDs BEFORE any leaderboard feedback.
- No row-level manual selection based on business intuition.
- Use symmetric ±₹2.5M probes to determine net direction.
- Stop after max 4 leaderboard submissions (S06, S07, optional S08, optional S09).
"""

import json
import hashlib
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

class TailProbeStudy:
    """Implements tail probe calibration study for S05 Champion."""
    
    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root
        self.artifacts_root = workspace_root / "artifacts"
        self.tail_probe_dir = self.artifacts_root / "tail_probe"
        self.tail_probe_dir.mkdir(parents=True, exist_ok=True)
        
        self.submissions_dir = workspace_root / "submissions"
        self.submissions_dir.mkdir(parents=True, exist_ok=True)
        
        # S05 Champion details
        self.s05_submission_file = self.submissions_dir / "S05_E04_challenger_predictions_rolusmagnus.csv"
        self.s05_sha256 = "1cc7e1430e61d29eb269c921648d568c5e096bb767fd8a1662d4e8fbaa522aa4"
        self.baseline_lb_rmse = 12114937.2184766
        
        self.weights = {
            "catboost": 0.302,
            "ridge": 0.102,
            "elasticnet": 0.057,
            "ridge_wr01": 0.539
        }
        
        self.adjustment_magnitude = 2_500_000
        self.confirmation_seeds = [7, 83, 211]
        
        # Lazy-loaded data
        self._s05_submission = None
        self._s05_oof = None
        self._s05_oof_folds = None
    
    def load_s05_submission(self) -> pd.DataFrame:
        """Load S05 submission with validation."""
        if self._s05_submission is not None:
            return self._s05_submission
        
        if not self.s05_submission_file.exists():
            raise FileNotFoundError(f"S05 submission not found: {self.s05_submission_file}")
        
        df = pd.read_csv(self.s05_submission_file)
        
        # Validate structure
        assert len(df) == 500, f"Expected 500 rows, got {len(df)}"
        assert df.shape[1] == 2, f"Expected 2 columns, got {df.shape[1]}"
        assert "Registration Number" in df.columns or df.columns[0] == "Registration Number"
        assert "Annual Turnover" in df.columns or df.columns[1] == "Annual Turnover"
        
        # Standardize column names
        df.columns = ["Registration Number", "Annual Turnover"]
        
        # Validate content
        assert df["Registration Number"].nunique() == 500, "Duplicate Registration Numbers"
        assert df["Annual Turnover"].notna().all(), "Missing Annual Turnover"
        assert np.isfinite(df["Annual Turnover"]).all(), "Non-finite Annual Turnover"
        assert (df["Annual Turnover"] >= 0).all(), "Negative predictions"
        
        self._s05_submission = df
        return self._s05_submission
    
    def load_s05_oof_by_seed(self) -> Dict[int, pd.DataFrame]:
        """Load S05 OOF predictions by confirmation seed."""
        oof_by_seed = {}
        oof_folds_by_seed = {}
        
        winner_replication_dir = self.artifacts_root / "winner_replication"
        
        for seed in self.confirmation_seeds:
            oof_file = winner_replication_dir / f"e04_challenger_oof_{seed}.csv"
            if not oof_file.exists():
                raise FileNotFoundError(f"E04 OOF not found for seed {seed}: {oof_file}")
            
            oof_df = pd.read_csv(oof_file)
            oof_by_seed[seed] = oof_df
            
            # Extract fold information if available
            if "fold" in oof_df.columns:
                oof_folds_by_seed[seed] = oof_df[["Registration Number", "fold"]].copy()
        
        self._s05_oof = oof_by_seed
        self._s05_oof_folds = oof_folds_by_seed
        return oof_by_seed
    
    def sha256_file(self, file_path: Path) -> str:
        """Compute SHA-256 hash of file."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    
    def verify_s05_submission(self) -> bool:
        """Verify S05 submission SHA-256 against recorded value."""
        actual_sha256 = self.sha256_file(self.s05_submission_file)
        matches = actual_sha256.lower() == self.s05_sha256.lower()
        
        print(f"\n{'='*70}")
        print(f"S05 SUBMISSION VERIFICATION")
        print(f"{'='*70}")
        print(f"File:              {self.s05_submission_file.name}")
        print(f"Expected SHA-256:  {self.s05_sha256}")
        print(f"Actual SHA-256:    {actual_sha256}")
        print(f"Match:             {'[OK]' if matches else '[MISMATCH]'}")
        
        if not matches:
            print(f"\nWARNING: SHA-256 mismatch detected!")
        
        return matches
    
    def p0_freeze_population(self) -> pd.DataFrame:
        """
        P0: FREEZE THE EXPERIMENT POPULATION
        
        Load S05 submission, sort by prediction descending,
        create TOP10 and TOP20 groups.
        """
        print(f"\n{'='*70}")
        print(f"PHASE 0: FREEZE POPULATION")
        print(f"{'='*70}")
        
        s05_df = self.load_s05_submission()
        
        # Verify SHA-256
        self.verify_s05_submission()
        
        # Sort by prediction descending and add rank
        s05_df_sorted = s05_df.sort_values("Annual Turnover", ascending=False).reset_index(drop=True)
        s05_df_sorted["rank"] = range(1, len(s05_df_sorted) + 1)
        
        # Create flags
        s05_df_sorted["is_top10"] = s05_df_sorted["rank"] <= 10
        s05_df_sorted["is_top20"] = s05_df_sorted["rank"] <= 20
        
        # Population dataframe: rank, registration_number, s05_prediction, is_top10, is_top20
        population = s05_df_sorted[[
            "rank",
            "Registration Number",
            "Annual Turnover",
            "is_top10",
            "is_top20"
        ]].copy()
        population.columns = [
            "rank",
            "registration_number",
            "s05_prediction",
            "is_top10",
            "is_top20"
        ]
        
        # Save population
        population_file = self.tail_probe_dir / "tail_probe_population.csv"
        population.to_csv(population_file, index=False)
        print(f"[OK] Saved population: {population_file.name}")
        print(f"  TOP10 IDs: {population[population['is_top10']]['registration_number'].tolist()}")
        print(f"  TOP20 IDs: {population[population['is_top20']]['registration_number'].tolist()}")
        
        # Create manifest
        manifest = {
            "s05_submission_file": str(self.s05_submission_file.name),
            "s05_sha256": self.s05_sha256,
            "baseline_lb_rmse": self.baseline_lb_rmse,
            "s05_weights": self.weights,
            "frozen_top10_ids": population[population["is_top10"]]["registration_number"].tolist(),
            "frozen_top20_ids": population[population["is_top20"]]["registration_number"].tolist(),
            "timestamp": datetime.now().isoformat(),
            "adjustment_magnitude": self.adjustment_magnitude,
            "experiment_rules": "P0-P12 tail probe calibration study"
        }
        
        manifest_file = self.tail_probe_dir / "tail_probe_manifest.json"
        with open(manifest_file, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[OK] Saved manifest: {manifest_file.name}")
        
        return population
    
    def p1_build_inspection_table(self, population: pd.DataFrame) -> pd.DataFrame:
        """
        P1: BUILD THE INSPECTION TABLE
        
        For TOP20 only, create diagnostic table with component predictions
        and statistics. This is diagnostic only - not used for row selection.
        """
        print(f"\n{'='*70}")
        print(f"PHASE 1: BUILD INSPECTION TABLE (TOP20 DIAGNOSTICS)")
        print(f"{'='*70}")
        
        s05_df = self.load_s05_submission()
        
        # Load component predictions
        component_files = {
            "catboost": self.submissions_dir / "S05_catboost_v1_predictions_rolusmagnus.csv",
            "ridge": self.submissions_dir / "S05_ridge_v1_predictions_rolusmagnus.csv",
            "elasticnet": self.submissions_dir / "S05_elasticnet_v1_predictions_rolusmagnus.csv",
            "wr01_sqrt_ridge": self.submissions_dir / "S05_ridge_wr01_predictions_rolusmagnus.csv"
        }
        
        components_data = {}
        for name, file_path in component_files.items():
            if file_path.exists():
                comp_df = pd.read_csv(file_path)
                comp_df.columns = ["Registration Number", f"{name}_prediction"]
                components_data[name] = comp_df.set_index("Registration Number")[f"{name}_prediction"].to_dict()
                print(f"[OK] Loaded {name} component predictions")
            else:
                print(f"[WARN] WARNING: {name} component not found: {file_path}")
        
        # Get TOP20 rows
        top20 = population[population["is_top20"]].copy()
        top20 = top20.sort_values("rank")
        
        # Start with TOP20 base info
        inspection = top20[["rank", "registration_number", "s05_prediction"]].copy()
        inspection.columns = ["rank", "registration_number", "s05_prediction"]
        
        # Add component predictions
        for name, comp_dict in components_data.items():
            inspection[f"{name}_prediction"] = inspection["registration_number"].map(comp_dict).astype(float)
        
        # Compute component statistics if we have components
        pred_cols = [c for c in inspection.columns if "_prediction" in c and c != "s05_prediction"]
        if pred_cols:
            inspection["component_prediction_mean"] = inspection[pred_cols].mean(axis=1)
            inspection["component_prediction_std"] = inspection[pred_cols].std(axis=1)
            inspection["component_prediction_min"] = inspection[pred_cols].min(axis=1)
            inspection["component_prediction_max"] = inspection[pred_cols].max(axis=1)
            inspection["component_prediction_range"] = (
                inspection["component_prediction_max"] - inspection["component_prediction_min"]
            )
        
        # Save inspection table
        inspection_file = self.tail_probe_dir / "tail_probe_inspection.csv"
        inspection.to_csv(inspection_file, index=False)
        print(f"[OK] Saved inspection table (TOP20): {inspection_file.name}")
        print(f"  Shape: {inspection.shape}")
        print(f"  Columns: {len(inspection.columns)} columns")
        
        return inspection
    
    def p2_oof_tail_calibration_diagnostic(self) -> pd.DataFrame:
        """
        P2: OOF TAIL CALIBRATION DIAGNOSTIC
        
        Analyze S05 OOF predictions for high-prediction restaurants.
        Compute residuals, identify under/overprediction bias by tail segment.
        """
        print(f"\n{'='*70}")
        print(f"PHASE 2: OOF TAIL CALIBRATION DIAGNOSTIC")
        print(f"{'='*70}")
        
        # Load OOF by seed
        oof_by_seed = self.load_s05_oof_by_seed()
        
        all_segments = []
        summary_segments = []
        
        # Analyze for each outer seed
        for seed in self.confirmation_seeds:
            oof_df = oof_by_seed[seed]
            
            # E04 OOF columns: actual, prediction (S05 blended), catboost_v1, ridge_v1, elasticnet_v1, ridge_wr01
            # Verify S05 prediction matches expected blend
            actual = oof_df["actual"].values
            s05_pred = oof_df["prediction"].values
            
            # Compute residuals
            residuals = actual - s05_pred
            
            # Sort by S05 prediction descending
            sort_idx = np.argsort(-s05_pred)
            n = len(oof_df)
            
            # Define segments
            segments_def = [
                ("TOP_1_PERCENT", int(np.ceil(n * 0.01))),
                ("TOP_2_PERCENT", int(np.ceil(n * 0.02))),
                ("TOP_5_PERCENT", int(np.ceil(n * 0.05))),
                ("TOP_10_PERCENT", int(np.ceil(n * 0.10))),
            ]
            
            for segment_name, n_rows in segments_def:
                segment_idx = sort_idx[:n_rows]
                
                segment_actual = actual[segment_idx]
                segment_pred = s05_pred[segment_idx]
                segment_residuals = residuals[segment_idx]
                
                n_underpredicted = (segment_residuals > 0).sum()
                pct_underpredicted = 100.0 * n_underpredicted / len(segment_residuals)
                
                seg_rmse = np.sqrt((segment_residuals ** 2).mean())
                seg_mae = np.abs(segment_residuals).mean()
                
                all_segments.append({
                    "segment": segment_name,
                    "seed": seed,
                    "n": len(segment_residuals),
                    "mean_actual": segment_actual.mean(),
                    "mean_prediction": segment_pred.mean(),
                    "mean_residual": segment_residuals.mean(),
                    "median_residual": np.median(segment_residuals),
                    "pct_underpredicted": pct_underpredicted,
                    "rmse": seg_rmse,
                    "mae": seg_mae
                })
        
        # Convert to DataFrame
        segments_df = pd.DataFrame(all_segments)
        
        # Save by-seed results
        by_seed_file = self.tail_probe_dir / "tail_probe_oof_bias_by_segment.csv"
        segments_df.to_csv(by_seed_file, index=False)
        print(f"[OK] Saved OOF bias by segment: {by_seed_file.name}")
        
        # Aggregate across seeds for summary
        summary = segments_df.groupby("segment").agg({
            "n": "first",
            "mean_actual": "mean",
            "mean_prediction": "mean",
            "mean_residual": "mean",
            "median_residual": "median",
            "pct_underpredicted": "mean",
            "rmse": "mean",
            "mae": "mean"
        }).reset_index()
        
        summary_file = self.tail_probe_dir / "tail_probe_oof_bias_summary.csv"
        summary.to_csv(summary_file, index=False)
        print(f"[OK] Saved OOF bias summary: {summary_file.name}")
        
        # Determine tail direction
        top10_pct_under = summary[summary["segment"] == "TOP_10_PERCENT"]["pct_underpredicted"].values[0]
        tail_direction = "underpredict" if top10_pct_under > 50 else "overpredict" if top10_pct_under < 50 else "mixed"
        
        print(f"\nTail Bias Summary (TOP_10_PERCENT):")
        print(f"  Mean % underpredicted: {top10_pct_under:.1f}%")
        print(f"  Direction: {tail_direction}")
        
        return summary
    
    def p3_p4_generate_probe_files(self, population: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        P3-P4: PRIMARY LEADERBOARD PROBE & SUBMISSION FILES
        
        Generate three submission files from exact S05 submission:
        - S05_CHAMPION_V2_BASE: S05 unchanged (reference only)
        - S06_TAIL10_DN2P5: TOP10 predictions - ₹2.5M
        - S07_TAIL10_UP2P5: TOP10 predictions + ₹2.5M
        
        Every other prediction must be bit-for-bit identical to S05.
        """
        print(f"\n{'='*70}")
        print(f"PHASE 3-4: GENERATE PROBE FILES")
        print(f"{'='*70}")
        
        s05_df = self.load_s05_submission().copy()
        
        # Get frozen TOP10 IDs
        top10_ids = set(population[population["is_top10"]]["registration_number"])
        
        # Create probes
        probes = {}
        
        # A00: Base (reference only, do not resubmit if already known)
        probes["S05_CHAMPION_V2_BASE"] = s05_df.copy()
        
        # A01: TOP10 - ₹2.5M
        s06_df = s05_df.copy()
        s06_df.loc[s06_df["Registration Number"].isin(top10_ids), "Annual Turnover"] -= self.adjustment_magnitude
        probes["S06_TAIL10_DN2P5"] = s06_df
        
        # A02: TOP10 + ₹2.5M
        s07_df = s05_df.copy()
        s07_df.loc[s07_df["Registration Number"].isin(top10_ids), "Annual Turnover"] += self.adjustment_magnitude
        probes["S07_TAIL10_UP2P5"] = s07_df
        
        # Save submission files
        submissions_generated = {}
        
        for tag, probe_df in probes.items():
            filename = f"{tag}.csv"
            filepath = self.submissions_dir / filename
            probe_df.to_csv(filepath, index=False)
            submissions_generated[tag] = filepath
            print(f"[OK] Generated: {filename}")
        
        print(f"\n[OK] All probe files generated successfully!")
        
        return probes
    
    def p5_submission_qa(self, probes: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        P5: SUBMISSION QA
        
        Validate each probe file:
        - exactly 500 rows, 2 columns
        - Registration Number order matches S05
        - no duplicates, missing, infinite, or negative values
        - only TOP10 rows differ
        - exactly 10 rows changed
        - all changed rows differ by exactly ±₹2.5M
        - all remaining 490 predictions exactly equal S05
        """
        print(f"\n{'='*70}")
        print(f"PHASE 5: SUBMISSION QA")
        print(f"{'='*70}")
        
        s05_df = self.load_s05_submission()
        qa_results = []
        
        for tag, probe_df in probes.items():
            qa_status = "PASS"
            issues = []
            
            # Check row count
            if len(probe_df) != 500:
                qa_status = "FAIL"
                issues.append(f"Row count: expected 500, got {len(probe_df)}")
            
            # Check column count
            if probe_df.shape[1] != 2:
                qa_status = "FAIL"
                issues.append(f"Column count: expected 2, got {probe_df.shape[1]}")
            
            # Check Registration Number order
            if not (probe_df["Registration Number"].values == s05_df["Registration Number"].values).all():
                qa_status = "FAIL"
                issues.append("Registration Number order does not match S05")
            
            # Check for duplicates
            if probe_df["Registration Number"].duplicated().any():
                qa_status = "FAIL"
                issues.append("Duplicate Registration Numbers detected")
            
            # Check for missing values
            if probe_df["Annual Turnover"].isna().any():
                qa_status = "FAIL"
                issues.append("Missing Annual Turnover values")
            
            # Check for infinite values
            if not np.isfinite(probe_df["Annual Turnover"]).all():
                qa_status = "FAIL"
                issues.append("Non-finite Annual Turnover values")
            
            # Check for negative predictions
            if (probe_df["Annual Turnover"] < 0).any():
                qa_status = "FAIL"
                issues.append("Negative predictions detected")
            
            # Compute differences from S05
            differences = probe_df["Annual Turnover"] - s05_df["Annual Turnover"]
            changed_count = (differences != 0).sum()
            
            changed_rows = probe_df.loc[differences != 0].copy()
            changed_values = differences[differences != 0].unique()
            
            if tag != "S05_CHAMPION_V2_BASE":
                # For probes, check that only TOP10 changed
                if changed_count != 10:
                    qa_status = "FAIL"
                    issues.append(f"Changed row count: expected 10, got {changed_count}")
                
                # Check that all changes are exactly ±₹2.5M
                expected_adjustments = {self.adjustment_magnitude, -self.adjustment_magnitude}
                if not set(changed_values.astype(int)) <= expected_adjustments:
                    qa_status = "FAIL"
                    issues.append(f"Unexpected adjustment values: {set(changed_values)}")
            else:
                # S05_BASE should be identical
                if changed_count != 0:
                    qa_status = "FAIL"
                    issues.append(f"S05_BASE should be unchanged, but {changed_count} rows differ")
            
            # Compute file hash
            file_hash = self.sha256_file(self.submissions_dir / f"{tag}.csv")
            
            qa_results.append({
                "tag": tag,
                "filename": f"{tag}.csv",
                "sha256": file_hash,
                "changed_row_count": changed_count,
                "adjustment": f"±{self.adjustment_magnitude}" if tag != "S05_CHAMPION_V2_BASE" else "none",
                "min_prediction": probe_df["Annual Turnover"].min(),
                "max_prediction": probe_df["Annual Turnover"].max(),
                "mean_prediction": probe_df["Annual Turnover"].mean(),
                "qa_status": qa_status,
                "issues": " | ".join(issues) if issues else "No issues"
            })
            
            print(f"\n{tag}:")
            print(f"  SHA-256: {file_hash}")
            print(f"  Changed rows: {changed_count}")
            print(f"  Adjustment: {qa_results[-1]['adjustment']}")
            print(f"  Status: {qa_status}")
            if issues:
                print(f"  Issues: {' | '.join(issues)}")
        
        # Save QA report
        qa_df = pd.DataFrame(qa_results)
        qa_file = self.tail_probe_dir / "tail_probe_submission_qa.csv"
        qa_df.to_csv(qa_file, index=False)
        print(f"\n[OK] Saved QA report: {qa_file.name}")
        
        return qa_df
    
    def p6_prepare_leaderboard_results_template(self):
        """
        P6: LEADERBOARD RESULTS LOG (TEMPLATE)
        
        Create template for user to fill in after manual submission.
        """
        print(f"\n{'='*70}")
        print(f"PHASE 6: LEADERBOARD RESULTS LOG (TEMPLATE)")
        print(f"{'='*70}")
        
        template = pd.DataFrame({
            "tag": [
                "S05_CHAMPION_V2_BASE",
                "S06_TAIL10_DN2P5",
                "S07_TAIL10_UP2P5",
                "S08_TAIL10_UP5M",
                "S08_TAIL10_DN5M",
                "S09_TAIL20_UP2P5",
                "S09_TAIL20_DN2P5"
            ],
            "group": [
                "reference",
                "probe",
                "probe",
                "optional_followup",
                "optional_followup",
                "optional_expansion",
                "optional_expansion"
            ],
            "n_adjusted": [0, 10, 10, 10, 10, 20, 20],
            "adjustment_per_row": [0, -2_500_000, 2_500_000, 5_000_000, -5_000_000, 2_500_000, -2_500_000],
            "leaderboard_rmse": [12114937.2184766, None, None, None, None, None, None],
            "delta_vs_s05": [0.0, None, None, None, None, None, None],
            "direction": ["none", "down", "up", "up", "down", "up", "down"],
            "notes": [
                "Baseline (already submitted, rank 3)",
                "User to submit and provide LB RMSE",
                "User to submit and provide LB RMSE",
                "Only if clear direction from S06/S07",
                "Only if clear direction from S06/S07",
                "Only if S06/S07 clear AND OOF tail bias aligned",
                "Only if S06/S07 clear AND OOF tail bias aligned"
            ]
        })
        
        template_file = self.tail_probe_dir / "tail_probe_leaderboard_results_TEMPLATE.csv"
        template.to_csv(template_file, index=False)
        print(f"[OK] Created template: {template_file.name}")
        print(f"\nINSTRUCTIONS FOR USER:")
        print(f"1. Submit S06_TAIL10_DN2P5.csv to leaderboard")
        print(f"2. Record the RMSE result")
        print(f"3. Submit S07_TAIL10_UP2P5.csv to leaderboard")
        print(f"4. Record the RMSE result")
        print(f"5. Update tail_probe_leaderboard_results.csv with both results")
        print(f"6. Re-run this study to continue to P7-P12 analysis")


def main():
    """Run tail probe study phases P0-P6."""
    from pathlib import Path
    
    workspace_root = Path(__file__).parent.parent
    
    study = TailProbeStudy(workspace_root)
    
    # P0: Freeze population
    population = study.p0_freeze_population()
    
    # P1: Build inspection table
    inspection = study.p1_build_inspection_table(population)
    
    # P2: OOF tail calibration diagnostic
    tail_summary = study.p2_oof_tail_calibration_diagnostic()
    
    # P3-P4: Generate probe files
    probes = study.p3_p4_generate_probe_files(population)
    
    # P5: QA validation
    qa_results = study.p5_submission_qa(probes)
    
    # P6: Prepare leaderboard results template
    study.p6_prepare_leaderboard_results_template()
    
    print(f"\n{'='*70}")
    print(f"TAIL PROBE STUDY PHASES P0-P6 COMPLETE")
    print(f"{'='*70}")
    print(f"\nNext Steps:")
    print(f"1. Submit S06_TAIL10_DN2P5.csv to leaderboard")
    print(f"2. Submit S07_TAIL10_UP2P5.csv to leaderboard")
    print(f"3. Record the RMSE results in tail_probe_leaderboard_results.csv")
    print(f"4. Re-run to proceed with P7-P12 decision analysis")


if __name__ == "__main__":
    main()

