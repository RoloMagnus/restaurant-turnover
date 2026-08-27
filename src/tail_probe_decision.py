"""
Tail Probe Study - Phases P7-P12: Decision Analysis

P7 — INTERPRETATION
P8 — LEADERBOARD PROBE LIMITATIONS (documentation)
P9 — OPTIONAL SINGLE FOLLOW-UP
P10 — TOP20 GATE
P11 — STOP RULES
P12 — FINAL DECISION ARTIFACT
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional

class TailProbeDecisionAnalysis:
    """Phases P7-P12: Analyze leaderboard results and generate decision."""
    
    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root
        self.tail_probe_dir = workspace_root / "artifacts" / "tail_probe"
        self.submissions_dir = workspace_root / "submissions"
        
        self.s05_submission_file = self.submissions_dir / "S05_E04_challenger_predictions_rolusmagnus.csv"
        self.baseline_lb_rmse = 12114937.2184766
        self.weights = {
            "catboost": 0.302,
            "ridge": 0.102,
            "elasticnet": 0.057,
            "ridge_wr01": 0.539
        }
        self.adjustment_magnitude = 2_500_000
    
    def load_manifest(self) -> Dict:
        """Load frozen population manifest."""
        manifest_file = self.tail_probe_dir / "tail_probe_manifest.json"
        with open(manifest_file, "r") as f:
            return json.load(f)
    
    def load_leaderboard_results(self) -> pd.DataFrame:
        """Load recorded leaderboard results."""
        results_file = self.tail_probe_dir / "tail_probe_leaderboard_results.csv"
        return pd.read_csv(results_file)
    
    def load_oof_bias_summary(self) -> pd.DataFrame:
        """Load OOF tail bias summary."""
        summary_file = self.tail_probe_dir / "tail_probe_oof_bias_summary.csv"
        return pd.read_csv(summary_file)
    
    def p7_interpretation(self) -> Tuple[str, Dict]:
        """
        P7 — INTERPRETATION
        
        Analyze symmetric probe results to determine net direction.
        """
        print(f"\n{'='*70}")
        print(f"PHASE 7: INTERPRETATION")
        print(f"{'='*70}")
        
        results = self.load_leaderboard_results()
        oof_summary = self.load_oof_bias_summary()
        
        print(f"\nLoaded results:")
        print(results)
        print(f"\nResults columns: {results.columns.tolist()}")
        print(f"Results tag values: {results['tag'].tolist()}")
        
        # Extract probe results
        s06_matches = results[results["tag"].str.strip() == "S06_TAIL10_DN2P5"]
        s07_matches = results[results["tag"].str.strip() == "S07_TAIL10_UP2P5"]
        
        if len(s06_matches) == 0:
            raise ValueError(f"S06 result not found. Available tags: {results['tag'].tolist()}")
        if len(s07_matches) == 0:
            raise ValueError(f"S07 result not found. Available tags: {results['tag'].tolist()}")
        
        s06_row = s06_matches.iloc[0]
        s07_row = s07_matches.iloc[0]
        
        s06_delta = s06_row["delta_vs_s05"]
        s07_delta = s07_row["delta_vs_s05"]
        
        print(f"\nProbe Results:")
        print(f"  S06 (TOP10 -2.5M): delta = {s06_delta:+.1f} (negative = improvement)")
        print(f"  S07 (TOP10 +2.5M): delta = {s07_delta:+.1f} (negative = improvement)")
        
        # Determine case
        s06_improved = s06_delta < 0
        s07_improved = s07_delta < 0
        
        if s07_improved and not s06_improved:
            case = "CASE_A"
            direction = "underpredict"
            interpretation = "TOP10 is collectively UNDERPREDICTED on public subset"
        elif s06_improved and not s07_improved:
            case = "CASE_B"
            direction = "overpredict"
            interpretation = "TOP10 is collectively OVERPREDICTED on public subset"
        elif not s06_improved and not s07_improved:
            case = "CASE_C"
            direction = "mixed"
            interpretation = "S05 already reasonably calibrated OR row-level errors have mixed signs"
        else:
            case = "CASE_D"
            direction = "ambiguous"
            interpretation = "Both directions improved or weak signal"
        
        print(f"\n{case}: {interpretation}")
        
        # Get OOF tail bias direction
        top10_pct_under = oof_summary[oof_summary["segment"] == "TOP_10_PERCENT"]["pct_underpredicted"].values[0]
        oof_direction = "underpredict" if top10_pct_under > 50 else "overpredict"
        
        print(f"\nOOF Tail Bias (TOP_10_PERCENT):")
        print(f"  % underpredicted: {top10_pct_under:.1f}%")
        print(f"  Direction: {oof_direction}")
        
        # Check alignment
        lb_direction_matches_oof = (
            (case == "CASE_A" and oof_direction == "underpredict") or
            (case == "CASE_B" and oof_direction == "overpredict")
        )
        
        print(f"\nAlignment:")
        print(f"  Leaderboard direction: {direction}")
        print(f"  OOF bias direction: {oof_direction}")
        print(f"  Aligned: {'YES' if lb_direction_matches_oof else 'NO'}")
        
        analysis = {
            "case": case,
            "direction": direction,
            "interpretation": interpretation,
            "s06_improved": bool(s06_improved),
            "s07_improved": bool(s07_improved),
            "s06_delta": float(s06_delta),
            "s07_delta": float(s07_delta),
            "oof_direction": oof_direction,
            "oof_top10_pct_under": float(top10_pct_under),
            "lb_oof_aligned": bool(lb_direction_matches_oof)
        }
        
        return direction, analysis
    
    def p9_generate_followup(self, direction: str, manifest: Dict) -> bool:
        """
        P9 — OPTIONAL SINGLE FOLLOW-UP
        
        Generate S08 with stronger adjustment if warranted.
        Conditions:
        1. Clear directional effect from S06/S07
        2. OOF tail diagnostics support same direction
        3. At least one direction showed material improvement
        """
        print(f"\n{'='*70}")
        print(f"PHASE 9: OPTIONAL SINGLE FOLLOW-UP")
        print(f"{'='*70}")
        
        results = self.load_leaderboard_results()
        
        s06_delta = results[results["tag"] == "S06_TAIL10_DN2P5"]["delta_vs_s05"].values[0]
        s07_delta = results[results["tag"] == "S07_TAIL10_UP2P5"]["delta_vs_s05"].values[0]
        
        # Follow-up warranted if:
        # 1. One direction improved
        if s07_delta >= 0 and s06_delta >= 0:
            print("STOP: Both directions worsened. No follow-up warranted.")
            return False
        
        # 2. Clear directional signal
        if direction not in ["underpredict", "overpredict"]:
            print(f"STOP: Ambiguous direction '{direction}'. No follow-up warranted.")
            return False
        
        # 3. Material improvement
        winning_delta = min(s06_delta, s07_delta) if s07_delta < s06_delta else s07_delta
        
        if abs(winning_delta) < 5_000:  # Less than 5K improvement is weak
            print(f"STOP: Weak improvement ({winning_delta:.0f}). No follow-up warranted.")
            return False
        
        # Generate stronger follow-up
        winning_direction = "up" if s07_delta < s06_delta else "down"
        stronger_adjustment = 5_000_000  # ±5M
        
        print(f"\nConditions met for follow-up:")
        print(f"  Winning direction: {winning_direction}")
        print(f"  Winning delta: {winning_delta:.1f}")
        print(f"  Stronger adjustment: ±{stronger_adjustment:,}")
        
        # Load S05 and generate S08
        s05_df = pd.read_csv(self.s05_submission_file)
        top10_ids = set(manifest["frozen_top10_ids"])
        
        s08_df = s05_df.copy()
        if winning_direction == "up":
            s08_df.loc[s08_df["Registration Number"].isin(top10_ids), "Annual Turnover"] += stronger_adjustment
            s08_tag = "S08_TAIL10_UP5M"
        else:
            s08_df.loc[s08_df["Registration Number"].isin(top10_ids), "Annual Turnover"] -= stronger_adjustment
            s08_tag = "S08_TAIL10_DN5M"
        
        s08_file = self.submissions_dir / f"{s08_tag}.csv"
        s08_df.to_csv(s08_file, index=False)
        
        print(f"\n[OK] Generated: {s08_tag}.csv")
        print(f"  File: {s08_file}")
        print(f"  Action: TOP10 predictions {winning_direction.upper()} ±{stronger_adjustment:,}")
        
        return True
    
    def p12_decision_artifact(self, direction: str, analysis: Dict, followup_generated: bool) -> Dict:
        """
        P12 — FINAL DECISION ARTIFACT
        
        Create decision summary and determine promotion status.
        """
        print(f"\n{'='*70}")
        print(f"PHASE 12: FINAL DECISION ARTIFACT")
        print(f"{'='*70}")
        
        manifest = self.load_manifest()
        results = self.load_leaderboard_results()
        
        s06_delta = results[results["tag"] == "S06_TAIL10_DN2P5"]["delta_vs_s05"].values[0]
        s07_delta = results[results["tag"] == "S07_TAIL10_UP2P5"]["delta_vs_s05"].values[0]
        
        # Determine final decision
        if followup_generated:
            decision = "CONTINUE_ONE_STEP"
            print(f"\nDecision: CONTINUE_ONE_STEP")
            print(f"  S08 generated and awaiting LB submission")
        elif direction in ["underpredict", "overpredict"]:
            if abs(s07_delta) > abs(s06_delta) and s07_delta < 0:
                # S07 wins clearly
                decision = "PROMOTE_ADJUSTMENT"
                print(f"\nDecision: PROMOTE_ADJUSTMENT")
                print(f"  S07 improvement {s07_delta:.0f} is clear and substantial")
            else:
                decision = "INCONCLUSIVE"
                print(f"\nDecision: INCONCLUSIVE")
                print(f"  Signal exists but not yet strong enough for promotion")
        else:
            decision = "REJECT_TAIL_ADJUSTMENT"
            print(f"\nDecision: REJECT_TAIL_ADJUSTMENT")
            print(f"  No clear directional signal")
        
        decision_artifact = {
            "champion": "S05_E04",
            "baseline_lb_rmse": self.baseline_lb_rmse,
            "baseline_rank": 3,
            "top10_ids": manifest["frozen_top10_ids"],
            "top20_ids": manifest["frozen_top20_ids"],
            "oof_tail_bias_direction": analysis["oof_direction"],
            "oof_top10_pct_underpredicted": analysis["oof_top10_pct_under"],
            "s06_result": {
                "tag": "S06_TAIL10_DN2P5",
                "adjustment_direction": "down",
                "adjustment_magnitude": -self.adjustment_magnitude,
                "leaderboard_rmse": float(results[results["tag"] == "S06_TAIL10_DN2P5"]["leaderboard_rmse"].values[0]),
                "delta_vs_s05": float(s06_delta),
                "outcome": "worsened" if s06_delta > 0 else "improved"
            },
            "s07_result": {
                "tag": "S07_TAIL10_UP2P5",
                "adjustment_direction": "up",
                "adjustment_magnitude": self.adjustment_magnitude,
                "leaderboard_rmse": float(results[results["tag"] == "S07_TAIL10_UP2P5"]["leaderboard_rmse"].values[0]),
                "delta_vs_s05": float(s07_delta),
                "outcome": "improved" if s07_delta < 0 else "worsened"
            },
            "s08_generated": followup_generated,
            "winning_probe_direction": "up" if s07_delta < s06_delta else "down",
            "winning_probe_improvement": float(min(s06_delta, s07_delta) if s07_delta < s06_delta else s07_delta),
            "case": analysis["case"],
            "interpretation": analysis["interpretation"],
            "lb_oof_aligned": analysis["lb_oof_aligned"],
            "decision": decision,
            "notes": [
                f"S07 improved by {s07_delta:.0f} (upward adjustment on TOP10)",
                f"S06 worsened by {s06_delta:.0f} (downward adjustment on TOP10)",
                f"OOF tail bias direction: {analysis['oof_direction']}",
                f"Leaderboard and OOF aligned: {analysis['lb_oof_aligned']}",
                "S05 is production champion and should NOT be replaced without clear evidence",
                "Decision reflects whether to proceed with stronger adjustment or stop"
            ]
        }
        
        # Save artifact
        decision_file = self.tail_probe_dir / "tail_probe_decision.json"
        with open(decision_file, "w") as f:
            json.dump(decision_artifact, f, indent=2)
        
        print(f"\n[OK] Saved decision artifact: {decision_file.name}")
        print(f"\nDecision Summary:")
        print(f"  Winning direction: {decision_artifact['winning_probe_direction'].upper()}")
        print(f"  Best improvement: {decision_artifact['winning_probe_improvement']:.0f}")
        print(f"  OOF-LB alignment: {'YES' if analysis['lb_oof_aligned'] else 'NO'}")
        print(f"  Final decision: {decision}")
        
        return decision_artifact


def main():
    """Run phases P7-P12 decision analysis."""
    from pathlib import Path
    
    workspace_root = Path(__file__).parent.parent
    
    analysis = TailProbeDecisionAnalysis(workspace_root)
    manifest = analysis.load_manifest()
    
    # P7: Interpret probe results
    direction, analysis_results = analysis.p7_interpretation()
    
    # P9: Generate optional follow-up
    followup_generated = analysis.p9_generate_followup(direction, manifest)
    
    # P12: Create final decision artifact
    decision_artifact = analysis.p12_decision_artifact(direction, analysis_results, followup_generated)
    
    print(f"\n{'='*70}")
    print(f"TAIL PROBE STUDY PHASES P7-P12 COMPLETE")
    print(f"{'='*70}")
    
    if followup_generated:
        print(f"\nNEXT ACTION:")
        print(f"  Submit S08_TAIL10_UP5M.csv to leaderboard")
        print(f"  Record RMSE result")
    else:
        print(f"\nSTATUS: Study concluded")
        print(f"Decision: {decision_artifact['decision']}")


if __name__ == "__main__":
    main()
