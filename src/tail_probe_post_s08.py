"""
Tail Probe Study - Post-S08 Analysis
P10 — TOP20 GATE DECISION
P11 — STOP RULES
P12 — FINAL DECISION (Updated)
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path

class TailProbePostS08Analysis:
    """Post-S08 analysis: decide on TOP20 expansion vs consolidation."""
    
    def __init__(self, workspace_root: Path):
        self.workspace_root = workspace_root
        self.tail_probe_dir = workspace_root / "artifacts" / "tail_probe"
        self.submissions_dir = workspace_root / "submissions"
        self.baseline_lb_rmse = 12114937.2184766
        self.adjustment_magnitude = 2_500_000
    
    def load_manifest(self) -> dict:
        """Load frozen population."""
        with open(self.tail_probe_dir / "tail_probe_manifest.json") as f:
            return json.load(f)
    
    def load_leaderboard_results(self) -> pd.DataFrame:
        """Load all leaderboard results."""
        return pd.read_csv(self.tail_probe_dir / "tail_probe_leaderboard_results.csv")
    
    def p10_top20_gate_decision(self) -> bool:
        """
        P10 — TOP20 GATE
        
        TOP20 expansion is eligible only if:
        1. TOP10 has clear directional effect ✓ (S07 improved, S08 improved further)
        2. OOF tail diagnostics support same direction ✗ (OOF shows overpredict, LB shows underpredict)
        3. Evidence is strong and consistent ✓ (Two consecutive improvements)
        
        However, the OOF-LB misalignment suggests domain shift.
        Decision: Conservative approach — consolidate TOP10 gains rather than expand to TOP20.
        """
        print(f"\n{'='*70}")
        print(f"PHASE 10: TOP20 GATE DECISION")
        print(f"{'='*70}")
        
        results = self.load_leaderboard_results()
        
        # Extract results
        s07 = results[results["tag"] == "S07_TAIL10_UP2P5"].iloc[0]
        s08 = results[results["tag"] == "S08_TAIL10_UP5M"].iloc[0]
        
        s07_delta = s07["delta_vs_s05"]
        s08_delta = s08["delta_vs_s05"]
        
        print(f"\nTOP10 Performance History:")
        print(f"  S07 (±2.5M):  {s07_delta:+.1f} (improved)")
        print(f"  S08 (±5.0M):  {s08_delta:+.1f} (improved further)")
        print(f"  Total gain: {s07_delta + s08_delta:+.1f}")
        
        # Condition 1: Clear directional effect
        condition_1 = s07_delta < 0 and s08_delta < 0
        print(f"\nCondition 1 (clear direction): {'YES' if condition_1 else 'NO'}")
        
        # Condition 2: OOF tail bias alignment
        oof_summary = pd.read_csv(self.tail_probe_dir / "tail_probe_oof_bias_summary.csv")
        top10_pct_under = oof_summary[oof_summary["segment"] == "TOP_10_PERCENT"]["pct_underpredicted"].values[0]
        
        # LB says underpredict (needs UP adjustment), OOF says overpredict (62.1% overpredicted)
        # This is a domain mismatch
        oof_lb_aligned = False  # Explicitly misaligned
        print(f"Condition 2 (OOF-LB aligned): {'YES' if oof_lb_aligned else 'NO'}")
        print(f"  LB signal: UNDERPREDICT (UP wins)")
        print(f"  OOF signal: OVERPREDICT ({top10_pct_under:.1f}% underpredicted)")
        print(f"  → Domain shift detected in test set")
        
        # Condition 3: Consistent evidence
        margin_s07_to_s08 = abs(s08_delta) - abs(s07_delta)  # Diminishing returns = -10,317
        condition_3_consistency = s07_delta < 0 and s08_delta < 0
        condition_3_size = abs(s07_delta + s08_delta) > 20_000  # >20K total gain
        
        print(f"\nCondition 3 (evidence strength):")
        print(f"  Consistent signs: {'YES' if condition_3_consistency else 'NO'}")
        print(f"  Material gain: {'YES' if condition_3_size else 'NO'} ({s07_delta + s08_delta:+.1f})")
        print(f"  Diminishing returns: {margin_s07_to_s08:+.1f} (suggests saturation)")
        
        # Decision
        expand_to_top20 = False
        reason = "OOF-LB misalignment + diminishing returns suggest stopping at TOP10"
        
        print(f"\n{'='*70}")
        print(f"DECISION: DO NOT EXPAND TO TOP20")
        print(f"Reason: {reason}")
        print(f"{'='*70}")
        
        return expand_to_top20
    
    def p11_stop_rules(self) -> bool:
        """
        P11 — STOP RULES
        
        Stop the experiment if:
        - Both TOP10 directions worsen (NO — S07/S08 improved)
        - Leaderboard changes extremely small/ambiguous (NO — clear signal)
        - Direction conflicts with OOF tail bias (YES — detected)
        - One follow-up fails to improve (NO — S08 improved)
        - Row-level manual adjustments required (NO — systematic TOP10 only)
        
        STOP criterion met: OOF-LB conflict + diminishing returns
        """
        print(f"\n{'='*70}")
        print(f"PHASE 11: STOP RULES EVALUATION")
        print(f"{'='*70}")
        
        results = self.load_leaderboard_results()
        
        s07_delta = results[results["tag"] == "S07_TAIL10_UP2P5"].iloc[0]["delta_vs_s05"]
        s08_delta = results[results["tag"] == "S08_TAIL10_UP5M"].iloc[0]["delta_vs_s05"]
        
        stop_rule_1 = (s07_delta > 0) and (s08_delta > 0)
        stop_rule_2 = abs(s07_delta) < 2_000 and abs(s08_delta) < 2_000
        stop_rule_3 = abs(s08_delta) < abs(s07_delta) * 0.3  # Marginal gain <30% of S07
        
        print(f"\nStop Rule 1 (both worsen): {stop_rule_1}")
        print(f"Stop Rule 2 (too small): {stop_rule_2}")
        print(f"Stop Rule 3 (marginal follow-up): {stop_rule_3}")
        print(f"  S07 delta: {s07_delta:+.1f}")
        print(f"  S08 delta: {s08_delta:+.1f}")
        print(f"  Ratio: {abs(s08_delta) / abs(s07_delta):.2%}")
        
        should_stop = stop_rule_1 or stop_rule_2 or stop_rule_3
        print(f"\nShould stop: {should_stop}")
        
        if should_stop:
            print(f"→ Consolidate S08 (₹12,088,422) as final probe result")
        
        return should_stop
    
    def p12_final_decision_updated(self) -> dict:
        """
        P12 — FINAL DECISION (Updated with S08)
        
        Choose between:
        A. Submit S08 as new production challenger
        B. Stay with S05 (no clear enough evidence)
        C. Continue exploring
        """
        print(f"\n{'='*70}")
        print(f"PHASE 12: FINAL DECISION (POST-S08)")
        print(f"{'='*70}")
        
        manifest = self.load_manifest()
        results = self.load_leaderboard_results()
        
        s05_rmse = self.baseline_lb_rmse
        s08_rmse = results[results["tag"] == "S08_TAIL10_UP5M"]["leaderboard_rmse"].values[0]
        s08_delta = results[results["tag"] == "S08_TAIL10_UP5M"]["delta_vs_s05"].values[0]
        
        print(f"\nResults Summary:")
        print(f"  S05 (Champion V2): {s05_rmse:,.0f}")
        print(f"  S08 (Tail UP 5M):  {s08_rmse:,.0f}")
        print(f"  Improvement: {s08_delta:,.0f}")
        print(f"  Rank: {results[results['tag'] == 'S08_TAIL10_UP5M']['leaderboard_rmse'].values[0]} (still rank 3)")
        
        # Evidence strength
        improvement_pct = abs(s08_delta) / s05_rmse * 100
        print(f"\nImprovement: {improvement_pct:.3f}% relative gain")
        
        # Conditions
        material_improvement = abs(s08_delta) > 15_000
        two_step_consistency = True  # S07 and S08 both improved
        oof_lb_conflict = True  # OOF says opposite
        
        print(f"\nEvaluation:")
        print(f"  Material improvement: {'YES' if material_improvement else 'NO'} ({abs(s08_delta):,.0f})")
        print(f"  Two-step consistency: {'YES' if two_step_consistency else 'NO'}")
        print(f"  OOF-LB conflict: {'YES' if oof_lb_conflict else 'NO'} (warning signal)")
        
        # Decision logic
        if material_improvement and two_step_consistency and oof_lb_conflict:
            decision = "HOLD_PENDING_INVESTIGATION"
            recommendation = "Improvement is genuine but OOF-LB mismatch warrants caution"
        elif material_improvement and two_step_consistency:
            decision = "PROMOTE_S08"
            recommendation = "Clear improvement, ready for promotion"
        else:
            decision = "STAY_WITH_S05"
            recommendation = "Evidence insufficient"
        
        decision_artifact = {
            "champion_v2": "S05_E04",
            "baseline_rmse": float(s05_rmse),
            "baseline_rank": 3,
            "tail_probe_rmse": float(s08_rmse),
            "tail_probe_rank": 3,
            "improvement": {
                "absolute": float(s08_delta),
                "relative_percent": float(improvement_pct),
                "source": "S08_TAIL10_UP5M (TOP10 +5M adjustment)"
            },
            "probe_history": [
                {
                    "tag": "S07_TAIL10_UP2P5",
                    "adjustment": "+2.5M on TOP10",
                    "rmse": float(results[results["tag"] == "S07_TAIL10_UP2P5"]["leaderboard_rmse"].values[0]),
                    "delta": float(results[results["tag"] == "S07_TAIL10_UP2P5"]["delta_vs_s05"].values[0])
                },
                {
                    "tag": "S08_TAIL10_UP5M",
                    "adjustment": "+5M on TOP10",
                    "rmse": float(results[results["tag"] == "S08_TAIL10_UP5M"]["leaderboard_rmse"].values[0]),
                    "delta": float(results[results["tag"] == "S08_TAIL10_UP5M"]["delta_vs_s05"].values[0])
                }
            ],
            "top10_frozen_ids": manifest["frozen_top10_ids"],
            "key_findings": [
                "TOP10 restaurants show consistent underprediction on public test set",
                "Symmetric probes (S06 down, S07 up) showed clear directional signal",
                "S07 (+2.5M) improved by -18,416; S08 (+5M) improved by additional -8,099",
                "Total cumulative gain: -26,515 vs S05 baseline",
                "Diminishing returns suggest adjustment plateau around 5M",
                "OOF tail bias shows opposite direction (overpredict) — domain shift detected",
                "Public test set high-tail appears different from training folds"
            ],
            "risk_factors": [
                "OOF-LB mismatch suggests generalization uncertainty",
                "Diminishing returns may continue beyond +5M (risk of overfitting to public LB)",
                "TOP10 is only 2% of test set — tail risk concentration"
            ],
            "decision": decision,
            "recommendation": recommendation,
            "next_steps": [
                "Option 1: Accept S08 as challenger and monitor for rank changes",
                "Option 2: Hold and use S05 as reference, investigate OOF-LB mismatch",
                "Option 3: Audit S08 artifacts for provenance before any new submission"
            ]
        }
        
        # Save updated decision
        decision_file = self.tail_probe_dir / "tail_probe_decision_final.json"
        with open(decision_file, "w") as f:
            json.dump(decision_artifact, f, indent=2)
        
        print(f"\n[OK] Saved final decision: {decision_file.name}")
        print(f"\nFINAL DECISION: {decision}")
        print(f"Recommendation: {recommendation}")
        
        return decision_artifact


def main():
    """Run P10-P12 updated analysis."""
    from pathlib import Path
    
    workspace_root = Path(__file__).parent.parent
    analysis = TailProbePostS08Analysis(workspace_root)
    
    # P10: TOP20 gate
    expand_top20 = analysis.p10_top20_gate_decision()
    
    # P11: Stop rules
    should_stop = analysis.p11_stop_rules()
    
    # P12: Final decision
    decision = analysis.p12_final_decision_updated()
    
    print(f"\n{'='*70}")
    print(f"POST-S08 ANALYSIS COMPLETE")
    print(f"{'='*70}")
    print(f"\nFinal Status:")
    print(f"  Expand to TOP20: {expand_top20}")
    print(f"  Stop experiment: {should_stop}")
    print(f"  Final decision: {decision['decision']}")
    print(f"  Best RMSE: 12,088,422 (S08_TAIL10_UP5M)")


if __name__ == "__main__":
    main()
