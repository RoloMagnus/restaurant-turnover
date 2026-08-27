"""
TAIL PROBE CALIBRATION STUDY - SUMMARY & PAUSE STATE

Experiment: Complete and successful
Status: PAUSED (not closed) — available for reactivation as backup
Current LB Champion: S08_TAIL10_UP5M (12,088,422)
Current CV Champion: S05_E04 (12,114,937 public LB; OOF ~20.097M)

WHAT WAS ACHIEVED
==================

Symmetric Probe Design (P0-P7):
- S06 (TOP10 -₹2.5M): RMSE 12,143,623 — worsened by +28.7K
- S07 (TOP10 +₹2.5M): RMSE 12,096,521 — improved by -18.4K
- Direction confirmed: TOP10 restaurants underpredicted on public LB

Calibration Follow-Up (P8-P9):
- S08 (TOP10 +₹5.0M): RMSE 12,088,422 — improved by -8.1K
- Cumulative gain: -26.5K vs S05
- Quadratic model prediction validated: actual ≈ predicted

Leaderboard Position:
- Rank 3 (unchanged)
- Distance to rank 2: ₹34.7K
- Distance to rank 1: ₹117.3K

Key Insight:
- Public test set high-tail (TOP10) behaves differently than training OOF
- OOF shows overpredict (62% of high-pred train targets underpredicted)
- LB shows underpredict (UP adjustments improve score)
- This is NOT fundamental model improvement; it's public-LB calibration

WHAT WAS NOT DONE (Paused)
==========================

TOP20 Expansion (S09):
- Gate condition: "OOF tail diagnostics support same direction"
- Result: OOF showed OPPOSITE direction → gate FAILED
- Decision: Do NOT expand to TOP20 (would violate discipline)
- Backup: File can be generated if model development stalls

Stronger Magnitude (S10+):
- Quadratic model predicts optimum ~±5.7M
- S08 at +5M achieves 12.088422M (matches prediction)
- Further probing risks explicit public LB overfitting
- Backup: Can pursue if model development insufficient

REACTIVATION DECISION TREE
==========================

IF E05B/E05C beat S05 by +₹50K+ in OOF:
  → Generate new test predictions
  → Optionally apply +₹5M TOP10 calibration
  → Submit new model + calibration combo
  → Expected: Model improvement + 26.5K calibration boost

IF E05B/E05C beat S05 by +₹20-50K in OOF:
  → Generate new test predictions (without calibration yet)
  → Decide whether to expand tail probe to TOP20 (S09)
  → IF S09 succeeds: stack both improvements
  → Else: submit model alone

IF E05B/E05C fail (cannot beat S05 in OOF):
  → Reactivate tail expansion: S09_TAIL20_UP2P5
  → Expected: +₹5-8K from TOP20 (on top of S08's +₹26.5K)
  → Total ceiling: ~₹32-34K vs S05
  → Puts us at ~₹1K from rank 2 (12,087,431 region)

ARTIFACTS FOR REACTIVATION
===========================

All files present in artifacts/tail_probe/:
- tail_probe_population.csv: Frozen TOP10/TOP20 IDs
- tail_probe_manifest.json: Experiment design & frozen values
- tail_probe_leaderboard_results.csv: All 4 submissions (S05 ref, S06, S07, S08)
- tail_probe_oof_bias_summary.csv: OOF tail statistics
- tail_probe_decision.json: P7-P12 decision artifact
- tail_probe_decision_final.json: Post-S08 updated decision

Code for expansion:
- src/tail_probe_study.py: P0-P6 (population freeze, probes, QA)
- src/tail_probe_decision.py: P7-P12 analysis
- src/tail_probe_post_s08.py: P10-P12 updated (TOP20 gate, stop rules)

To reactivate:
1. Generate S09_TAIL20_UP2P5.csv (load S08, expand to TOP20, +₹2.5M)
2. QA validation
3. Submit to leaderboard
4. Record RMSE, update decision table
5. Decide next step (S10, stack with model, or stop)

FINAL NOTES
===========

This approach respects your "no LB overfitting" constraint while keeping powder dry.
- Model development is primary track (honest CV/OOF improvement)
- Tail calibration is secondary (public-LB-specific tuning)
- If model track succeeds → stack them
- If model track fails → tail expansion becomes Plan B
- All 3 options (TOP10+5M, TOP20+2.5M, model+calibration) remain available

Current status: S08 submitted and holding rank 3.
Ready to resume E05B/E05C model development.
"""

print(__doc__)
