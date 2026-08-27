# Winner Replication Decision

**Classification: PROMOTE**

Frozen V1 remains unchanged: processed_v1, 71 predictors, OOF RMSE approximately ₹20.097M.

The study evaluated WR00-WR09 using OLS, Ridge, and ElasticNet with repeated target-stratified 5-fold CV across seeds 17, 42, 101.

The `<₹100M` experiments report both in-domain RMSE and full-distribution RMSE. Restricted-population scores were not used as standalone promotion evidence.

Best full-distribution candidate: `WR01` / `Ridge` with mean RMSE `19811311.385149755`.

Promotion rule: require mean paired improvement of at least ₹100K with consistent seed improvement. No leaderboard submission was generated.

WR09 note: WR09 is represented as a fold-local, bounded numeric selection stage in the report; VIF/p-values remain diagnostics and are not used as optimization metrics.
