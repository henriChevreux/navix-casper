# Predictions for the GPU runs (written 2026-12-28, before any GPU run)
From the CPU pilots (casper_k/list_compliance_results.md). A prediction that fails is reported as failed.
1. lm_groups: at 1% of top-40 lists dirty, KL(casperL) < KL(sl) on at least 5 of 6 word lists, ratio sl/casperL >= 1.5 (pilot: 3.3).
2. lm_groups: tempered SL is worse than SL; hinge ties casperL (ratio 0.9-1.1); top-k SL is close to casperL at 3% but reaches 0.3%
   on fewer word lists than casperL.
3. lm_topics: same direction as 1, ratio >= 1.3.
4. slate: casperL >= best SL family in clean NDCG at k = 20 and 50; the gap at k = 50 exceeds the gap at k = 5; the probability-space
   casper is the worst family. Caveat known in advance: a CPU pilot at k = 20 (1 seed, 1,000 steps) was a near tie (.253 vs .249).
5. In every grid, casperL reaches the strictest violation target on at least as many seeds as any SL family.
