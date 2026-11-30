# Uplift modeling report

60,000 simulated customers, split 30,000 / 12,000 / 18,000
(train / validation / test). Observed average effect of the promotion on the
test set: +0.0472 conversion rate (true:
+0.0518).

Best uplift model on validation Qini: **t_learner**. Recommended budget (highest
estimated incremental profit on validation): **40%** of customers.

## Model comparison (test set)

| model | val_qini | qini | auuc | true_gain_auc | spearman_vs_true | spearman_vs_best_possible | rmse_vs_true |
|---|---|---|---|---|---|---|---|
| response_model | 0.0045 | 0.0036 | 0.0308 | 0.0346 | 0.4308 | 0.3312 | 0.1975 |
| s_learner | 0.0106 | 0.0098 | 0.0431 | 0.0457 | 0.5619 | 0.9163 | 0.0880 |
| t_learner | 0.0114 | 0.0097 | 0.0427 | 0.0450 | 0.5257 | 0.8699 | 0.0908 |
| x_learner | 0.0111 | 0.0098 | 0.0430 | 0.0454 | 0.5414 | 0.9033 | 0.0873 |
| dr_learner | 0.0105 | 0.0092 | 0.0417 | 0.0447 | 0.5227 | 0.8649 | 0.0908 |
| best_possible |  | 0.0109 | 0.0452 | 0.0473 | 0.5911 | 1.0000 | 0.0787 |
| oracle |  | 0.0144 | 0.0525 | 0.0543 | 1.0000 | 0.5911 | 0.0000 |

`best_possible` ranks by the true uplift averaged over the hidden group given
the features, which is the best any model can learn. `oracle` uses the hidden
group too.

## Mean predicted uplift by hidden group (test set)

| segment | response_model | s_learner | t_learner | x_learner | dr_learner | true |
|---|---|---|---|---|---|---|
| persuadable | 0.2362 | 0.0923 | 0.1185 | 0.1169 | 0.1158 | 0.2217 |
| sure_thing | 0.2816 | 0.0365 | 0.0296 | 0.0324 | 0.0320 | 0.0100 |
| lost_cause | 0.1188 | 0.0279 | 0.0316 | 0.0314 | 0.0308 | 0.0050 |
| sleeping_dog | 0.1883 | 0.0040 | -0.0324 | -0.0267 | -0.0279 | -0.1061 |

## Estimated incremental profit per 10,000 customers by budget (test set)

| budget | random | response_model | s_learner | t_learner | x_learner | dr_learner | best_possible | oracle |
|---|---|---|---|---|---|---|---|---|
| 10% | -548 | -1723 | 3065 | 3071 | 2893 | 2854 | 3600 | 5892 |
| 20% | -1096 | -1433 | 4483 | 3951 | 4128 | 4056 | 4765 | 8411 |
| 30% | -1644 | -2675 | 4353 | 4872 | 4928 | 4598 | 6624 | 9582 |
| 40% | -2192 | -2442 | 3774 | 4074 | 3879 | 4354 | 5304 | 9224 |
| 50% | -2740 | -2567 | 2932 | 3182 | 3008 | 2639 | 3802 | 8810 |
| 60% | -3288 | -2802 | 1524 | 2553 | 1986 | 1765 | 2504 | 8245 |
| 70% | -3836 | -3698 | 712 | 1522 | 1651 | 930 | 988 | 7283 |
| 80% | -4385 | -4155 | -265 | 608 | 54 | -432 | -355 | 4670 |
| 90% | -4933 | -5047 | -1957 | -2115 | -2294 | -2069 | -2513 | 453 |
| 100% | -5481 | -5481 | -5481 | -5481 | -5481 | -5481 | -5481 | -5481 |

## Campaign at the recommended budget, per 10,000 customers (test set)

| policy | targeted | true_incr_conversions | true_incr_profit | est_incr_profit | campaign_cost | roi |
|---|---|---|---|---|---|---|
| t_learner | 4000 | 487.55 | 3839.43 | 4074.23 | 7852.36 | 0.49 |
| response_model | 4000 | 334.72 | -1434.23 | -2441.60 | 9430.63 | -0.15 |
| random | 4000 | 209.20 | -1793.62 | -1950.04 | 6806.94 | -0.26 |
| everyone | 10000 | 517.68 | -4586.27 | -5480.67 | 17019.60 | -0.27 |

## Share of each group that gets the promotion

| segment | t_learner | response_model | random |
|---|---|---|---|
| persuadable | 0.76 | 0.56 | 0.40 |
| sure_thing | 0.36 | 0.73 | 0.40 |
| lost_cause | 0.27 | 0.11 | 0.40 |
| sleeping_dog | 0.09 | 0.35 | 0.40 |

![qini](figures/qini.png)

![profit](figures/profit_by_budget.png)

![deciles](figures/uplift_deciles.png)

![segments](figures/segments_targeted.png)
