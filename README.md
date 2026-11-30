# Marketing Uplift Modeling

A shop wants to send a 10% discount coupon to its customers. Sending it to everyone is the easy option, but some customers would have bought anyway (the discount is then pure cost), some will not buy whatever you send, and some react badly to being contacted. The question is not "who is likely to buy" but "whose behaviour does the coupon change". That is what uplift modeling estimates: the difference in purchase probability with and without the promotion, for each customer.

This project uses a randomized campaign (half of the customers got the coupon, chosen at random) to train uplift models, compares them with Qini and uplift curves, and turns the scores into a targeting decision with a budget and a profit estimate.

The data is synthetic and generated with a fixed seed. I wrote a simulator where every customer belongs to one of four hidden groups (persuadables, sure things, lost causes, sleeping dogs), so the true effect of the coupon is known for every customer and I can check how much of it the models recover. This is a personal portfolio project, not an analysis of a real company's campaign.

## The simulated campaign

60,000 customers with nine features: days since last order, orders in the last 12 months, average order value, tenure, email open rate, share of past orders that used a coupon, app user, main channel and age group. The hidden group is drawn from the features with some randomness, so the features predict it but do not determine it:

| Group | Share | Buys without coupon | Buys with coupon | Effect |
| --- | --- | --- | --- | --- |
| Persuadable | 27% | about 7% | about 29% | large and positive |
| Sure thing | 22% | about 42% | about 43% | +1 point |
| Lost cause | 38% | about 1% | about 2% | +0.5 points |
| Sleeping dog | 12% | about 26% | about 15% | negative |

Economics: 40% gross margin on an order, the coupon gives away 10% of the order value whenever a couponed customer buys, and each contact costs $0.50. With these numbers the coupon only pays off when it changes behaviour; on a sure thing it loses money.

## Architecture

```mermaid
flowchart LR
    S[data.py<br/>seeded simulator<br/>hidden groups, true p0 and p1] --> SP[split<br/>train 50% / validation 20% / test 30%]
    SP --> L[learners.py<br/>S, T, X, DR learners on LightGBM<br/>+ response model baseline]
    L --> V[validation<br/>pick model by Qini<br/>pick budget by estimated profit]
    V --> T[test set]
    T --> M[metrics.py<br/>Qini, uplift curve, AUUC,<br/>recovered vs true effects]
    T --> P[policy.py<br/>profit and ROI by budget,<br/>vs everyone and random]
    M --> R[report.py<br/>reports/uplift_report.md + figures]
    P --> R
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make report    # about 10 seconds, writes reports/uplift_report.md and reports/figures/
make test      # 23 tests
```

## Methods

**Response model (baseline).** A classifier for "will this customer buy if couponed", fitted on treated customers. This is what many teams do, and it is the wrong question: it ranks sure things at the top.

**S-learner.** One LightGBM classifier with the treatment flag as a feature; uplift is the prediction with the flag set to 1 minus the prediction with it set to 0.

**T-learner.** Two classifiers, one per arm; uplift is the difference of their predictions.

**X-learner** (Kunzel et al., 2019). Starts from the T-learner, computes imputed individual effects for each arm (`y - mu0(x)` for treated, `mu1(x) - y` for control), fits a regressor on each, and blends the two with the propensity score.

**DR-learner** (Kennedy, 2023). Two outcome models plus a propensity model, cross-fitted in two folds, combined into the AIPW pseudo-outcome (augmented inverse propensity weighting), which a final regressor smooths. The pseudo-outcome stays unbiased if either the outcome models or the propensity model is correct. This is the "two models with propensity" approach.

The propensity is a logistic regression. In a randomized test it comes out at 0.5 for everyone, as it should (a test checks this), but estimating it keeps the code usable on data where the split was not perfect.

**Evaluation.** On the test set I sort customers by score and, for every top share of customers, compare treated and control customers inside that group. The Qini curve shows incremental conversions, the uplift curve shows the conversion rate difference times the share, AUUC is the area under the uplift curve, and the Qini coefficient is the area between the Qini curve and the random-targeting line. Because the data is simulated, I can also check the models against the truth: Spearman correlation with the true effect, error by decile, and mean predicted effect per hidden group.

Two reference rankings that no real model can have are in every table: `best_possible` ranks by the true effect averaged over the hidden group given the features (the best a model can learn from these features), and `oracle` ranks by the true individual effect.

## Results

All numbers are from `make report` with the default seed, on the 18,000 test customers. The model and the budget were chosen on the validation set.

| Model | Qini coefficient | AUUC | Spearman with true effect | Spearman with best possible |
| --- | --- | --- | --- | --- |
| Response model | 0.0036 | 0.0308 | 0.43 | 0.33 |
| S-learner | 0.0098 | 0.0431 | 0.56 | 0.92 |
| T-learner | 0.0097 | 0.0427 | 0.53 | 0.87 |
| X-learner | 0.0098 | 0.0430 | 0.54 | 0.90 |
| DR-learner | 0.0092 | 0.0417 | 0.52 | 0.86 |
| Best possible | 0.0109 | 0.0452 | 0.59 | 1.00 |
| Oracle | 0.0144 | 0.0525 | 1.00 | 0.59 |

![Qini curves](reports/figures/qini.png)

The four uplift learners are close to each other and close to the best possible ranking. The gap to the oracle is information the features do not contain. The response model is much worse, for the reason in its description.

The T-learner had the highest Qini on validation (0.0114 against 0.0111 for the X-learner), so it is the one used for the targeting decision. On test the S- and X-learners are marginally ahead. These differences are small enough that I would not claim one learner is better; on this data any of the four works.

**Recovered versus true effects.** By decile of predicted uplift, the T-learner's estimates follow the true effects: 21.8 points predicted against 20.4 true in the top decile, and about 1 point in the 7th decile for both. It exaggerates the negative end (bottom decile predicted at -10.0 points, true -3.5). By hidden group, the mean predicted effect is 0.119 for persuadables (true 0.222), 0.030 for sure things (true 0.010), 0.032 for lost causes (true 0.005) and -0.032 for sleeping dogs (true -0.106). The ordering is right, the extremes are pulled towards the middle, which is expected when the group is only partly visible in the features.

![Deciles](reports/figures/uplift_deciles.png)

**Profit by budget.** Estimated incremental profit per 10,000 customers (estimated from test outcomes only, without the simulator's truth):

| Share targeted | Random | Response model | T-learner | X-learner |
| --- | --- | --- | --- | --- |
| 10% | -548 | -1,723 | 3,071 | 2,893 |
| 20% | -1,096 | -1,433 | 3,951 | 4,128 |
| 30% | -1,644 | -2,675 | 4,872 | 4,928 |
| 40% | -2,192 | -2,442 | 4,074 | 3,879 |
| 60% | -3,288 | -2,802 | 2,553 | 1,986 |
| 100% (everyone) | -5,481 | -5,481 | -5,481 | -5,481 |

![Profit by budget](reports/figures/profit_by_budget.png)

**At the recommended budget (40%, chosen on validation)**, per 10,000 customers, using the simulator's true probabilities:

| Policy | Customers contacted | Incremental conversions | Incremental profit | Campaign cost | ROI |
| --- | --- | --- | --- | --- | --- |
| T-learner, top 40% | 4,000 | 488 | $3,839 | $7,852 | 0.49 |
| Response model, top 40% | 4,000 | 335 | -$1,434 | $9,431 | -0.15 |
| Random 40% | 4,000 | 209 | -$1,794 | $6,807 | -0.26 |
| Everyone | 10,000 | 518 | -$4,586 | $17,020 | -0.27 |

ROI here is incremental profit divided by campaign cost (contacts plus expected discount paid).

![Who is targeted](reports/figures/segments_targeted.png)

At 40%, the T-learner targets 76% of persuadables, 36% of sure things, 27% of lost causes and 9% of sleeping dogs. The response model targets 73% of sure things and 35% of sleeping dogs, which is why it loses money.

## Recommendation

If this were a real campaign with these economics:

1. **Do not send the coupon to everyone.** On average the coupon does raise conversion (+4.7 points observed on test), but at the population level it loses about $4,600 per 10,000 customers, because most of the discount goes to people who would have bought anyway and sleeping dogs buy less.
2. **Target the top 30 to 40% by predicted uplift.** That keeps 94% of the incremental conversions of a full send (488 of 518) with 40% of the contacts, and turns a loss into a profit of about $3,800 per 10,000 customers. The true profit stays within 5% of its peak between 25% and 40%, so the exact cutoff matters less than not going much beyond 50%.
3. **Do not use a "likely to buy" model for this decision.** It picks sure things and some sleeping dogs and does worse than random targeting on profit.
4. **Keep a random holdout in every future send.** The uplift model needs fresh randomized data to stay correct, and the holdout is the only way to measure the real incremental effect afterwards.

## Design decisions

- **Train, validation and test split.** The model and the budget are picked on validation and the numbers above are reported on test, so the choice does not flatter itself. I also compared three LightGBM settings on validation; small trees with large leaves (7 leaves, at least 300 rows per leaf) worked best because the difference between two noisy probability models is easy to overfit.
- **Profit estimate without the truth.** The "estimated" profit uses only observed test outcomes with inverse propensity weights, the same calculation one would do on real data. The "true" numbers use the simulator and are there to check the estimate. They agree on the shape of the curve, and the estimate is noisier.
- **Budget grid.** Budgets from 5% to 100% in 5% steps.

## Limitations

- The data is simulated and the simulator is mine, so the groups are cleaner than real customers. In real data the effects would be smaller and noisier, and the models would need more data for the same accuracy.
- One campaign, one seed. I did not repeat the split or report confidence intervals for the Qini numbers; the differences between the four learners are within what another seed could change.
- The economics are assumptions. A different margin or discount moves the optimal budget, and the report should be rerun with real values.
- The analysis assumes the randomization was clean and that there is no interference between customers (one customer's coupon does not affect another's purchase).
- Revenue is modeled only through conversion and a fixed average order value; the coupon could also change basket size, which is not modeled here.

## License

MIT, see [LICENSE](LICENSE).
