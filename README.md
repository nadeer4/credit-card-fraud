# Credit Card Fraud Detection: From Scores to Decisions

![tests](https://github.com/nadeer4/Credit-Card-Fraud/actions/workflows/tests.yml/badge.svg)

I built a fraud model for 284,807 card transactions (492 frauds, 0.17%). The model alone isn't the point. The analysis asks three practical questions:

1. **How should a fraud model be evaluated** when transactions arrive in time order?
2. **Which model and imbalance strategy work best** once the evaluation is honest?
3. **Which transactions should an analyst review,** when every review costs money and frauds range from $0 to $2,000?

The full analysis is in [`notebooks/fraud_detection.ipynb`](notebooks/fraud_detection.ipynb).

## Key findings

**1. A random train/test split picks the wrong model.** I compared seven models (logistic regression, random forest and gradient boosting, each with no rebalancing, class weights or SMOTE) on random folds and on time-ordered folds.
- **Random folds:** random forest and gradient boosting look clearly better than logistic regression (AP about 0.84 vs 0.75).
- **Time order** (train on the past, test on the next block): every model scores between 0.70 and 0.78, with fold-to-fold variation of 0.05–0.09. No model clearly wins.

![Evaluation schemes](images/evaluation_schemes.png)

**2. Class weights and SMOTE inflate fraud probabilities up to 60-fold.** Rebalancing makes the model act as if fraud were far more common than it is. Plain gradient boosting's average predicted probability matches the true fraud rate.

![Probability inflation](images/probability_inflation.png)

**3. Decide in dollars.** If a review costs *c*, alert when **P(fraud) × amount > c**.
- **No tuning:** the rule needs no threshold, but it only works if the probabilities are honest.
- **Results over five time-ordered test periods, at $10 per review:**
  - Plain gradient boosting saved about $18,600 of $31,200 in fraud, net of review costs, with under 200 alerts.
  - That's about 90% of the best result possible with hindsight.
  - The same rule on class-weighted models raised 15,000–21,000 alerts and lost more money than all the fraud combined.
  - Recalibrating the rebalanced models fixed this.

![Net savings](images/net_savings.png)

Other results in the notebook:
- **Timing:** fraud is 3.4 times more common overnight.
- **Card testing:** a third of frauds are $1 or less, a pattern typical of card testing.
- **Ranking for the money:** with only 25 reviews, ranking by expected loss catches 60% of fraud dollars, against 44% when ranking by probability.

## Using the model

```powershell
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m fraud.cli train                                   # downloads the data (~150 MB) on first run
python -m fraud.cli score new_transactions.csv --review-cost 10
```

`score` takes a CSV with the columns `Time`, `V1`–`V28` and `Amount`. It lists the transactions whose expected fraud loss exceeds the review cost, largest first.

## Project structure

```
src/fraud/
  data.py      download (with checksum), validation, time features, temporal splits
  models.py    the seven candidate models and the final gradient-boosting model
  costs.py     alert budgets, dollar recall, net savings, cost-based thresholds
  cli.py       train / score from the command line
tests/         14 tests on synthetic data (no download needed), run by GitHub Actions
notebooks/     the analysis
images/        figures used here
```

## Data

The [Credit Card Fraud Detection dataset](https://www.openml.org/d/1597) (ULB Machine Learning Group, via OpenML) holds two days of European card transactions from September 2013. Features V1–V28 are anonymised principal components. The dataset is downloaded and checksummed on first use, and is not stored in this repository.

## Limitations

- **Two days of data:** each test period holds only 34–80 frauds, so model differences under about 0.05 AP aren't meaningful. Fraud patterns also drift over months, which two days can't show.
- **No card or customer ID:** a $1 card-testing charge is cheap in itself but often comes before larger fraud on the same card. The dataset can't link the two.
- **Simple cost model:** it assumes every alert is reviewed, every alerted fraud is stopped, and every missed fraud is lost in full.

## Acknowledgements

This project began as a group project (Group 6). The original group notebook and report are in this repository's history.
