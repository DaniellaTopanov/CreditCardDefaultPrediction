# Predicting credit card default

How many extra accounts would a risk team have to review to catch one more default?

We studied this question in a machine learning course project at Ben-Gurion University. Our model scored 6,000 accounts it hadn't seen during training. At the standard cutoff, it flagged 726 accounts and caught 483 of the 1,327 defaults. At the lower cutoff we selected during training, it caught 899.

That meant **416 more defaults identified and 1,026 more false alerts**. If someone reviewed every alert, that would be about **3.5 additional reviews per extra default identified**.

[Read the analysis and code](credit_card_default.ipynb) · [View the source dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

![Review volume split between correctly flagged defaults and false alerts for each cutoff](review_volume.png)

## What changed when we moved the cutoff?

We scored each account once with the same XGBoost model. Each row uses a different rule for deciding which scores should trigger a review.

| Rule | Cutoff | Flagged | Defaults caught | Missed | False alerts | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | 0.5000 | 726 | 483 | 844 | 243 | 36.4% | 66.5% |
| Highest training F1 | 0.2848 | 1,424 | 750 | 577 | 674 | 56.5% | 52.7% |
| 70% training recall target | 0.1904 | 2,168 | 899 | 428 | 1,269 | 67.7% | 41.5% |

The lowest cutoff came close to tripling the workload. The middle option is worth a closer look if review time is limited. Going from 726 to 1,424 reviews caught 267 additional defaults. The next 744 reviews caught only 149 more. That's roughly five reviews for each extra default in that last step.

**When would those extra reviews pay off?** Suppose a review costs $10 and the risk team can act on every alert. Moving from the middle cutoff to the lowest one would cost another $7,440. The team would need to prevent about $50 in losses on average per additional default identified just to break even. That's an illustrative calculation. Identifying a default doesn't tell us whether the team could have prevented it.

We don't know what a review costs, how much money is at risk on each account or whether an intervention would help. Those are the first numbers we'd want before recommending a cutoff.

## Which defaults did we still miss?

![Percentage of actual defaults missed by repayment history in training folds](missed_defaults.png)

The most striking result came from splitting customers who defaulted into two groups. Even at the lowest cutoff, we missed about **79%** of those with no recorded delay in the previous six months, compared with about **4%** of those with a delay. These are out-of-fold training estimates. Each percentage is calculated within its own group of customers who defaulted.

We'd next check whether recent changes in payment amounts relative to balances help identify customers who have been paying on time. We'd measure recall in that group while keeping the total number of reviews fixed.

## What was in the data?

The [UCI dataset](https://doi.org/10.24432/C55S3H) from I-Cheng Yeh contains 30,000 credit card customers in Taiwan. We used six months of account history to predict default the following month. Each row represents one customer. After removing the ID, we had 23 predictors and a binary outcome indicating whether the customer defaulted the following month.

| Inputs | What we observed |
|---|---|
| Account and customer details | Credit limit, age, sex, education and marital status |
| Repayment history | Six monthly repayment status codes |
| Bills and payments | Six statement balances and six payment amounts, in NT$ |

We set aside 6,000 accounts before exploring the data. We used the other 24,000 to compare models and choose cutoffs. A stratified split kept the proportion of defaults similar in both groups.

## How we chose the model

**Why accuracy was misleading.** About 22% of customers defaulted. Predicting no defaults would already be about 78% accurate. Our preprocessed logistic regression reached 81.2% accuracy in five-fold cross-validation but caught only a quarter of defaults. With balanced class weights, recall rose to 64.9% while precision fell from 71.7% to 38.0%.

**What helped.** The dataset already included monthly repayment codes, bills and payment amounts. We counted months with a delay, measured the longest delay and divided the average bill by the credit limit. Adding these three summaries to balanced logistic regression raised mean validation ROC-AUC from 0.7283 to 0.7643. Adding the change in bill amount left that score unchanged to four decimals, so we kept the simpler set.

**Why XGBoost.** We compared 31 configurations across logistic regression, decision trees, random forests, RBF support vector machines, gradient boosting and XGBoost. The two leading models were almost tied. We used out-of-fold scores to find the most precise cutoff for each model that caught at least 70% of defaults, a target we chose for this exercise.

| XGBoost model | Mean fold ROC-AUC | Recall at selected cutoff | False alerts in training folds |
|---|---:|---:|---:|
| Tuned | 0.7879 | 70.03% | 5,077 |
| Class-weighted | 0.7878 | 70.03% | 5,116 |

The tuned model produced 39 fewer false alerts at the same recall. On the held-out test set, its ROC-AUC was **0.7808**. Recall at the selected cutoff fell to **67.7%**, below our target. Changing the cutoff moves the alert count while the ranking of accounts stays the same.

## Limits and reproducibility

We used the training folds for both tuning and model selection. The test set provides a separate check, but a random split of one historical sample tells us little about performance in a later period or a different market. Before considering real use, we'd also check calibration and compare errors across demographic groups.

The notebook includes saved outputs. To rerun it locally with Python 3.11, start in this directory and run

```bash
python -m pip install -r requirements.txt
python -m jupyter lab credit_card_default.ipynb
```

Run the cells in order. The notebook downloads the original Excel file from UCI and uses seed 42. The SVM fits and randomized search can take a while. The unscaled logistic baseline hit its iteration limit, so we used the scaled model for the comparison above. The package versions in requirements.txt are suggested ranges. The original environment was not locked.


## Data source and project credits

I-Cheng Yeh (2009). [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H). UCI Machine Learning Repository. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We removed the ID, renamed the outcome, grouped education codes and derived features from the monthly records. The license applies to the source data.

This portfolio version presents our team project at Ben-Gurion University. ChatGPT helped draft the README and notebook commentary and prepare the review workload chart from our saved results.
