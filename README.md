# Email Engagement Prediction

An end-to-end machine learning project for predicting email opening probability and optimizing direct marketing communications.

## Business Context

This project is inspired by a real-world machine learning use case I developed and deployed in production at work. It recreates the approach using publicly available data, without exposing proprietary code, confidential information or company data.

The business objective is to identify observations with the lowest predicted probability of opening a marketing email and exclude the bottom 20% from communications. This reduces unnecessary outreach while aiming to preserve as many potential openings as possible.

## Dataset

The project uses the publicly available **XCampaignDataset**, licensed under CC BY 4.0, containing approximately 15 million observations, 131,000 users and 160 email campaigns.

Each observation contains four original fields:

| Feature | Description |
| --- | --- |
| `user_id` | Anonymized user identifier |
| `mailshot_id` | Email campaign identifier |
| `opened` | Binary indicator of whether the email was opened |
| `time_to_open` | Time taken to open the email |

The prediction target is `opened`, renamed to `target`. 
`time_to_open` is not used as a predictive feature because it is observed after the opening event.

Source: [XCampaignDataset on Hugging Face](https://huggingface.co/datasets/)

## Project Workflow

1. Data ingestion and storage in Parquet format.
2. Feature engineering using historical engagement data.
3. Exploratory data analysis and feature validation.
4. Temporal training, validation and test splitting.
5. LightGBM model training with early stopping.
6. Threshold optimization and model evaluation.
7. Business impact simulation.

## Feature Engineering

Historical customer behavior is transformed into predictive features, including:

- Number of previously received emails.
- Number of previously opened emails.
- Historical email opening rate.
- Rolling opening rates over the last 5, 10 and 20 emails.
- Opening status of the previous emails.
- Consecutive non-opens.
- Emails since the last opening.

Features are calculated using only information available before each observation. User and campaign identifiers are excluded from model training.

## Model Training

The dataset is split by campaign to simulate prediction on future observations:

| Dataset | Approximate share | Purpose |
| --- | ---: | --- |
| Training | 72% | Model fitting |
| Validation | 8% | Early stopping and threshold selection |
| Test | 20% | Independent performance evaluation |

The chronological split assumes increasing campaign identifiers reflect the actual campaign sequence; this assumption should be verified before interpreting the evaluation as strictly out-of-time.

The model is a **LightGBM binary classifier**, selected for its scalability and ability to capture nonlinear relationships in large tabular datasets.

The optimal classification threshold, selected on the validation set by maximizing F1 score, was **0.2543**.

## Model Performance

| Metric | Test result |
| --- | ---: |
| ROC-AUC | 0.9044 |
| Average Precision | 0.5264 |
| Log Loss | 0.1495 |
| Brier Score | 0.0381 |
| Precision | 0.4605 |
| Recall | 0.6189 |
| F1 Score | 0.5281 |
| Accuracy | 0.9358 |
| Baseline open rate | 0.0580 |

The model achieves an Average Precision approximately **9.1 times** the random-ranking baseline implied by the test open rate, demonstrating strong discriminatory power despite the imbalanced target.

Evaluation includes a confusion matrix, cumulative gain chart and business impact simulation.

## Business Case — Bottom 20% Exclusion

Rather than relying exclusively on a fixed classification threshold, the business strategy ranks observations by predicted opening probability and excludes the lowest-scoring 20%.

The simulation measures:

- Percentage and number of communications excluded.
- Percentage and number of actual openings lost.
- Percentage of openings retained.
- Performance against a random exclusion strategy.

This evaluation translates model performance into operational KPIs, helping stakeholders assess the trade-off between communication efficiency and potential engagement loss. Offline results estimate the impact of the strategy; an online experiment would be needed to confirm its effect in production.

## Tech Stack

- **Python** — data processing and model development.
- **Pandas and NumPy** — exploratory analysis and numerical processing.
- **DuckDB and Parquet** — scalable analytical processing and data storage.
- **LightGBM** — gradient boosting classification.
- **Scikit-learn** — evaluation metrics and threshold optimization.
- **Matplotlib** — performance and business impact visualization.
- **Jupyter Notebook** — experimentation and documentation.

## Improvements on real case scenario

- Verify campaign chronology using actual sending timestamps.
- Add calibration analysis and probability monitoring.
- Evaluate exclusion strategies across multiple population cutoffs.
- Compare LightGBM with simple behavioral and logistic regression baselines.
- Monitor model performance and engagement drift over time.
- Validate the business strategy through an A/B test.

## Disclaimer

This is an independent portfolio project based exclusively on public data. It does not contain proprietary company code, internal datasets or confidential business information. Results refer to the public dataset and should not be interpreted as the results of the original production implementation.
