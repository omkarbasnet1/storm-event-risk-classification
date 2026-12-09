# Storm Event Risk Classification

Course project (Texas Tech University, Department of Computer Science) that classifies U.S. storm events into **High / Medium / Low risk** using NOAA storm-event records from 2015 to 2024, and compares five machine learning classifiers.

**Team:** Bimal Thapa Magar, Anuj Krishna Phuyal, Omkar Basnet

📄 Full report: [`Data_Science_Report.pdf`](Data_Science_Report.pdf)
📓 Notebook: [`storm_event_risk_classification.ipynb`](storm_event_risk_classification.ipynb)

> **About the code.** The original coursework code was lost. The notebook in this repository is a **reconstruction** that follows the method described in the report, using the public NOAA data. Some details are not recorded in the report (for example the exact risk thresholds and sample sizes), so results from the notebook **will differ** from the numbers in the report. The numbers in the Results section below are the ones published in the report.

## Problem

The U.S. records more than 30,000 storm events a year, from minor nuisances to deadly disasters. Emergency planners need a quick way to tell which kinds of events, in which places, tend to be high risk. The project frames this as a supervised classification problem: given an event's type, location, year, magnitude and fatalities, predict its risk level.

## Data

- **Source:** [NOAA NCEI Storm Events Database](https://www.ncdc.noaa.gov/stormevents/), bulk CSV files ([download page](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/))
- **Period:** 2015 to 2024, all 50 states
- **Fields used:** event type, state, year, magnitude, fatalities (direct + indirect), event ID

## Method

1. **Cleaning and missing values:** missing numeric values filled with the median.
2. **Feature engineering:** a new `Risk` score
   `Risk = 0.7 × Fatalities + 0.3 × Magnitude`
   binned into three classes: High, Medium and Low.
3. **One-hot encoding** of categorical features (event type, state).
4. **Normalization** (min-max scaling) of numeric features.
5. **Class balancing** with proportional sampling, since low-risk events heavily outnumbered high-risk ones.
6. **Models compared:** Support Vector Machine, Random Forest, Logistic Regression, K-Nearest Neighbors, Naive Bayes.
7. **Evaluation:** accuracy, precision, recall and F1-score on a held-out test set.

## Results (from the report)

| Model | Accuracy | F1-score |
|---|---|---|
| **SVM** | **90.07%** | **0.89** |
| Random Forest | 89.0% | 0.80 |
| Logistic Regression | 88.12% | 0.75 |
| KNN | 80% | 0.70 |
| Naive Bayes | 52.07% | 0.38 |

SVM confusion matrix reported (rows = predicted, columns = true):

| | True: High | True: Medium | True: Low |
|---|---|---|---|
| **Pred: High** | 5710 | 1090 | 80 |
| **Pred: Medium** | 220 | 4660 | 300 |
| **Pred: Low** | 0 | 0 | 5840 |

**Takeaways:** SVM performed best overall. Most of its errors were medium-risk events predicted as high-risk. Naive Bayes performed worst, likely because its feature-independence assumption does not fit a label built directly from magnitude and fatalities.

## Running the notebook

1. Open the notebook in [Google Colab](https://colab.research.google.com) (**File → Open notebook → GitHub**, paste this repo's link).
2. **Runtime → Run all.** It downloads the NOAA files for 2015 to 2024 automatically (about 10 to 20 minutes in total with default settings).
3. The settings cell at the top lets you change the years, sample size and weights.

The notebook prints its own results next to the report's numbers and saves two figures to `figures/` (model accuracy comparison and SVM confusion matrix).

## Limitations and what I would improve

- **Target leakage.** The risk label is calculated from fatalities and magnitude, and those same columns are model inputs, so the models can partly reconstruct the label from the inputs. The notebook has a switch (`USE_LABEL_INPUTS_AS_FEATURES = False`) to train only on event type, state and year, which is a harder and more realistic test.
- **Risk thresholds** were set by hand. A data-driven or expert-defined threshold would make the label more meaningful.
- **Magnitude** mixes units (wind in knots, hail in inches) and is missing for most event types; handling it per event type would be better.
- **Future work** (from the report): a state-specific risk alert system, more data (socioeconomic factors, real-time weather), and neural network models.

## Tech

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter / Google Colab
