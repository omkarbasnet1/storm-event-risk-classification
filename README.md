# Storm Event Risk Classification

Course project at Texas Tech University (Department of Computer Science). We classify U.S. storm events into **High / Medium / Low risk** using NOAA storm-event records from 2015 to 2024, and compare five machine learning classifiers.

**Team:** Bimal Thapa Magar, Anuj Krishna Phuyal, Omkar Basnet

- Report: [`Data_Science_Report.pdf`](Data_Science_Report.pdf)
- Notebook: [`storm_event_risk_classification.ipynb`](storm_event_risk_classification.ipynb)


## Problem

The U.S. records more than 30,000 storm events a year, ranging from minor nuisances to deadly disasters. Emergency planners need a quick way to tell which kinds of events, in which places, tend to be high risk. We frame this as a supervised classification problem: given an event's type, state, year, magnitude and fatalities, predict its risk level.

## Data

- **Source:** [NOAA NCEI Storm Events Database](https://www.ncdc.noaa.gov/stormevents/), bulk CSV files ([download page](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/))
- **Period:** 2015 to 2024, all 50 states (about 640,000 events)
- **Fields used:** event type, state, year, magnitude, fatalities (direct + indirect)

## Method

1. **Cleaning:** missing magnitude values filled with the median.
2. **Feature engineering:** a `Risk` score, `Risk = 0.7 × Fatalities + 0.3 × Magnitude`, binned into High, Medium and Low.
3. **One-hot encoding** of event type and state.
4. **Min-max normalization** of numeric features.
5. **Class balancing** by proportional sampling, since low-risk events heavily outnumber the rest.
6. **Models:** SVM (RBF kernel), Random Forest, Logistic Regression, K-Nearest Neighbors, Naive Bayes.
7. **Evaluation:** accuracy and F1-score on a stratified 70/30 train/test split.

## Results

| Model | Accuracy (report) | F1 (report) | Accuracy (notebook) | F1 (notebook) |
|---|---|---|---|---|
| SVM | **90.07%** | **0.89** | 92.81% | 0.93 |
| Random Forest | 89.0% | 0.80 | 100.00% | 1.00 |
| Logistic Regression | 88.12% | 0.75 | 89.67% | 0.90 |
| KNN | 80% | 0.70 | 91.71% | 0.92 |
| Naive Bayes | 52.07% | 0.38 | 69.60% | 0.69 |

<p>
  <img src="figures/model_accuracy.png" width="48%">
  <img src="figures/svm_confusion_matrix.png" width="40%">
</p>

SVM was the best model in the report and the strongest of the realistic models here. Naive Bayes is the weakest, since its feature-independence assumption does not fit a label built directly from magnitude and fatalities. Random Forest's 100% in the notebook is a sign of the leakage issue described below, not a better model.

## Limitations and next steps

- **Target leakage.** The risk label is calculated from fatalities and magnitude, and those columns are also model inputs. A decision tree can learn the exact cut points, which is why Random Forest scores 100%. Setting `USE_LABEL_INPUTS_AS_FEATURES = False` in the notebook trains on event type, state and year only, which is a more realistic test.
- **Risk thresholds** are not specified in the report; the notebook uses the 50th and 85th percentiles of the score.
- **Magnitude** mixes units (wind in knots, hail in inches) and is missing for about half the events. Handling it per event type would be better.
- **Future work:** a state-level risk alert system, extra features (socioeconomic data, real-time weather), and neural network models.

## How to run

Open the notebook in [Google Colab](https://colab.research.google.com) and choose **Runtime → Run all**. It downloads the NOAA files automatically and takes about 10 to 20 minutes. Settings such as years, sample size and weights are in the first code cell.

## Tech

Python, pandas, NumPy, scikit-learn, Matplotlib, Google Colab
