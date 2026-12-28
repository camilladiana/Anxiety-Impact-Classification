# Predicting How Much Anxiety Affects Daily Life

A machine learning project in Python and scikit-learn. From a person's questionnaire answers, two models predict how difficult anxiety symptoms make their daily life, on four levels from *not difficult at all* to *extremely difficult*.

## Main results

| Model | Weighted F1 (test) |
|---|---|
| Always predict the most common class | 0.32 |
| Random, by class frequency | 0.39 |
| Random Forest | 0.647 |
| Neural network (MLP) | 0.651 |

- **Both models clearly beat the baselines** and perform almost the same.
- **The small network generalises better.** Its training and test scores are nearly equal, while the Random Forest overfits (0.909 in training).
- **Questionnaire answers matter most.** Work, education and gender add little.
- **Severe cases are still hard to find.** The network recognises only 30% of the *extremely difficult* cases and the forest 16%, because few people are in this group.

## Method

1. **Exploration** of 13,464 survey responses: distributions, correlations and missing values.
2. **Preprocessing**: column selection, one-hot encoding, imputation, scaling and a stratified train/test split.
3. **Modelling**: Random Forest and multilayer perceptron, tuned with a 5-fold cross-validated grid search.
4. **Interpretation**: confusion matrices and permutation importance.

## Limitations

- The most severe classes are rare, and both models miss most of them.
- Respondents are gamers, mostly young men, so the results do not describe the general population.
- Missing values were filled before the train/test split. A future version should do this inside a pipeline.

This is a study project, not a diagnostic tool.

## Run it

1. Install the libraries: `pip install numpy "pandas<3" scikit-learn "matplotlib>=3.9" seaborn notebook`
2. Download the [dataset from Kaggle](https://www.kaggle.com/datasets/petalme/student-anxiety-dataset/data) and save it as `anxiety.csv` next to the notebook. It is not included in this repository.
3. Open `anxiety_impact_classification.ipynb` and run all cells.

## Data and credits

The dataset is published on Kaggle as *Student Anxiety Dataset*. Its columns match the survey of gamers described in Sauter and Draschkow (2017), [*Are Gamers Sad and Isolated?*](https://doi.org/10.31234/osf.io/mfajz)

Project for the course *Coding and Fundamentals of Artificial Intelligence*, 2023/2024. Translated from Italian and lightly revised for publication.
