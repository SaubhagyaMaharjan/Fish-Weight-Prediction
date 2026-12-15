# Fish Weight Prediction
 
Regression analysis to predict the **weight (g)** of a fish from its species and body measurements, using the [Fish Market dataset](https://www.kaggle.com/datasets/vipullrathod/fish-market) (7 species). The project covers data wrangling, exploratory data analysis (EDA), feature encoding, train/test splitting, cross-validation, and a comparison of 13 scikit-learn regression models.
 
## How to run
 
```bash
pip install -r requirements.txt
# download Fish.csv from Kaggle into data/
python src/fish_weight_regression.py
```
 
Tables are written to `results/` and plots to `figures/`.
 
## Dataset
 
| Column | Meaning |
|---|---|
| Species | Bream, Roach, Whitefish, Parkki, Perch, Pike, Smelt (categorical) |
| Weight | Target, grams |
| Length1 / Length2 / Length3 | Vertical, diagonal and cross length, cm |
| Height, Width | Body height and width, cm |
 
## 1. Data wrangling
 
- Standardised column names and stripped whitespace in text values.
- Checked the data (`results/wrangling_report.csv`): 159 raw rows, **0 missing values** and **0 duplicate rows**.
- Removed **1 row with a weight of 0 g**, which is physically impossible and therefore a data error, leaving **158 rows**.
- Species counts after cleaning: Perch 56, Bream 35, Roach 19, Pike 17, Smelt 14, Parkki 11, Whitefish 6.
- Flagged outliers with the 1.5 × IQR rule (Length1: 3, Length2: 3, Length3: 1, Weight: 3, Height: 0, Width: 0) but **kept** them, since they correspond to genuinely large fish rather than errors.
- Encoded `Species` with one-hot encoding and standardised the numeric features. Both steps live inside a scikit-learn `Pipeline`, so nothing is learned from the test data.
 
## 2. Exploratory data analysis
 
Figures: `weight_distribution.png`, `species_counts.png`, `weight_by_species.png`, `correlation.png`, `pairplot.png`. Summary statistics are in `results/summary_statistics.csv`.
 
**Target distribution.** Weight ranges from 5.9 g to 1,650 g with a mean of 400.8 g and a median of 281.5 g (standard deviation 357.7 g). Because the mean is well above the median, the distribution is right-skewed: most fish weigh under 250 g, with a long tail of heavy fish. `log(1 + Weight)` is far less skewed, though it is still not a normal shape because the small-fish group (mostly Smelt) forms its own bump at the low end (`weight_distribution.png`).
 
**Weight by species.** Species differ strongly (`weight_by_species.png`): Smelt are tiny (all well under 50 g), Roach and Parkki have medians of roughly 150 g, Bream are consistently heavy (median about 600 g), and Pike and Perch have the widest ranges, with Pike reaching 1,650 g. Because species sets the weight scale, species is kept as a one-hot encoded feature.
 
**Correlation.** All size measurements are strongly correlated with weight (`correlation.png`): Length1, Length2 and Length3 each have a correlation of 0.92, Width 0.89 and Height 0.72 (the weakest). The three lengths are correlated 0.99–1.00 with each other.
 
**Multicollinearity.** The three length columns are almost the same measurement, and Height and Width also move with overall fish size. Variance inflation factors (`results/vif.csv`):
 
| Feature | VIF |
|---|---|
| Length1 | 1677.7 |
| Length2 | 2082.4 |
| Length3 | 421.8 |
| Height | 14.6 |
| Width | 12.3 |
 
A VIF above 10 indicates serious multicollinearity. This makes the coefficients of plain linear models unstable and motivates regularised models (Ridge, Lasso, Elastic Net) and tree-based models.
 
**Non-linearity.** A fish's weight grows roughly with the cube of its size, so a straight line is a poor fit. This motivates the polynomial features and the log-transformed target used below.
 
## 3. Modelling
 
- **Split:** 80% train / 20% test, stratified by species, `random_state=42`.
- **Cross-validation:** 5-fold on the training set for all model selection. The test set is used only for the final evaluation.
- **Metrics:** R², RMSE (g) and MAE (g).
- **Models (13):** Linear Regression, Ridge, Lasso, Elastic Net, Polynomial (degree 2) Ridge, k-Nearest Neighbours, SVR (RBF), Decision Tree, Random Forest, Gradient Boosting, and log-target versions of Linear Regression, Ridge and Polynomial Ridge (a `TransformedTargetRegressor` with `log1p`).
- **Tuning:** grid search with 5-fold CV for Random Forest, Gradient Boosting, Polynomial Ridge (log target) and SVR.
 
### Results
 
Sorted by cross-validated RMSE (`results/model_comparison.csv`):
 
| Model | CV R² | CV RMSE (g) | Test R² | Test RMSE (g) |
|---|---|---|---|---|
| **Polynomial (deg 2) Ridge** | 0.972 | 54.3 | 0.988 | 47.2 |
| Gradient Boosting | 0.958 | 64.2 | 0.987 | 49.3 |
| Random Forest | 0.948 | 71.9 | 0.965 | 81.7 |
| Polynomial Ridge (log target) | 0.942 | 73.9 | 0.973 | 72.5 |
| Decision Tree | 0.925 | 88.7 | 0.980 | 61.4 |
| k-Nearest Neighbours | 0.924 | 88.8 | 0.870 | 158.0 |
| Ridge | 0.913 | 95.7 | 0.917 | 126.3 |
| Lasso | 0.909 | 96.9 | 0.925 | 120.1 |
| Linear Regression | 0.907 | 98.3 | 0.929 | 116.8 |
| SVR (RBF) | 0.896 | 100.5 | 0.733 | 226.8 |
| Elastic Net | 0.902 | 101.8 | 0.901 | 137.7 |
| Linear Regression (log target) | 0.881 | 109.2 | 0.443 | 327.5 |
| Ridge (log target) | 0.857 | 120.9 | 0.494 | 312.2 |
 
![Model comparison](figures/model_comparison.png)
 
**Best model by cross-validation: Polynomial (degree 2) Ridge**, with CV R² 0.972, CV RMSE 54.3 g, test R² 0.988 and test RMSE 47.2 g.
 
### Hyper-parameter tuning
 
Grid search results (`results/tuned_models.csv`):
 
| Model | Best parameters | CV RMSE (g) | Test R² | Test RMSE (g) |
|---|---|---|---|---|
| SVR (RBF) | C=1000, gamma=0.01 | 57.3 | 0.953 | 95.2 |
| Gradient Boosting | learning rate 0.1, max depth 2, 300 trees | 62.4 | 0.990 | 44.3 |
| Random Forest | max depth None, min samples leaf 1, 300 trees | 71.0 | 0.963 | 84.6 |
| Polynomial Ridge (log target) | alpha=10 | 72.5 | 0.945 | 103.2 |
 
`results/best_model.txt` reports the best of these four **tuned** models by CV RMSE, which is SVR. Polynomial (degree 2) Ridge was not part of the grid search, but its untuned CV RMSE (54.3 g) is already lower than every tuned model, so it is the best model overall.
 
![Diagnostics of the best tuned model (SVR)](figures/best_model_diagnostics.png)
 
**Residual analysis** (the diagnostic plot is for the best *tuned* model, SVR). Predictions are very close to the actual weights for most fish, and residuals stay within roughly ±50 g for fish predicted below about 550 g. The errors grow with weight: the two heaviest fish in the test set (about 1,600 g and 1,650 g) are under-predicted by roughly 420 g and 260 g. These two points account for most of the large RMSE of 95 g, because the training data contains very few fish of that size.
 
## 4. Discussion
 
- **Non-linear models win.** Polynomial and tree-based models clearly outperform plain linear models (CV R² of about 0.95–0.97 versus about 0.91), because weight grows with roughly the cube of size and a straight line underfits.
- **Regularisation matters with collinear features.** With VIF values in the thousands for the length columns, Ridge's L2 penalty keeps the polynomial model stable. Plain Linear Regression, Ridge, Lasso and Elastic Net, which cannot capture the curvature, have the highest CV errors (about 96–102 g RMSE).
- **The log transform did not help.** Log-target linear models reached only 0.44–0.49 test R². Converting predictions back from the log scale magnifies errors on the heaviest fish, so a good fit on the log scale does not translate into good errors in grams.
- **Test results are noisy.** The test set contains only around 32 fish, so a few large fish dominate RMSE and the ranking on the test set differs from cross-validation (for example, Decision Tree has test R² 0.980 but weaker CV scores, and SVR is strong in CV but weak on the test set). Cross-validation is therefore the more reliable guide for choosing a model.
- **Errors concentrate on the heaviest fish.** As the residual plot shows, the largest errors come from the few fish above about 1,500 g, where little training data exists.- **Limitations:** only 158 clean samples, with Whitefish (6), Parkki (11) and Smelt (14) having very few fish; a single random split with a test set of roughly 32 fish; no external validation data.
- **Possible improvements:** drop two of the three redundant length columns or use PCA, fit per-species models, and use repeated cross-validation for more stable estimates.
 
## Repository structure
 
```
data/        place Fish.csv here
src/         fish_weight_regression.py (full pipeline)
results/     metrics tables (generated)
figures/     plots (generated)
```
 