# Predicting a dairy cow's 305-day yield at calving
Authors: Katriin Liivat & Triin Punab

Our motivation for this project was our unified interest in cows, which prompted us to choose this topic.

The goals were to firstly make a descriptive analysis in the form of graphs and finding correlations within data, and secondly to make a machine learning model prototype. 

Raw historical lactation records (2021–2024) across all cows are contained in the train.parquet file, which we used to train the models. Test.parquet contains unlabeled 2025 lactation records containing the same predictive features as train.parquet, reserved for final out-of-sample forecasting. The parity files divide the train subset into cows calving for the first time and cows, who have calved before, leaves relevant data for the parity group, drops identification and date features. **The main .ipynb file contains the end-to-end Python code for exploratory data analysis (correlation heatmap, scatter plots), feature preprocessing, time-based train/validation splitting, model training (Baseline, Lasso, Random Forest, LightGBM, and parity-specific CatBoost models), and RMSE evaluation.?**

## How to Repeat the Analysis
Environment Setup: Install Python 3 with pandas, numpy, matplotlib, seaborn, scikit-learn, lightgbm, and catboost, and place train.parquet, train_parity1.parquet, and train_parity2.parquet in the working directory.   

Exploratory Visualization: Load train.parquet to generate the correlation heatmap across numeric features and targets, along with regression scatter plots comparing prev_milk_305 and herd_avg_milk_305 against target_milk_305_kg (using a fixed random_state=42 sample of 5,000 rows).

Feature Engineering:Apply np.log1p() to herd size columns (herd_n_milking_cows and herd_n_cows_total) and drop the raw untransformed counts.Drop non-predictive identifiers (lact_id, id, herd_id, calving_date) and exclude target_fat_305_kg and target_protein_305_kg when predicting target_milk_305_kg.

For scikit-learn and LightGBM models on the full dataset, one-hot encode breed and calving_season (pd.get_dummies(..., drop_first=True)) and impute missing values (NaN) with -1. For CatBoost on train_parity1.parquet and train_parity2.parquet, pass breed and calving_season directly as strings via cat_features.

Time-Based Validation Split: Partition all datasets chronologically using calving_year <= 2023 for training and calving_year == 2024 for validation.Model Training & Evaluation:Train the benchmark models on the full 2021–2023 dataset (herd-average baseline, scaled Ridge, RandomForestRegressor, and LGBMRegressor) with fixed random seeds (42) and compute validation RMSE on 2024.

Train two separate CatBoostRegressor models (iterations=500, learning_rate=0.05, depth=6, early_stopping_rounds=50, random_seed=42) on train_parity1.parquet and train_parity2.parquet.   Concatenate the 2024 validation predictions from both CatBoost models and compute the combined RMSE to compare against the full-dataset benchmarks.

### Files in the repository
**IDS2026_HW07.ipynb:** First part of CRISP-DM.  

**piimatoodang.ipynb:** Seeing the correlations with the targets for the first 13 attributes in our original dataset. Attributes: 'lact_id', 'id', 'herd_id', 'calving_date', 'calving_year', 'parity', 'breed', 'age_at_calving_mo', 'calving_season', 'calving_month', 'has_prev_lact', 'prev_calving_interval', 'prev_dry_days'.  

**andmete_kohta_jagatud_README.md: ** The README we were provided with at first, from which we got familiar with our goals and data.

**tunnuste_moju_analüüs_2._pool_tunnustest.ipynb:** Seeing the correlations with the targets for the last 13 attributes in our original dataset. Attributes: 'prev_milk_305', 'prev_fat_305', 'prev_protein_305', 'prev_peak_milk', 'herd_avg_milk_305', 'herd_avg_fat_pct', 'herd_avg_protein_pct', 'herd_n_milking_cows', 'herd_avg_parity', 'herd_n_cows_total', 'spav', 'spav_reliability', 'has_ebv'.  

**esmane treenimise alus, treenimise failides muudetud.ipynb:** A file that was supposed to be the basis which we used to train models, but as we didn't split training data and validation data randomly into 80% and 20% parts, it is no longer accurate.  

**lõppmudel_ennustab_valideerimist.ipynb: ** Code for the final model, which predicts validation data. 

**Files ending in .cbm: ** Trained, hyperparameter-tuned CatBoost binary models for predicting 305-day milk, fat, and protein yields separately for first-calf heifers and multi-lactation cows. 

**CatBoost ja Lasso treenimine.ipynb:** Investigating different variations for CatBoost and Lasso regression models to decide which is better for the dataset at hand.  

**tulemused_piim_CatBoost_Lasso.json and tulemused_valk_CatBoost_Lasso.json:** Results files from 'Catboost ja Lasso treenimine.ipynb', which contain different models, which parameters they used, what were the MSE and RMSE for validation and test data. One of the files contains models that are predicting milk (piim) production and the other is for predicting protein (valk) production.  

**Files with IDS2026_HW10 in the name:** Homework 10 files in different states of readiness. This is the homework with the second part of CRISP-DM.

**Files ending with .parquet: ** The very first train and test sets we were provided with along with two train datasets divided into first-time lactating heifers and heifers, who've lactated before. 
