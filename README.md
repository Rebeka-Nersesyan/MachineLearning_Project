# MachineLearning_Project
# THE AI UNIVERSE: Structure and Adoption in the AI Ecosystem

A university Machine Learning project, suipervised by:
Varazdat Avetisyan, PhD  |   Varuzhan Baghdasaryan

It collects data from Hugging Face, GitHub, arXiv and scraped benchmark leaderboards, and uses machine learning to describe technological profiles in the AI ecosystem and to study which model characteristics are associated with adoption.

## Research question
How can machine learning, applied to integrated data from Hugging Face, GitHub, arXiv and benchmark leaderboards, uncover the underlying structure of the AI ecosystem, and how do technological profiles differ in adoption across creation cohorts at the time of collection?

1. **Structure:** which technological profiles exist? (clustering)
2. **Validity:** are the profiles stable and consistent with Hugging Face task labels?
3. **Adoption:** which model characteristics are associated with high downloads? (classification)

> The data is a single snapshot (collected 7 December 2026). Growth over time is not measured. Results are associations, not causes or forecasts.

## Problem statement
The AI ecosystem is spread across platforms: models on Hugging Face, code on GitHub, research on arXiv and performance on benchmark leaderboards. These sources are rarely analysed together, so it is hard to see which technological groups exist and which kinds of models become widely adopted. This project builds its own multi-source dataset and applies two ML tasks: **binary classification** (is a model in the top 25% of downloads within its task?) and **clustering** (which technological profiles exist?). Inputs are technology features of a model (task, library, size from the name, file format, licence, paper link, tags). Downloads, likes and the collection strategy are never used as features. Evaluation uses a time-based split, F1 as the main metric, and silhouette, stability and agreement with task labels for the clusters.

## Data (collected 7 December 2026)
| Source | Method | Raw rows | Unique rows after cleaning |
|---|---|---|---|
| Hugging Face models | API | 9,718 | 9,607 |
| Hugging Face Spaces | API | 1,000 | 1,000 |
| GitHub repositories | API | 4,000 | 3,361 |
| arXiv publications | API | 3,500 | 2,889 |
| Benchmark leaderboard evaluations | Selenium dynamic scraping | 232 | 221 |
| **Total** | | **18,450** | **about 17,078** |

Several collection strategies were used (popular, recent, per task, per topic), so the sample is **not** a random sample of Hugging Face. Raw files are verified with SHA-256 hashes in `dataset_manifest.json`.

**Web scraping.** Selenium (headless Chrome) opens Hugging Face dataset pages, clicks "Show all N models" and extracts leaderboard rows (rank, score, asterisk flag, details flag, source link). Safeguards: `huggingface.co` only, 5 s delay, downloads blocked, timeouts and status logging, raw samples saved.

**Integration (honest coverage).** Models are joined with arXiv through the `arxiv:` tag: 3,290 models (34.2%) carry the tag, but only 15 of them match a record in the collected arXiv table (the arXiv collection was topic-based, not driven by model tags). Paper metadata features are therefore almost empty, and the paper signal used by the models is mainly the tag flag. Scraped benchmarks match models by id: 46 of 221 scraped rows (20.8%) match a model in the model table, which covers 26 models (0.3% of all models). Spaces, GitHub and arXiv are analysed at ecosystem level (dates, categories), not linked row by row.

## Project structure
```
ML_Project/
  notebooks/
    01_data_collection.ipynb           # APIs, Selenium scraping, manifest
    02_data_preprocessing.ipynb        # audit, cleaning, preprocessing, EDA, features
    Notebook3_machine_learning.ipynb   # classification, clustering, joblib
  data/raw/  data/processed/           # raw JSON + manifest, clean tables and feature table
  results/figures/  results/tables/    # 29 figures, cleaning log, comparison tables
  models/                              # saved joblib pipelines + model_info.json
  documentation/                       # feature dictionary, scraping notes, requirements
  report/                              # technical report and presentation
```

## Pipeline
1. **Collection:** four APIs plus Selenium scraping, raw JSON saved first, integrity manifest.
2. **Audit and cleaning:** no exact duplicates (every record has its own timestamp) but repeated entities (kept the latest snapshot, all snapshots saved); dates and numbers converted; text trimmed; arXiv ids normalised; nested fields flattened; tags parsed into columns; scraped scores parsed; missing task and library filled with "unknown" plus indicator columns; download outliers kept (real popular models) and log-transformed. Every problem is in `results/tables/cleaning_log.csv`.
3. **Preprocessing:** joins as described above. Target `is_success` = top 25% of downloads inside the task (global ranking for tasks with fewer than 30 models). Models younger than 30 days are excluded from the modelling set (9,607 to 8,268 models).
4. **EDA:** univariate, bivariate and multivariate analysis, ecosystem and cohort plots, a sampling-bias check.
5. **Feature engineering:** features from tags and model names (name-based features are proxies).
6. **Classification:** time-based split, imputation, scaling and encoding inside a Pipeline (fitted on training data only), class weights, 6 models plus a baseline, validation tuning, 4-fold TimeSeriesSplit cross-validation, F1 as the main metric with precision, recall, ROC-AUC and the confusion matrix. The test set is used once.
7. **Interpretation:** permutation importance, logistic coefficients, tree rules, error analysis, ablations.
8. **Clustering:** KMeans on technology features only, k chosen by silhouette, PCA for plotting, stability across seeds, agreement with task labels, cohorts and adoption by profile.
9. **Persistence:** final pipelines saved with `joblib` and reloaded for verification.

## Results

### Classification (adoption)
| Split | Models | Created | High-adoption share |
|---|---|---|---|
| Train | 4,960 | 2022-03-02 to 2024-12-31 | 23.2% |
| Validation | 1,654 | 2025-01-02 to 2026-03-30 | 30.5% |
| Test | 1,654 | 2026-03-30 to 2026-11-07 | 28.3% |

| Model (test set) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always "not successful") | 0.717 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Gradient Boosting** | 0.498 | 0.343 | 0.848 | **0.489** | **0.674** |

- **Best classifier:** Gradient Boosting, selected by validation F1, cross-validation F1 (0.478) and the train-validation gap. On validation it scored F1 0.512 and ROC-AUC 0.684, close to the test result, so there is no sign of overfitting to the validation set.
- **Model comparison:** five of the six models perform similarly on validation (F1 0.485-0.512, ROC-AUC 0.62-0.685). Logistic Regression is almost as good (F1 0.500, ROC-AUC 0.679) with the smallest generalisation gap, and k-Nearest Neighbors is the weakest (F1 0.345). Differences between the top models are small and were not tested statistically.
- **Reading the numbers:** the signal is real but modest. A model that predicts every model as successful gets F1 of about 0.44 on the test set, so the gain in F1 is small, while ROC-AUC 0.674 (0.5 = chance) shows a modest ranking ability. Accuracy is below the baseline's because the model flags many models as successful (recall 0.85, precision 0.34), which is why F1 is the main metric.
- **Most important characteristics** (permutation importance on validation, drop in F1): number of tags (0.035), GGUF format (0.032), linked arXiv paper (0.028), model name length (0.022), library (0.012), task (0.007), number of datasets (0.006), licence (0.004). Model age and paper category contribute almost nothing. The top four overlap within their error bars, so their order is not firm. Importance shows what the model relies on, not the direction of an effect, and tags and name length are proxies for how well a model is documented and named.
- **Ablation (validation):** adding the scraped benchmark features did not change the result (F1 0.512, ROC-AUC 0.684), because only 26 models appear in a scraped leaderboard. Removing `age_days` lowered F1 slightly (0.512 to 0.499), so the result does not depend on model age. Removing the paper features left F1 almost unchanged (0.510) but lowered ROC-AUC (0.684 to 0.668); this group is mainly the arXiv-tag flag. Differences are small and come from a single run.

### Technological profiles (clustering)
- KMeans on technology features only (no downloads, no age): **7** clusters (k chosen by silhouette among 3-8; k=2 scored higher, 0.554, but is too coarse to describe profiles), silhouette **0.343**.
- Stability across 5 random seeds (adjusted Rand index): mean **0.531**, minimum **0.288**, so the profiles are moderately stable and are descriptive summaries.
- Agreement with Hugging Face task labels is low (ARI **-0.086**, NMI **0.077**): the profiles cut across task categories and are shaped by format, size and derivation.
- Two clusters are tiny outlier groups (3 and 4 models, one with extreme parsed model sizes) and are not interpreted. Five profiles cover 99.9% of the models:

| Profile | Models | Description | Success rate |
|---|---|---|---|
| Established original models | 5,542 | no base model, median age about 3.5 years | 24% |
| Recent fine-tuned derivatives | 1,784 | all derived from a base model, median age 306 days | 26% |
| Older small models | 446 | smallest median size (4B), oldest (1,476 days) | 24% |
| Recent quantized derivatives | 380 | 83% quantized, 86% derived, youngest (176 days) | **52%** |
| Instruction-tuned models | 109 | all instruct/chat names, 56% link a paper | 39% |

- **Adoption by profile:** recent quantized derivatives have the highest success rate (52% against about 26% overall), which agrees with GGUF being the second most important feature.
- **Cohorts:** by median age, the quantized and derived profiles are the youngest (176 and 306 days) and the original and older models the oldest (1,290 and 1,476 days), so the recent part of this sample contains more derived and quantized models.

> All results describe associations in one snapshot of a non-random sample. They are not causes and not forecasts.

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib requests beautifulsoup4 selenium tqdm defusedxml jupyter
```
Chrome and a matching driver are needed for the scraping part. Run the notebooks in order with Restart & Run All.

Using a saved model:
```python
import joblib
model = joblib.load("models/best_classifier.joblib")
predictions = model.predict(new_models[features])   # raw feature values, same columns as training
```
Use the scikit-learn version recorded in `models/model_info.json`, and only load files from a trusted source.

## Limitations
- One snapshot: no growth is observed, only cohort differences at collection time.
- The sample mixes popular, recent and per-task pulls and is not representative of all of Hugging Face.
- Join coverage is low: 15 models match an arXiv record and 26 appear in a scraped leaderboard.
- Size, instruct and quantized flags come from model names (proxies).
- The Spaces API did not return runtime information.
- The high-adoption share differs between periods (23.2%, 30.5%, 28.3%); the label is a rank inside the sample, and downloads are a snapshot value.
- Clusters are moderately stable, two are tiny, and extreme parsed sizes affect clustering.
- The scraped benchmark sample is small, so those features had no effect on the model.

## Future work
A second snapshot of the same models for real growth analysis, scraping model pages for additional dynamic fields, collecting arXiv records by the ids found in model tags, linking GitHub repositories through model cards, log-scaling model size for clustering, and repeated time-based validation folds.

## Ethics and responsible collection
Public data only, rate limits respected, a trusted-host whitelist and delays for scraping, no personal data analysed. Check each site's terms before reusing the collection code.

## Author
Rebeka Nersesyan
French University in Armenia, 
Course: Algorithms & Programming Languages (Machine Learning) 
Supervisors: Varazdat Avetisyan, PhD  | Varuzhan Baghdasaryan
December 2026.
