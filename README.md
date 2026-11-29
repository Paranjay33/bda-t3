# Assignment 3 – Healthcare Disease Prediction Using Apache Spark MLlib

**Course topic:** Machine Learning Pipeline using Spark MLlib
**Tech stack:** Scala 2.13 · Apache Spark 4.1.0 (Spark SQL + MLlib `spark.ml` API) · sbt 1.10

**Scenario:** A healthcare organisation wants to predict whether a patient is likely to have diabetes from medical attributes. It wants to use Spark MLlib to build a scalable prediction model.

---

## 1. Project structure

```
Assignment3_Diabetes_Prediction_MLlib/
├── build.sbt                                 # sbt build (spark-core, spark-sql, spark-mllib)
├── project/build.properties
├── src/main/scala/DiabetesPrediction.scala   # complete implementation (all 11 tasks)
├── data/diabetes.csv                         # Pima Indians Diabetes Dataset (768 rows, with header)
├── output/run_output.txt                     # full output of a real run
├── output/model_comparison.csv               # performance comparison table
└── screenshots/                              # Spark UI: jobs, stages, DAGs, SQL plans, executors
```

## 2. How to run

Prerequisites: **JDK 17 or newer** and **sbt**. Spark and MLlib are downloaded automatically.

```bash
cd Assignment3_Diabetes_Prediction_MLlib
sbt run                   # preprocess, train 3 models, evaluate, predict new patients
sbt "run --hold 300"      # also keeps the Spark UI open at http://localhost:4040
```

## 3. Dataset (Task 1)

**Pima Indians Diabetes Dataset**, originally from the National Institute of Diabetes and Digestive and Kidney Diseases (UCI repository).
* Source: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
* Raw CSV used: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv (a header row was added)
* **768 female patients** of Pima Indian heritage, aged 21+. 8 numeric features and 1 target.

| Feature | Meaning |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (2-h oral glucose tolerance test) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin-fold thickness (mm) |
| Insulin | 2-hour serum insulin (µU/ml) |
| BMI | Body-mass index (kg/m²) |
| DiabetesPedigreeFunction | Genetic likelihood score from family history |
| Age | Age in years |
| **Outcome (target)** | **1 = diabetic, 0 = non-diabetic**. 268 positive (34.9 %), 500 negative (65.1 %) |

## 4. Task-by-task mapping

| # | Task | Implementation |
|---|---|---|
| 2 | Load into a Spark DataFrame | `spark.read.option("header",true).option("inferSchema",true).csv(...)` |
| 3a | Identify missing / invalid values | null count per column, plus a count of **biologically impossible zeros** |
| 3b | Handle missing values | zeros → `null`, then the MLlib **`Imputer` (median)** inside the pipeline |
| 3c | Input features and target | 8 feature columns; `Outcome` → numeric `label` (Double) |
| 3d | Convert to MLlib format | `VectorAssembler` → single `features` vector column + `label` column |
| 4 | Pipeline | `Imputer → VectorAssembler → StandardScaler → Classifier` (`Pipeline` / `PipelineModel`) |
| 5 | 3 algorithms | `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier` (100 trees) |
| 6 | Train/test split | `randomSplit(Array(0.8, 0.2), seed = 42)` → 619 training / 149 test patients |
| 7 | Train and evaluate | `pipeline.fit(train)`, `model.transform(test)`, confusion matrix |
| 8 | Accuracy, Precision, Recall, F1 | `MulticlassClassificationEvaluator` (+ AUC with `BinaryClassificationEvaluator`, + 5-fold `CrossValidator` F1) |
| 9 | Best model | ranked by the mean of test F1, cross-validated F1 and AUC |
| 10 | Predict new patients | 6 new patient records → `bestModel.transform(newPatients)` |
| 11 | Distributed ML explanation | section 9 below |

## 5. Data preprocessing (Task 3)

* **True nulls:** none. The CSV has no empty cells.
* **Hidden missing values:** a value of **0** is medically impossible for these columns, so it means "not measured":

| Glucose | BloodPressure | SkinThickness | Insulin | BMI |
|---:|---:|---:|---:|---:|
| 5 | 35 | 227 | 374 | 11 |

* **Handling:** the zeros are replaced with `null`, and then the `Imputer` stage fills each null with the **median** of its column. The median is robust to the skewed Insulin and SkinThickness distributions. Because the Imputer is a stage *inside the pipeline*, the medians are learned **only from the training data**, which avoids data leakage. The same medians are then applied to the test set and to new patients.
* **Scaling:** `StandardScaler` (mean 0, std 1) puts all features on the same scale. Logistic Regression needs this, and it makes the LR coefficients comparable.

## 6. Machine learning pipeline (Task 4)

```
diabetes.csv ─► DataFrame ─► (0 → null) ─┐
                                         ▼
 ┌──────────────────────── Pipeline ───────────────────────────┐
 │ Imputer(median) ► VectorAssembler ► StandardScaler ► Model  │
 │  (Estimator)       (Transformer)      (Estimator)  (LR/DT/RF)│
 └──────────────────────────────────────────────────────────────┘
        fit(train) ─► PipelineModel ─► transform(test / new patients)
                                     ─► prediction, probability ─► Evaluators
```

## 7. Results (Tasks 7–9)

### Performance comparison table (test set, 149 patients; weighted metrics)

| Model | Accuracy | Precision | Recall | F1-score | AUC-ROC | 5-fold CV F1 | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7584 | 0.7552 | 0.7584 | 0.7354 | 0.8239 | 0.7551 | 5.77 |
| Decision Tree | 0.7181 | 0.7127 | 0.7181 | 0.7149 | 0.7024 | 0.7211 | 2.04 |
| **Random Forest** | **0.7651** | **0.7571** | **0.7651** | **0.7564** | **0.8314** | **0.7644** | 2.47 |

(LR's training time includes JVM/JIT warm-up, because it is trained first.)

### Confusion matrices (rows = actual, columns = predicted)

| | LR: pred 0 | LR: pred 1 | DT: pred 0 | DT: pred 1 | RF: pred 0 | RF: pred 1 |
|---|---:|---:|---:|---:|---:|---:|
| **actual 0** (non-diabetic) | 93 | 7 | 81 | 19 | 88 | 12 |
| **actual 1** (diabetic) | 29 | 20 | 23 | 26 | 23 | 26 |

### Best model: **Random Forest Classifier**

It has the highest accuracy (76.5 %), precision, recall, F1-score (0.756), AUC (0.831) **and** cross-validated F1 (0.764). That makes it the best model on every measure, not just on one lucky split.

### Most important features (Random Forest)

| Glucose | BMI | Age | Pedigree | Pregnancies | Insulin | SkinThickness | BloodPressure |
|---|---|---|---|---|---|---|---|
| 0.346 | 0.162 | 0.157 | 0.088 | 0.074 | 0.068 | 0.062 | 0.043 |

The Logistic Regression coefficients agree: Glucose (+1.08), BMI (+0.59), Pregnancies (+0.44) and Pedigree (+0.23) push the prediction towards *diabetic*.

## 8. Predictions for new patients (Task 10)

| Patient | Glucose | BMI | Age | Insulin | P(diabetes), RF | Prediction |
|---|---:|---:|---:|---:|---:|---|
| P-001 | 160 | 36.2 | 52 | 180 | 0.819 | **DIABETIC** |
| P-002 | 89 | 22.1 | 24 | 94 | 0.013 | NON-DIABETIC |
| P-003 | 128 | 31.5 | 40 | *missing → imputed* | 0.571 | **DIABETIC** (borderline) |
| P-004 | 185 | 43.0 | 33 | 300 | 0.788 | **DIABETIC** |
| P-005 | 105 | 27.4 | 29 | 110 | 0.144 | NON-DIABETIC |
| P-006 | 145 | 34.5 | 58 | 150 | 0.754 | **DIABETIC** |

P-003 had SkinThickness and Insulin missing (recorded as 0). The fitted pipeline imputed them automatically with the training medians, which shows that the same preprocessing is reused at prediction time.

### Brief interpretation of the results

* All three models reach about **72–77 % accuracy**. This is typical for the Pima dataset, which is small, has many missing measurements, and has overlapping classes.
* **Random Forest** performs best. It averages 100 decorrelated trees, so it captures non-linear interactions (for example, high glucose *and* high BMI) while reducing the overfitting that a single **Decision Tree** suffers from. The single tree has the lowest AUC (0.70) and is the least stable.
* **Logistic Regression** is close behind (AUC 0.82). It is the most interpretable model, but it is conservative: it found only 20 of 49 diabetics (recall on the positive class ≈ 41 %).
* RF and DT both catch 26 of 49 diabetics (≈ 53 %). RF raises fewer false alarms than DT (12 vs 19).
* **Glucose is by far the strongest predictor**, followed by BMI and Age. This matches medical knowledge.
* In a screening setting, missing a diabetic is worse than a false alarm. A practical next step would be to **lower the decision threshold** (e.g. 0.35), or weight the positive class, to raise recall. Tuning `numTrees` and `maxDepth` with `CrossValidator` and a parameter grid would also help.

## 9. How Spark MLlib supports distributed machine learning (Task 11)

1. **Data is distributed.** The DataFrame is split into **partitions** spread across the executors (4 partitions here, one per core). Every pipeline stage processes partitions **in parallel**, one task per partition.
2. **Transformers are embarrassingly parallel.** `VectorAssembler`, a fitted `StandardScaler`/`Imputer`, and `model.transform()` work row by row, so each executor handles its own partition independently. Scoring millions of new patients scales linearly with the number of executors.
3. **Estimators use distributed aggregations.** Fitting an estimator computes statistics with `treeAggregate`: each partition computes partial results locally, and only the small summaries are combined.
   * `Imputer` computes medians with distributed approximate quantiles.
   * `StandardScaler` computes mean and variance per partition, then merges them.
   * **Logistic Regression** runs the L-BFGS optimiser. In every iteration, each executor computes the **gradient and loss on its own partition**, and the driver sums the gradients and updates the weights. Only the small weight vector travels over the network, never the data.
   * **Decision Tree / Random Forest** bin each feature, and each executor builds **split statistics (histograms)** for its rows. These are aggregated to choose the best split for each node. A Random Forest grows many trees **at the same time**, each on a bootstrap sample.
4. **Pipelines.** A `Pipeline` chains all stages into one object. `fit()` produces a `PipelineModel` that applies *exactly* the same preprocessing to training, test and new data. The model can be saved with `model.write.save(...)` and reloaded by any Spark job.
5. **Lazy evaluation, caching and the DAG.** Every stage is turned into Spark jobs, stages and tasks. Here, 424 Spark jobs ran in total; see `screenshots/01_jobs_overview.png`. The training data is cached in memory with `.cache()`, because iterative algorithms read it many times. Caching is what makes Spark much faster than disk-based MapReduce for ML.
6. **Scalability.** The same code runs unchanged on a laptop (`local[4]`) or on a YARN or Kubernetes cluster with hundreds of executors. Only the `master` setting changes. Evaluation (`MulticlassClassificationEvaluator`) and model selection (`CrossValidator` with `setParallelism`) are distributed too.

## 10. Spark UI screenshots

| Screenshot | Shows |
|---|---|
| `01_jobs_overview.png` | All jobs, labelled by task, with the event timeline |
| `02_stages_overview.png` | Stages, tasks, shuffle sizes |
| `03_…` – `06_…` (`jobN_DAG_…`) | DAG visualisation of preprocessing, split, pipeline and model-training jobs |
| `07_stage…_DAG_and_tasks.png` | Stage DAG, task metrics, tasks per partition |
| `08_SQL_queries.png`, `…_physical_plan_DAG.png` | DataFrame query list and graphical physical plans |
| `12_storage.png` | Cached training/test DataFrames |
| `13_executors.png` | Executor resources and task counts |
