/*
 * ASSIGNMENT 3: Machine Learning Pipeline Using Spark MLlib
 * Title       : Healthcare Disease Prediction Using Apache Spark MLlib
 * Dataset     : Pima Indians Diabetes Dataset (768 patients, 8 medical features + Outcome)
 *
 * Run         : sbt run                 (normal run)
 *               sbt "run --hold 300"    (keeps the Spark UI at http://localhost:4040 open for 300 s)
 */

import java.io.{File, PrintWriter}

import org.apache.spark.ml.{Pipeline, PipelineModel, PipelineStage}
import org.apache.spark.ml.classification._
import org.apache.spark.ml.evaluation.{BinaryClassificationEvaluator, MulticlassClassificationEvaluator}
import org.apache.spark.ml.feature.{Imputer, StandardScaler, VectorAssembler}
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.ml.param.ParamMap
import org.apache.spark.ml.tuning.CrossValidator
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

object DiabetesPrediction {

  private var uiContext: org.apache.spark.SparkContext = _

  case class Result(model: String, accuracy: Double, precision: Double, recall: Double,
                    f1: Double, auc: Double, cvF1: Double, trainSec: Double, fitted: PipelineModel)

  private def banner(title: String): Unit = {
    if (uiContext != null) uiContext.setJobDescription(title.trim)   // label each task's jobs in the Spark UI
    println()
    println("=" * 90)
    println(s"  $title")
    println("=" * 90)
  }

  def main(args: Array[String]): Unit = {
    val holdSeconds = args.sliding(2).collectFirst { case Array("--hold", n) => n.toInt }.getOrElse(0)
    val dataPath    = args.sliding(2).collectFirst { case Array("--data", p) => p }.getOrElse("data/diabetes.csv")

    val spark = SparkSession.builder()
      .appName("Assignment3-DiabetesPrediction-MLlib")
      .master("local[4]")
      .config("spark.sql.shuffle.partitions", "8")
      .config("spark.ui.port", "4040")
      .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    uiContext = spark.sparkContext
    import spark.implicits._

    banner("SPARK APPLICATION STARTED")
    println(s"Spark version : ${spark.version}")
    println(s"Master        : ${spark.sparkContext.master}")
    println(s"Spark UI      : ${spark.sparkContext.uiWebUrl.getOrElse("n/a")}")

    // -------------------------------------------------------------------------
    // TASK 1 & 2: Load the Pima Indians Diabetes dataset into a DataFrame
    // -------------------------------------------------------------------------
    val featureCols = Array("Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age")
    val labelCol    = "Outcome"

    val rawDF = spark.read.option("header", "true").option("inferSchema", "true").csv(dataPath).cache()

    banner("TASK 2: Dataset loaded into a Spark DataFrame")
    rawDF.printSchema()
    println(s"Records : ${rawDF.count()} | Columns : ${rawDF.columns.length}")
    rawDF.show(10)
    println("Class distribution (target = Outcome):")
    rawDF.groupBy(labelCol).count().withColumn("percent", round($"count" * 100.0 / rawDF.count(), 2)).orderBy(labelCol).show()
    rawDF.describe(featureCols.toIndexedSeq: _*).show(truncate = false)

    // -------------------------------------------------------------------------
    // TASK 3: Data preprocessing
    // -------------------------------------------------------------------------
    banner("TASK 3: Data preprocessing")

    println("(a) Null values per column:")
    rawDF.select(rawDF.columns.map(c => sum(when(col(c).isNull, 1).otherwise(0)).alias(c)).toIndexedSeq: _*).show()

    // A value of 0 is medically impossible for these columns -> it is a hidden missing value
    val zeroInvalid = Array("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")
    println("(a) Invalid zero values (biologically impossible -> treated as missing):")
    rawDF.select(zeroInvalid.map(c => sum(when(col(c) === 0, 1).otherwise(0)).alias(c)).toIndexedSeq: _*).show()

    // (b) Handle missing values: cast to double, convert invalid 0 -> null.
    //     The nulls are later replaced by the column MEDIAN using the MLlib Imputer
    //     stage INSIDE the pipeline (so the median is learnt only from training data).
    var cleanDF = rawDF
    featureCols.foreach(c => cleanDF = cleanDF.withColumn(c, col(c).cast("double")))
    zeroInvalid.foreach(c => cleanDF = cleanDF.withColumn(c, when(col(c) === 0, lit(null).cast("double")).otherwise(col(c))))
    // repartition(4): spread the rows over 4 partitions so 4 tasks can train in parallel
    cleanDF = cleanDF.withColumn("label", col(labelCol).cast("double")).drop(labelCol).repartition(4).cache()

    println("(b) After converting invalid zeros to null (to be imputed with median):")
    cleanDF.select(zeroInvalid.map(c => sum(when(col(c).isNull, 1).otherwise(0)).alias(c)).toIndexedSeq: _*).show()

    println(s"(c) Input features (${featureCols.length}) : ${featureCols.mkString(", ")}")
    println(s"(c) Target class         : $labelCol (1 = diabetic, 0 = non-diabetic) -> renamed to 'label' (Double)")
    println("(d) MLlib format         : features -> one 'features' Vector column (VectorAssembler),")
    println("                           label    -> numeric Double column 'label'")

    // -------------------------------------------------------------------------
    // TASK 6: Split dataset into training and testing subsets (80 / 20)
    // -------------------------------------------------------------------------
    banner("TASK 6: Train / test split (80% / 20%, seed = 42)")
    val Array(trainDF, testDF) = cleanDF.randomSplit(Array(0.8, 0.2), seed = 42)
    trainDF.cache(); testDF.cache()
    println(s"Training records : ${trainDF.count()}")
    println(s"Testing records  : ${testDF.count()}")

    // -------------------------------------------------------------------------
    // TASK 4: ML pipeline stages
    //   Imputer -> VectorAssembler -> StandardScaler -> Classifier
    // -------------------------------------------------------------------------
    val imputedCols = featureCols.map(_ + "_imp")
    val imputer = new Imputer()
      .setInputCols(featureCols).setOutputCols(imputedCols).setStrategy("median")
    val assembler = new VectorAssembler()
      .setInputCols(imputedCols).setOutputCol("rawFeatures")
    val scaler = new StandardScaler()
      .setInputCol("rawFeatures").setOutputCol("features").setWithMean(true).setWithStd(true)
    val preprocessing: Array[PipelineStage] = Array(imputer, assembler, scaler)

    banner("TASK 4: Machine learning pipeline")
    println(
      """  [data/diabetes.csv] -> DataFrame -> (0 -> null cleaning)
        |      |
        |      v  Pipeline
        |  Stage 1  Imputer          : null -> column median            (Estimator -> Model)
        |  Stage 2  VectorAssembler  : 8 columns -> 'rawFeatures' Vector (Transformer)
        |  Stage 3  StandardScaler   : mean 0, std 1 -> 'features'      (Estimator -> Model)
        |  Stage 4  Classifier       : LR / DecisionTree / RandomForest  (Estimator -> Model)
        |      |
        |      v  PipelineModel.transform(test) -> prediction, probability -> Evaluators""".stripMargin)

    // Show what the preprocessing stages produce
    val prepModel = new Pipeline().setStages(preprocessing).fit(trainDF)
    println("\nSample of the MLlib-ready data (features vector + label):")
    prepModel.transform(trainDF).select("rawFeatures", "features", "label").show(5, truncate = 70)

    // -------------------------------------------------------------------------
    // TASK 5 & 7: Three classification algorithms - train and evaluate
    // -------------------------------------------------------------------------
    val classifiers: Seq[(String, PipelineStage)] = Seq(
      "Logistic Regression"      -> new LogisticRegression().setMaxIter(100).setRegParam(0.01),
      "Decision Tree Classifier" -> new DecisionTreeClassifier().setMaxDepth(5).setSeed(42),
      "Random Forest Classifier" -> new RandomForestClassifier().setNumTrees(100).setMaxDepth(6).setSeed(42)
    )

    def metric(name: String, pred: DataFrame): Double =
      new MulticlassClassificationEvaluator().setLabelCol("label").setPredictionCol("prediction")
        .setMetricName(name).evaluate(pred)

    val aucEval = new BinaryClassificationEvaluator().setLabelCol("label")
      .setRawPredictionCol("rawPrediction").setMetricName("areaUnderROC")

    val results = classifiers.map { case (name, clf) =>
      banner(s"TASK 7: Training & evaluating -> $name")
      val pipeline = new Pipeline().setStages(preprocessing :+ clf)
      val t0       = System.nanoTime()
      val model    = pipeline.fit(trainDF)
      val secs     = (System.nanoTime() - t0) / 1e9
      val pred     = model.transform(testDF).cache()

      println("Sample predictions on test data:")
      pred.select((featureCols.take(3).map(col) ++ Seq(col("label"), col("prediction"), col("probability"))).toIndexedSeq: _*)
        .show(5, truncate = false)

      println("Confusion matrix (rows = actual, columns = predicted):")
      pred.groupBy("label").pivot("prediction", Seq(0.0, 1.0)).count().na.fill(0)
        .orderBy("label").show()

      // 5-fold cross-validation on the TRAINING set: a more stable estimate than one test split
      val cvF1 = new CrossValidator().setEstimator(pipeline)
        .setEvaluator(new MulticlassClassificationEvaluator().setLabelCol("label").setMetricName("f1"))
        .setEstimatorParamMaps(Array(new ParamMap())).setNumFolds(5).setSeed(42).setParallelism(2)
        .fit(trainDF).avgMetrics.head

      val r = Result(name,
        accuracy  = metric("accuracy", pred),
        precision = metric("weightedPrecision", pred),
        recall    = metric("weightedRecall", pred),
        f1        = metric("f1", pred),
        auc       = aucEval.evaluate(pred),
        cvF1      = cvF1,
        trainSec  = secs,
        fitted    = model)
      println(f"Accuracy = ${r.accuracy}%.4f | Precision = ${r.precision}%.4f | Recall = ${r.recall}%.4f | F1 = ${r.f1}%.4f | AUC = ${r.auc}%.4f | 5-fold CV F1 = ${r.cvF1}%.4f | train time = $secs%.2f s")
      r
    }

    // -------------------------------------------------------------------------
    // TASK 8: Performance comparison table
    // -------------------------------------------------------------------------
    banner("TASK 8: Performance comparison (test set, weighted metrics)")
    val header = f"| ${"Model"}%-26s | ${"Accuracy"}%8s | ${"Precision"}%9s | ${"Recall"}%8s | ${"F1-score"}%8s | ${"AUC-ROC"}%8s | ${"CV-F1(5)"}%8s | ${"Train(s)"}%8s |"
    val line   = "+" + "-" * (header.length - 2) + "+"
    println(line); println(header); println(line)
    results.foreach { r =>
      println(f"| ${r.model}%-26s | ${r.accuracy}%8.4f | ${r.precision}%9.4f | ${r.recall}%8.4f | ${r.f1}%8.4f | ${r.auc}%8.4f | ${r.cvF1}%8.4f | ${r.trainSec}%8.2f |")
    }
    println(line)

    // Save comparison table as CSV (plain Java IO - no Hadoop/winutils needed on Windows)
    new File("output").mkdirs()
    val pw = new PrintWriter(new File("output/model_comparison.csv"))
    pw.println("Model,Accuracy,Precision,Recall,F1_Score,AUC_ROC,CV5_F1,Training_Time_s")
    results.foreach(r => pw.println(f"${r.model},${r.accuracy}%.4f,${r.precision}%.4f,${r.recall}%.4f,${r.f1}%.4f,${r.auc}%.4f,${r.cvF1}%.4f,${r.trainSec}%.2f"))
    pw.close()
    println("Saved -> output/model_comparison.csv")

    // -------------------------------------------------------------------------
    // TASK 9: Best performing model
    // -------------------------------------------------------------------------
    banner("TASK 9: Best-performing model")
    // Rank by the mean of test-set F1, cross-validated F1 and AUC so that one lucky split
    // test split (~20% of 768 patients) does not decide the winner on its own.
    val score = (r: Result) => (r.f1 + r.cvF1 + r.auc) / 3
    results.sortBy(r => -score(r)).foreach(r =>
      println(f"  ${r.model}%-26s combined score = ${score(r)}%.4f  (test F1 ${r.f1}%.4f, CV F1 ${r.cvF1}%.4f, AUC ${r.auc}%.4f)"))
    val best = results.maxBy(score)
    println()
    println(s"Best model : ${best.model}")
    println(f"  Accuracy ${best.accuracy * 100}%.2f%%, Precision ${best.precision}%.4f, Recall ${best.recall}%.4f, F1 ${best.f1}%.4f, AUC ${best.auc}%.4f")

    // Model interpretation: which features matter?
    results.find(_.model.startsWith("Random")).foreach { r =>
      val rf = r.fitted.stages.last.asInstanceOf[RandomForestClassificationModel]
      println("\nRandom Forest feature importances:")
      featureCols.zip(rf.featureImportances.toArray).sortBy(-_._2)
        .foreach { case (f, imp) => println(f"  $f%-26s $imp%.4f  ${"#" * (imp * 100).toInt}") }
    }
    results.find(_.model.startsWith("Logistic")).foreach { r =>
      val lr = r.fitted.stages.last.asInstanceOf[LogisticRegressionModel]
      println("\nLogistic Regression coefficients (on standardised features):")
      featureCols.zip(lr.coefficients.toArray).sortBy(x => -math.abs(x._2))
        .foreach { case (f, c) => println(f"  $f%-26s $c%+.4f") }
      println(f"  Intercept                  ${lr.intercept}%+.4f")
    }

    // -------------------------------------------------------------------------
    // TASK 10: Predict the diabetes status of NEW patient records
    // -------------------------------------------------------------------------
    banner(s"TASK 10: Predictions for new patient records using ${best.model}")
    val newPatients = Seq(
      ("P-001", 6.0, 160.0, 82.0, 35.0, 180.0, 36.2, 0.85, 52.0),
      ("P-002", 1.0,  89.0, 66.0, 23.0,  94.0, 22.1, 0.17, 24.0),
      ("P-003", 3.0, 128.0, 78.0,  0.0,   0.0, 31.5, 0.45, 40.0),  // missing skin/insulin -> imputed
      ("P-004", 0.0, 185.0, 70.0, 40.0, 300.0, 43.0, 1.20, 33.0),
      ("P-005", 2.0, 105.0, 72.0, 28.0, 110.0, 27.4, 0.29, 29.0),
      ("P-006", 9.0, 145.0, 88.0, 32.0, 150.0, 34.5, 0.60, 58.0)
    ).toDF(("Patient_ID" +: featureCols).toIndexedSeq: _*)

    var newDF = newPatients
    zeroInvalid.foreach(c => newDF = newDF.withColumn(c, when(col(c) === 0, lit(null).cast("double")).otherwise(col(c))))

    val probPositive = udf((v: Vector) => v(1))
    val predictions = best.fitted.transform(newDF)
      .withColumn("Diabetes_Probability", round(probPositive($"probability"), 4))
      .withColumn("Predicted_Status", when($"prediction" === 1.0, "DIABETIC").otherwise("NON-DIABETIC"))

    predictions.select("Patient_ID", "Glucose", "BMI", "Age", "Insulin", "Diabetes_Probability", "Predicted_Status")
      .show(truncate = false)

    println("Same patients scored by all three models (probability of diabetes):")
    val all = results.map { r =>
      r.model -> r.fitted.transform(newDF).select($"Patient_ID", probPositive($"probability").alias("p")).collect()
        .map(row => row.getString(0) -> row.getDouble(1)).toMap
    }
    println(f"${"Patient"}%-8s" + all.map(m => f" | ${m._1.split(" ").head}%-13s").mkString)
    newPatients.select("Patient_ID").as[String].collect().foreach { id =>
      println(f"$id%-8s" + all.map(m => f" | ${m._2(id)}%-13.4f").mkString)
    }

    // -------------------------------------------------------------------------
    // TASK 11: How Spark MLlib distributes the work
    // -------------------------------------------------------------------------
    banner("TASK 11: Distributed execution facts for this run")
    println(s"Training data partitions : ${trainDF.rdd.getNumPartitions}")
    println(s"Parallel task slots      : ${spark.sparkContext.defaultParallelism}")
    println(s"Total Spark jobs run     : ${spark.sparkContext.statusTracker.getJobIdsForGroup(null).length}")
    println("See README.md section 'How Spark MLlib supports distributed ML' for the explanation.")

    banner("APPLICATION FINISHED SUCCESSFULLY")
    if (holdSeconds > 0) {
      println(s"Holding Spark UI open at ${spark.sparkContext.uiWebUrl.getOrElse("")} for $holdSeconds seconds ...")
      Thread.sleep(holdSeconds * 1000L)
    }
    spark.stop()
  }
}
