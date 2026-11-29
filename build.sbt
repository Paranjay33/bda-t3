// Assignment 3 - Healthcare Disease Prediction Using Apache Spark MLlib
name         := "diabetes-prediction-mllib"
version      := "1.0"
scalaVersion := "2.13.17"

val sparkVersion = "4.1.0"

libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-core" % sparkVersion,
  "org.apache.spark" %% "spark-sql"   % sparkVersion,
  "org.apache.spark" %% "spark-mllib" % sparkVersion
)

// Hadoop 3.5.0 replaces Subject.getSubject (removed in Java 23+), so file I/O
// also works on Java 23/24/25. On Java 17/21 this override is harmless.
dependencyOverrides ++= Seq(
  "org.apache.hadoop" % "hadoop-client-api"     % "3.5.0",
  "org.apache.hadoop" % "hadoop-client-runtime" % "3.5.0"
)

// Run Spark in a separate JVM so the Spark UI / JVM flags work correctly
fork         := true
connectInput := true
outputStrategy := Some(StdoutOutput)   // print program output without sbt [info] prefix
Compile / run / mainClass := Some("DiabetesPrediction")

// JVM flags required by Spark on Java 17+
javaOptions ++= Seq(
  "-Xmx2g",
  "--add-opens=java.base/java.lang=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED",
  "--add-opens=java.base/java.io=ALL-UNNAMED",
  "--add-opens=java.base/java.net=ALL-UNNAMED",
  "--add-opens=java.base/java.nio=ALL-UNNAMED",
  "--add-opens=java.base/java.util=ALL-UNNAMED",
  "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED",
  "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.cs=ALL-UNNAMED",
  "--add-opens=java.base/sun.security.action=ALL-UNNAMED",
  "--add-opens=java.base/sun.util.calendar=ALL-UNNAMED",
  "-Djdk.reflect.useDirectMethodHandle=false"
)
