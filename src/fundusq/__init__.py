"""Retinal image quality grading, and the system that runs it."""

import os

# MLflow sends usage data unless this is set before it is loaded. This file always runs first.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_UV_AUTO_DETECT"] = "false"
os.environ["MLFLOW_LOG_UV_FILES"] = "false"
