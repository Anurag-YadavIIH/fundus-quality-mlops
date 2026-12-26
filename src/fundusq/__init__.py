"""Retinal image quality grading, and the system that runs it."""

import os

# MLflow sends usage data unless this is set before it is loaded. This file always runs first.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
