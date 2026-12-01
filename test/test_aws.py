"""Checks for bin/run_on_aws.py that need no AWS account."""

import subprocess

from bin import run_on_aws as aws


def test_job_writes_only_features_models_and_reports_to_s3():
    request = aws.job_request("job", "bucket", "role")
    uris = sorted(o["S3Output"]["S3Uri"] for o in request["ProcessingOutputConfig"]["Outputs"])
    assert uris == ["s3://bucket/athena/training_metrics/", "s3://bucket/features/",
                    "s3://bucket/models/", "s3://bucket/reports/"]
    copied = [line.split()[-2] for line in aws.JOB_SCRIPT.splitlines() if line.startswith("cp ")]
    assert copied == ["data/features/properties_features.csv", "output/models/.", "reports/.",
                      "reports/training_metrics.csv"]
    assert set(aws.TABLES.values()) <= set(aws.OUTPUTS.values())
    subprocess.run(["bash", "-n"], input=aws.JOB_SCRIPT, text=True, check=True)


def test_table_ddl():
    sql = aws.table_ddl("features", ["county", "parcel_id"], "s3://bucket/features/")
    assert sql.startswith("CREATE EXTERNAL TABLE house_price.features (`county` string, `parcel_id` string)")
    assert "LOCATION 's3://bucket/features/'" in sql and "'skip.header.line.count'='1'" in sql
