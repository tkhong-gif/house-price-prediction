"""Run the whole pipeline on AWS with one command.

A SageMaker Processing job downloads the county and places data, builds the features,
trains and evaluates (not the analysis stage), then shuts itself down. Only the feature table (no owner
names, addresses or deed numbers), the models and the reports are written to S3; the raw
county data stays inside the job and is deleted with it. When the job finishes, the Athena
tables are recreated from the files' headers. The job runs the last commit.

    uv run --extra aws python bin/run_on_aws.py --role ROLE_ARN [--bucket NAME]
    uv run --extra aws python bin/run_on_aws.py --tables-only   # Athena tables only
"""

import argparse
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGION = "us-east-1"
# ponytail: AWS's scikit-learn image for us-east-1, used only for its pip (uv installs
# Python 3.14 itself); another region needs that region's image URI.
IMAGE = "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
# New accounts may only have quota for ml.t3 processing instances (Service Quotas →
# SageMaker → "<type> for processing job usage"); ml.m5.2xlarge, if allowed, is about twice as fast.
INSTANCE_TYPE = "ml.t3.xlarge"
MAX_HOURS = 8  # about 1.5 hours on ml.m5.2xlarge, longer on ml.t3.xlarge; a stopped job uploads nothing
DATABASE = "house_price"

CODE_DIR = "/opt/ml/processing/input/code"
WORK_DIR = "/opt/ml/processing/work"
OUT_DIR = "/opt/ml/processing/output"
# Folder in the job -> S3 prefix. Nothing else leaves the job.
OUTPUTS = {
    "features": "features/",
    "models": "models/",
    "reports": "reports/",
    "training_metrics": "athena/training_metrics/",
}
# Athena table -> S3 prefix holding its one CSV file
TABLES = {"features": "features/", "training_metrics": "athena/training_metrics/"}

JOB_SCRIPT = f"""set -euo pipefail
mkdir -p {WORK_DIR} && tar xzf {CODE_DIR}/code.tar.gz -C {WORK_DIR} && cd {WORK_DIR}
export UV_CACHE_DIR={WORK_DIR}/.uv-cache UV_PYTHON_INSTALL_DIR={WORK_DIR}/.uv-python PYTHONUNBUFFERED=1
pip install --quiet uv
uv sync --locked --no-dev
uv run --no-sync python -m src.pipeline --only ingest,preprocess,features,train,evaluate
cp data/features/properties_features.csv {OUT_DIR}/features/
cp -r output/models/. {OUT_DIR}/models/
cp -r reports/. {OUT_DIR}/reports/
cp reports/training_metrics.csv {OUT_DIR}/training_metrics/
"""


def job_request(name, bucket, role, instance_type=INSTANCE_TYPE):
    """Arguments for sagemaker.create_processing_job."""
    s3 = f"s3://{bucket}/"
    return {
        "ProcessingJobName": name,
        "RoleArn": role,
        "AppSpecification": {"ImageUri": IMAGE, "ContainerEntrypoint": ["bash", f"{CODE_DIR}/job.sh"]},
        "ProcessingInputs": [{"InputName": "code", "S3Input": {
            "S3Uri": f"{s3}code/{name}/", "LocalPath": CODE_DIR, "S3DataType": "S3Prefix", "S3InputMode": "File"}}],
        "ProcessingOutputConfig": {"Outputs": [
            {"OutputName": folder, "S3Output": {
                "S3Uri": s3 + prefix, "LocalPath": f"{OUT_DIR}/{folder}", "S3UploadMode": "EndOfJob"}}
            for folder, prefix in OUTPUTS.items()]},
        "ProcessingResources": {"ClusterConfig": {
            "InstanceCount": 1, "InstanceType": instance_type, "VolumeSizeInGB": 30}},
        "StoppingCondition": {"MaxRuntimeInSeconds": MAX_HOURS * 3600},
    }


def table_ddl(table, columns, location):
    """CREATE TABLE for a CSV with a header row; every column is a string."""
    cols = ", ".join(f"`{c}` string" for c in columns)
    return (f"CREATE EXTERNAL TABLE {DATABASE}.{table} ({cols}) "
            "ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde' "
            f"LOCATION '{location}' TBLPROPERTIES ('skip.header.line.count'='1')")


def run_job(session, bucket, role, instance_type):
    """Upload the last commit, start the job and wait for it to finish."""
    s3, sm = session.client("s3"), session.client("sagemaker")
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=bucket)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, check=True).stdout
    if git("status", "--porcelain", "--untracked-files=no").strip():
        print("note: uncommitted changes are not uploaded; the job runs the last commit")
    name = time.strftime("house-price-%Y%m%d-%H%M%S")
    s3.put_object(Bucket=bucket, Key=f"code/{name}/code.tar.gz", Body=git("archive", "--format=tar.gz", "HEAD"))
    s3.put_object(Bucket=bucket, Key=f"code/{name}/job.sh", Body=JOB_SCRIPT.encode())
    sm.create_processing_job(**job_request(name, bucket, role, instance_type))
    print(f"started {name} (logs: CloudWatch /aws/sagemaker/ProcessingJobs). Waiting, 1.5-3 hours;\n"
          "Ctrl+C stops waiting, not the job. If you stop, run with --tables-only once it has finished.")
    while (job := sm.describe_processing_job(ProcessingJobName=name))["ProcessingJobStatus"] in ("InProgress", "Stopping"):
        time.sleep(60)
    if job["ProcessingJobStatus"] != "Completed":
        raise SystemExit(f"{name} {job['ProcessingJobStatus']}: {job.get('FailureReason', 'see the logs')}")


def run_query(athena, sql, bucket):
    """Run one Athena statement and wait for it."""
    qid = athena.start_query_execution(
        QueryString=sql, ResultConfiguration={"OutputLocation": f"s3://{bucket}/athena-results/"})["QueryExecutionId"]
    while (status := athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"])["State"] in ("QUEUED", "RUNNING"):
        time.sleep(1)
    if status["State"] != "SUCCEEDED":
        raise SystemExit(f"Athena: {status.get('StateChangeReason')}\n{sql}")


def create_tables(session, bucket):
    """Recreate each Athena table from its S3 file's header (dropping a table keeps its files)."""
    s3, athena = session.client("s3"), session.client("athena")
    run_query(athena, f"CREATE DATABASE IF NOT EXISTS {DATABASE}", bucket)
    for table, prefix in TABLES.items():
        files = s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents")
        if not files:
            raise SystemExit(f"no file under s3://{bucket}/{prefix} yet; run the job first")
        key = files[0]["Key"]
        columns = s3.get_object(Bucket=bucket, Key=key, Range="bytes=0-4095")["Body"].read().decode().splitlines()[0].split(",")
        run_query(athena, f"DROP TABLE IF EXISTS {DATABASE}.{table}", bucket)
        run_query(athena, table_ddl(table, columns, f"s3://{bucket}/{prefix}"), bucket)
        print(f"Athena table {DATABASE}.{table}: {len(columns)} columns")


def main():
    parser = argparse.ArgumentParser(description="Run the pipeline on SageMaker and set up the Athena tables.")
    parser.add_argument("--role", help="ARN of the SageMaker execution role (needed to start the job)")
    parser.add_argument("--bucket", help=f"S3 bucket (default: sagemaker-{REGION}-ACCOUNT_ID)")
    parser.add_argument("--instance-type", default=INSTANCE_TYPE, help=f"default {INSTANCE_TYPE}")
    parser.add_argument("--tables-only", action="store_true", help="only recreate the Athena tables")
    args = parser.parse_args()
    if not (args.role or args.tables_only):
        parser.error("--role is required to start the job")

    import boto3  # only this script needs it: uv run --extra aws
    session = boto3.Session(region_name=REGION)
    bucket = args.bucket or f"sagemaker-{REGION}-{session.client('sts').get_caller_identity()['Account']}"
    if not args.tables_only:
        run_job(session, bucket, args.role, args.instance_type)
    create_tables(session, bucket)


if __name__ == "__main__":
    main()
