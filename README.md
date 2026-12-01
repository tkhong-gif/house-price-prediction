# Let Me Have a House

Estimates a home's assessed value in Mecklenburg County, NC, from public county data.

**Team:** Tam Khong, Eric Toan, Ethan Wan

## About

Give the model a house's size, bedrooms, bathrooms, age and location, and it estimates what the county values the house at. It is meant as a free reference price for buyers, sellers and homeowners checking their tax assessment.

- **Data:** the county's public parcel records (about 295,000 homes, valued in the county's 2023 revaluation) and nearby places such as schools, hospitals and fire stations from Overture Maps.
- **Models:** random forest and gradient boosting, trained on 80% of the homes and tested on the other 20%.
- **Runs serverless on AWS:** SageMaker runs the pipeline, S3 stores the data and models, and Athena queries them with SQL.

## Results

Tested on about 59,000 homes the model never saw:

| Model | Average error | R² |
|---|---|---|
| **Gradient boosting (best)** | **5.1%** | **0.96** |
| Random forest | 5.6% | 0.95 |
| Simple guess (size × area price per sq ft) | 16.7% | 0.80 |

- The best model is off by about 5% on average (about $27,900), three times better than the simple guess.
- The house itself (size, rooms, age) matters most. The area's price trend and location come next. Nearby schools and hospitals add little once location is known.
- Location can double the price: the same typical house is estimated at $694,000 in one part of Charlotte and $328,000 in another.
- Limitation: it predicts the 2023 assessed value, not today's sale price, and it is less accurate for the cheapest and most expensive homes.

## Run on your computer

Requires Python 3.14 or newer.

**1. Install**

```bash
git clone https://github.com/tkhong-gif/house-price-prediction.git
cd house-price-prediction
pip install uv
uv sync
```

**2. Quick demo (no download, about 2 minutes)**

```bash
uv run python -m src.pipeline --sample
```

**3. Full run (downloads the data and trains the models)**

```bash
uv run python -m src.pipeline --only ingest,preprocess,features,train,evaluate
```

To include the analysis (a few more hours), run `uv run python -m src.pipeline` instead.

**4. Estimate a house**

```bash
uv run python bin/predict_example.py                    # example house
uv run python bin/predict_example.py --parcel 4708227   # a real house, with its actual value
```

**5. Run the tests**

```bash
uv run pytest
```

## Run on AWS (serverless)

One command runs the whole pipeline on AWS. A SageMaker Processing job downloads the county and places data, builds the features, trains and evaluates, then shuts itself down (about 1.5 hours on `ml.m5.2xlarge`, longer on the default `ml.t3.xlarge`, which costs about $0.20 an hour). Only the feature table (no owner names, addresses or deed numbers), the models and the reports are saved to S3; the raw county data stays inside the job and is deleted with it. The script then creates the Athena tables over the S3 files. The job runs the last commit, not uncommitted changes.

**1. One-time setup**

- The AWS CLI signed in (`aws configure`) with region `us-east-1`.
- A SageMaker execution role (SageMaker AI → Role manager, or an existing one) that can read and write the S3 bucket. SageMaker's default role policies cover buckets whose names start with `sagemaker-`. Get its ARN with `aws iam get-role --role-name ROLE_NAME --query Role.Arn --output text`.
- Quota for the instance type: Service Quotas → Amazon SageMaker → "ml.t3.xlarge for processing job usage" must be at least 1. New accounts often have 0 for faster types such as `ml.m5.2xlarge`; request an increase there, then pass `--instance-type ml.m5.2xlarge`.

**2. Run**

```bash
uv run --extra aws python bin/run_on_aws.py --role ROLE_ARN
```

The bucket defaults to `sagemaker-us-east-1-ACCOUNT_ID` and is created if missing; `--bucket NAME` picks another. The script waits for the job, and Ctrl+C only stops waiting. Logs are in CloudWatch under `/aws/sagemaker/ProcessingJobs`. If you stopped waiting, run `uv run --extra aws python bin/run_on_aws.py --tables-only` once the job has finished.

**3. Query with Athena**

The database is `house_price`, with tables `features` and `training_metrics`. Every column is a string, so cast numbers. If the Athena query editor asks for a result location, use `s3://BUCKET/athena-results/`.

```sql
SELECT area, COUNT(*) AS houses,
       ROUND(APPROX_PERCENTILE(TRY_CAST(total_value AS double), 0.5)) AS median_value
FROM house_price.features
GROUP BY area ORDER BY median_value DESC;
```

**4. Estimate a house with the models from S3** (downloads about 2 GB)

```bash
aws s3 sync s3://BUCKET/models/ output/models/ --exclude "finetuned/*"
aws s3 cp s3://BUCKET/reports/training_metrics.csv reports/
uv run python bin/predict_example.py
```

## Contact

Tam Khong (tkhong@charlotte.edu), Eric Toan (ntoan@charlotte.edu, ngdtoan58@gmail.com), Ethan Wan (ewan@charlotte.edu)

## License and AI use

MIT License, see [LICENSE](LICENSE). How we used AI tools is described in [CLAUDE.md](CLAUDE.md).
