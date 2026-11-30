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

First, on your computer, build the feature table and upload it. The raw and processed county data (owner names, addresses) stay on your computer; the feature table is saved without addresses or deed numbers.

```bash
uv run python -m src.pipeline --only ingest,preprocess,features
B=s3://YOUR-BUCKET
aws s3 mb $B
aws s3 cp data/features/properties_features.csv $B/features/
```

**1. Create a SageMaker notebook instance**

- In SageMaker AI, go to **Notebook instances → Create**.
- Choose type `ml.m5.2xlarge` and a 50 GB volume.
- Under **Git repositories**, add `https://github.com/tkhong-gif/house-price-prediction.git`.
- Give its IAM role S3 and Athena access.

**2. Train from the feature table** (in JupyterLab, File → New → Terminal)

```bash
cd ~/SageMaker/house-price-prediction
pip install uv
uv sync
B=s3://YOUR-BUCKET
aws s3 cp $B/features/properties_features.csv data/features/
nohup uv run python -m src.pipeline --only train,evaluate > pipeline.log 2>&1 &
tail -f pipeline.log
```

Training takes about 75 minutes. Ctrl+C only stops watching the log; the run continues.

**3. Copy the results to S3**

```bash
B=s3://YOUR-BUCKET
aws s3 cp reports/training_metrics.csv $B/athena/training_metrics/
aws s3 sync output/models $B/models/ --exclude "demo/*"
aws s3 sync reports $B/reports/
```

**4. Query the data with Athena**

In the Athena query editor, set the query result location to `s3://YOUR-BUCKET/athena-results/`, then run these one at a time:

```sql
CREATE DATABASE IF NOT EXISTS house_price;
```

```sql
CREATE EXTERNAL TABLE house_price.features (
  county string, parcel_id string, situs_city string, sale_price string, sale_date string,
  land_value string, building_value string, total_value string, acreage string,
  land_use_class string, neighborhood_code string, year_built string, heated_area string,
  bedrooms string, bathrooms string, latitude string, longitude string,
  arms_length_sale string, area string, property_age string, price_per_sqft string,
  neighborhood_median_price_per_sqft string, neighborhood_sale_count string,
  price_momentum string, education_nearest_miles string, places_count string,
  health_care_share string, emergency_fire_miles string, emergency_police_miles string,
  emergency_medical_miles string, activity_share string
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
LOCATION 's3://YOUR-BUCKET/features/'
TBLPROPERTIES ('skip.header.line.count'='1');
```

```sql
CREATE EXTERNAL TABLE house_price.training_metrics (
  feature_set string, model string, rmse string, mae string, r2 string, mape string
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
LOCATION 's3://YOUR-BUCKET/athena/training_metrics/'
TBLPROPERTIES ('skip.header.line.count'='1');
```

Example query:

```sql
SELECT area, COUNT(*) AS houses,
       ROUND(APPROX_PERCENTILE(TRY_CAST(total_value AS double), 0.5)) AS median_value
FROM house_price.features
GROUP BY area ORDER BY median_value DESC;
```

**5. Estimate a house with the model from S3**

In the terminal, add the project as a notebook kernel:

```bash
uv run python -m ipykernel install --user --name hpp --display-name "hpp (3.14)"
```

Open a new notebook with the **hpp (3.14)** kernel and run:

```python
import os, subprocess
os.chdir("/home/ec2-user/SageMaker/house-price-prediction")
subprocess.run(["aws", "s3", "sync", "s3://YOUR-BUCKET/models/", "output/models/"], check=True)

from src.components import predict
print("best model:", predict.best_model_name())
print(f"estimate: ${predict.predict_total_value(predict.EXAMPLE_HOUSE):,.0f}")
```

**6. Stop the instance** when you are done: **Notebook instances → Actions → Stop**. After a restart, run `pip install uv`, `uv sync` and the kernel command again.

## Contact

Tam Khong (tkhong@charlotte.edu), Eric Toan (ntoan@charlotte.edu, ngdtoan58@gmail.com), Ethan Wan (ewan@charlotte.edu)

## License and AI use

MIT License, see [LICENSE](LICENSE). How we used AI tools is described in [CLAUDE.md](CLAUDE.md).
