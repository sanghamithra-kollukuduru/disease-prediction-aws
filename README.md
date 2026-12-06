# Disease Prediction and Medicine Recommendation on AWS

An end-to-end machine learning service built on AWS for my MSc module *Theory and Practice of Advanced AI Ecosystems* (University of Limerick, April 2026).

A user picks their symptoms in a Streamlit app. A Random Forest model predicts one of 41 diseases. The app then shows a commonly used medicine, a typical dosage, precautions and a short description. Every prediction is logged in DynamoDB, triggers an email through SNS and is monitored in CloudWatch.

> **Not medical advice.** This is a student project built on a small, clean educational dataset. The medicine and dosage table was put together for the project and has not been reviewed by a clinician. Please do not use it to make health decisions.

![Streamlit app predicting GERD](images/streamlit_result.png)

## Architecture

```mermaid
flowchart LR
    U[Streamlit app] -->|invoke| L[AWS Lambda<br/>MedicineRecommenderFunction]
    AG[API Gateway<br/>REST API, prod stage] -->|trigger| L
    S3[(S3 bucket<br/>CSVs + model .pkl files)] -->|loaded on cold start| L
    SM[SageMaker Studio<br/>training notebook] -->|writes model files| S3
    L -->|logs every prediction| D[(DynamoDB<br/>MedicinePredictions)]
    L -->|publishes| SNS[SNS topic]
    SNS --> E[Email alert]
    SNS --> Q[SQS queue]
    L -.->|logs and metrics| CW[CloudWatch]
```

Eight AWS services are used:

| Service | What it does here |
|---|---|
| **SageMaker** | Studio notebook for data preparation, training and evaluation |
| **S3** | Stores the dataset CSVs, the medicine table and the trained model files |
| **Lambda** | Loads the model from S3 on a cold start, runs the prediction, looks up the medicine, precautions and description, then logs and notifies |
| **API Gateway** | REST API (prod stage) that triggers the Lambda function |
| **DynamoDB** | Stores a record of every prediction (ID, timestamp, symptoms, disease, medicine, dosage, precautions) |
| **SNS** | Sends an email for each prediction and fans the message out to SQS |
| **SQS** | Queue for future downstream processing (subscribed to SNS, not consumed yet) |
| **CloudWatch** | Lambda logs and metrics (invocations, duration, errors) |

The Streamlit front end runs locally. In this version it calls the Lambda function directly with `boto3`. The API Gateway endpoint was deployed alongside it for other clients.

## Repository contents

```
notebooks/train_model.ipynb      Data preparation, training, evaluation, upload to S3, Lambda tests
src/lambda_function.py           Lambda handler (inference, lookups, DynamoDB, SNS)
src/app.py                       Streamlit front end
src/sagemaker_inference.py       Handler for a SageMaker endpoint I tried first (not used in the final system)
data/medicine_recommendation.csv Disease to medicine, dosage and type lookup table
images/                          Screenshots of the deployed system
```

## Data

I used the [Disease Symptom Description dataset](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset) from Kaggle (itachi9604, 2020). It has 4,920 rows, 41 diseases and up to 17 symptoms per row. The project also uses its `symptom_Description.csv` and `symptom_precaution.csv` files. The Kaggle files are not included here, so please download them from the link above.

Each row is turned into a binary vector over the 131 distinct symptoms (1 if the symptom is present). Disease names are label-encoded.

## Model and results

- Random Forest (`n_estimators=200`, `max_depth=10`, `random_state=42`)
- Stratified 80/20 split: 3,936 training rows and 984 test rows
- Test accuracy, precision, recall and F1 were all **1.00**

![Confusion matrix](images/confusion_matrix.png)

### Why the score is 100%, and why that is not impressive

A perfect score on a medical task should be questioned, so I looked into it after the module:

- **The test set is not really unseen.** The dataset has only 304 unique rows; the other 4,616 are exact copies. All 984 test rows also appear, identically, in the training set.
- **The task is easy even without duplicates.** With duplicates removed, 5-fold cross-validation still gives 100%. Each disease in this dataset has its own distinct group of symptoms, so the model is really learning a lookup table.
- **It does not handle realistic inputs well.** In the notebook, a hand-made mix of common symptoms (joint pain, vomiting, fatigue, high fever, headache) was predicted as *Paralysis (brain hemorrhage)*.

So the result says the dataset is clean and separable, not that the model would work on real patients. Real clinical data has overlapping symptoms, comorbidities and uncertain diagnoses. A useful model would need that kind of data, an evaluation split that guarantees unseen cases, and per-class metrics weighted by how serious each condition is.

The main value of this project for me was the engineering around the model, rather than the model itself.

## Deployed system

| | |
|---|---|
| ![Lambda](images/lambda_function.png) | ![API Gateway](images/api_gateway.png) |
| Lambda function with its API Gateway trigger | REST API |
| ![DynamoDB](images/dynamodb_predictions.png) | ![CloudWatch](images/cloudwatch_logs.png) |
| 50 logged predictions in DynamoDB | Lambda log streams in CloudWatch |
| ![S3](images/s3_bucket.png) | ![SNS email](images/sns_email.png) |
| S3 bucket | SNS email for a prediction |

Observed during testing: cold starts of about 2.75 s (including the model download from S3), warm calls under 0.5 s, and no Lambda errors across 50 test predictions.

## Running it yourself

1. Download the Kaggle CSVs. Upload them and `data/medicine_recommendation.csv` to an S3 bucket.
2. Run `notebooks/train_model.ipynb` (for example in SageMaker Studio) to train the model and write the `.pkl` files to `model/` in the bucket.
3. Create the Lambda function from `src/lambda_function.py` (Python 3.11):
   - Add a layer with scikit-learn and NumPy.
   - Set the `SNS_TOPIC_ARN` environment variable.
   - Give the role read access to the bucket and write access to the `MedicinePredictions` table.
   - Give the role `sns:Publish` on the topic.
4. Create the DynamoDB table `MedicinePredictions` with partition key `PredictionID` (string).
5. Run the front end with `streamlit run src/app.py`. It needs AWS credentials with permission to invoke the function.

The bucket name, region and table name are set at the top of `lambda_function.py`.

## What I would do next

- Train and evaluate on a larger, noisier dataset, using a split that guarantees unseen cases.
- Point the front end at the API Gateway endpoint instead of calling Lambda directly. Host the front end online rather than running it locally.
- Move the model behind a SageMaker endpoint with a model registry, so updates don't need a Lambda redeploy.
- For anything handling real patient data, add encryption with KMS, a VPC, least-privilege IAM and GDPR compliance.

## Author

Sanghamithra Reddy Kollukuduru, MSc Artificial Intelligence and Machine Learning, University of Limerick
