import json
import boto3
import pickle
import numpy as np
import io
import csv
import logging
from datetime import datetime
import uuid
import os

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3_client = boto3.client('s3')
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
sns_client = boto3.client('sns', region_name='us-east-1')

BUCKET_NAME = 'medicine-recommendation-project'
TABLE_NAME = 'MedicinePredictions'
# Set this as a Lambda environment variable, e.g. arn:aws:sns:us-east-1:<account-id>:medicine-alert-topic
SNS_TOPIC_ARN = os.environ['SNS_TOPIC_ARN']

disease_model = None
label_encoder = None
all_symptoms = None
precaution_map = {}
description_map = {}
medicine_map = {}

def load_resources():
    global disease_model, label_encoder, all_symptoms, precaution_map, description_map, medicine_map

    if disease_model is None:
        logger.info("Loading models from S3...")

        obj = s3_client.get_object(Bucket=BUCKET_NAME, Key='model/disease_model.pkl')
        disease_model = pickle.loads(obj['Body'].read())

        obj = s3_client.get_object(Bucket=BUCKET_NAME, Key='model/label_encoder.pkl')
        label_encoder = pickle.loads(obj['Body'].read())

        obj = s3_client.get_object(Bucket=BUCKET_NAME, Key='model/all_symptoms.pkl')
        all_symptoms = pickle.loads(obj['Body'].read())

        obj = s3_client.get_object(Bucket=BUCKET_NAME, Key='symptom_precaution.csv')
        reader = csv.DictReader(io.StringIO(obj['Body'].read().decode('utf-8')))
        for row in reader:
            disease = row['Disease'].strip().lower()
            precs = [row[f'Precaution_{i}'].strip() for i in range(1, 5) if row.get(f'Precaution_{i}', '').strip()]
            precaution_map[disease] = ', '.join(precs)

        obj = s3_client.get_object(Bucket=BUCKET_NAME, Key='symptom_Description.csv')
        reader = csv.DictReader(io.StringIO(obj['Body'].read().decode('utf-8')))
        for row in reader:
            disease = row['Disease'].strip().lower()
            description_map[disease] = row['Description'].strip()

        obj = s3_client.get_object(Bucket=BUCKET_NAME, Key='medicine_recommendation.csv')
        reader = csv.DictReader(io.StringIO(obj['Body'].read().decode('utf-8')))
        for row in reader:
            disease = row['Disease'].strip().lower()
            medicine_map[disease] = {
                'medicine': row['Medicine'].strip(),
                'dosage': row['Dosage'].strip(),
                'type': row['Type'].strip()
            }

        logger.info("All resources loaded successfully.")

def lambda_handler(event, context):
    try:
        load_resources()

        body = json.loads(event['body']) if isinstance(event.get('body'), str) else event.get('body', event)
        symptoms = body.get('symptoms', [])
        logger.info(f"Symptoms: {symptoms}")

        input_vector = np.array([[1 if s in symptoms else 0 for s in all_symptoms]])
        prediction_encoded = disease_model.predict(input_vector)[0]
        predicted_disease = label_encoder.inverse_transform([prediction_encoded])[0]

        key = predicted_disease.strip().lower()
        precautions = precaution_map.get(key, 'Consult a doctor')
        description = description_map.get(key, 'No description available')
        med_info = medicine_map.get(key, {
            'medicine': 'Consult a doctor',
            'dosage': 'As prescribed',
            'type': 'N/A'
        })

        logger.info(f"Disease: {predicted_disease}, Medicine: {med_info['medicine']}")

        table = dynamodb.Table(TABLE_NAME)
        table.put_item(Item={
            'PredictionID': str(uuid.uuid4()),
            'timestamp': datetime.utcnow().isoformat(),
            'symptoms': symptoms,
            'predicted_disease': predicted_disease,
            'medicine': med_info['medicine'],
            'dosage': med_info['dosage'],
            'precautions': precautions
        })

        sns_client.publish(
            TopicArn=SNS_TOPIC_ARN,
            Message=(f"New Prediction!\nSymptoms: {', '.join(symptoms)}\nDisease: {predicted_disease}\n"
                     f"Medicine: {med_info['medicine']}\nDosage: {med_info['dosage']}\nPrecautions: {precautions}"),
            Subject="Medicine Recommender - New Prediction"
        )

        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'predicted_disease': predicted_disease,
                'description': description,
                'medicine': med_info['medicine'],
                'dosage': med_info['dosage'],
                'medicine_type': med_info['type'],
                'precautions': precautions,
                'symptoms_received': symptoms
            })
        }

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }
