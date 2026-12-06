
import pickle
import numpy as np
import json
import os

def model_fn(model_dir):
    model_path = os.path.join(model_dir, 'medicine_model_compat.pkl')
    with open(model_path, 'rb') as f:
        bundle = pickle.load(f)
    return bundle

def input_fn(request_body, content_type='application/json'):
    data = json.loads(request_body)
    return data

def predict_fn(input_data, model_bundle):
    clf = model_bundle['model']
    le = model_bundle['label_encoder']
    all_symptoms = model_bundle['all_symptoms']
    
    symptoms = input_data.get('symptoms', [])
    input_vector = [1 if s in symptoms else 0 for s in all_symptoms]
    input_array = np.array(input_vector).reshape(1, -1)
    
    prediction = clf.predict(input_array)
    disease = le.inverse_transform(prediction)[0]
    return disease

def output_fn(prediction, accept='application/json'):
    return json.dumps(prediction), accept
