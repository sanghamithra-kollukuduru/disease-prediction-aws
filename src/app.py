import streamlit as st
import boto3
import json

st.set_page_config(page_title="Medicine Recommender", page_icon="🩺", layout="wide")

st.title(" Medicine Recommender")
st.markdown("---")

st.subheader(" Select Symptoms")

# Checkboxes first
st.markdown("### Common Symptoms")
cols = st.columns(4)
selected = []

key_symptoms = [
    "itching", "skin_rash", "fever", "cough", "headache", "chest_pain",
    "fatigue", "vomiting", "diarrhoea", "joint_pain", "stomach_pain",
    "breathlessness", "high_fever", "chills", "swelling_joints",
    "yellow_urine", "yellowing_of_eyes", "weight_loss", "abdominal_pain",
]

for i, symptom in enumerate(key_symptoms):
    if cols[i % 4].checkbox(symptom.replace("_", " ").title(), key=f"sym_{i}"):
        selected.append(symptom)

# Custom input BELOW checkboxes
st.markdown("### ➕ Add Other Symptoms")
custom_input = st.text_area(
    "Enter additional symptoms (one per line, exact names):",
    placeholder="e.g., muscle_weakness\npatches_in_throat\nslurred_speech",
    height=150
)

if custom_input:
    custom_symptoms = [s.strip() for s in custom_input.split("\n") if s.strip()]
    selected.extend(custom_symptoms)

st.markdown("---")

if st.button("Diagnose", type="primary", use_container_width=True):
    if not selected:
        st.warning("Select or enter symptoms first")
    else:
        st.info(f"Using {len(selected)} symptoms")
        
        with st.spinner("Calling AWS Lambda..."):
            try:
                lambda_client = boto3.client("lambda", region_name="us-east-1")
                payload = {"body": json.dumps({"symptoms": selected})}
                
                response = lambda_client.invoke(
                    FunctionName="MedicineRecommenderFunction",
                    InvocationType="RequestResponse",
                    Payload=json.dumps(payload)
                )
                
                result = json.loads(response["Payload"].read().decode())
                body = json.loads(result["body"])
                
                st.success("Results")
                st.markdown("---")
                
                col1, col2 = st.columns([1,1])
                with col1:
                    st.markdown(f"### **Disease**")
                    st.markdown(f"**{body.get('predicted_disease', 'Unknown')}**")
                with col2:
                    st.markdown(f"###  **Medicine**")
                    st.markdown(f"**{body.get('medicine', 'Consult doctor')}**")
                
                st.markdown("###  **Dosage**")
                st.info(body.get("dosage", "Consult doctor"))
                
                st.markdown("### **Precautions**")
                precs = body.get("precautions", "").split(",")
                for prec in precs:
                    if prec.strip():
                        st.markdown(f"• {prec.strip()}")
                
                st.markdown("###  **Description**")
                st.caption(body.get("description", "No info"))
                
                st.caption("*Consult doctor always*")
                
            except Exception as e:
                st.error(f"{str(e)}")

st.markdown("---")