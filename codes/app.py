import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report

# Update the MODEL_DIR path to go up one level from the codes folder
MODEL_DIR = os.path.join('..', 'deepcsat_model_assets')
MAX_SEQUENCE_LENGTH = 100

@st.cache_resource 
def load_all_assets():
    """Load the model and tokenizer only once when the app starts."""
    st.write("Loading DeepCSAT Model...")
    
    model = load_model(os.path.join(MODEL_DIR, 'deepcsat_ann.h5'), compile=False)
    
    with open(os.path.join(MODEL_DIR, 'tokenizer.pkl'), 'rb') as handle:
        tokenizer = pickle.load(handle)
        
    return model, tokenizer

model, tokenizer = load_all_assets()

def predict_csat(remarks, structured_features):
    """Prepares data and predicts CSAT score."""

    sequence = tokenizer.texts_to_sequences([remarks])
    X_text = pad_sequences(sequence, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
    
    STRUCTURED_SHAPE = model.input_shape[1][1] 
    X_structured_dummy = np.zeros((1, STRUCTURED_SHAPE), dtype=np.float32)
   
    X_structured_dummy[0, 0] = structured_features['Time_to_Respond_Hours'] 
    
    probabilities = model.predict({'text_input': X_text, 'structured_input': X_structured_dummy}, verbose=0)[0]
    
    predicted_index = np.argmax(probabilities)
    predicted_csat = predicted_index + 1
    
    return predicted_csat, probabilities

st.title("DeepCSAT Proactive Score Predictor 📊")
st.markdown("Enter customer details below to predict their satisfaction score (1-5).")

remarks = st.text_area("Customer Remarks/Transcript:", 
                       value="My package was delayed, and the item arrived broken. I need a full refund immediately.",
                       height=150)

st.sidebar.header("Key Structured Inputs")
time_to_respond = st.sidebar.number_input("Time to Respond (Hours)", min_value=0.1, max_value=24.0, value=3.5, step=0.1)
user_structured_input = pd.Series({'Time_to_Respond_Hours': time_to_respond})

if st.button("Predict CSAT Risk"):
    
    predicted_csat, probs = predict_csat(remarks, user_structured_input)
    
    st.metric(label="Predicted CSAT Score", value=f"CSAT {predicted_csat}")

    st.subheader("Probability Distribution")
    probs_df = pd.DataFrame({
        'CSAT Score': [1, 2, 3, 4, 5],
        'Probability': np.round(probs, 3)
    }).set_index('CSAT Score')
    
    st.bar_chart(probs_df)

    if predicted_csat <= 3:
        st.error("🚨 HIGH RISK: Escalate this ticket immediately to a supervisor for proactive intervention.")
    else:
        st.success("✅ LOW RISK: Proceed with standard support protocol.")