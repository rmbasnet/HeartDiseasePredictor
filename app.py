"""
Heart Disease Predictor - Streamlit Web App
Clean, professional UI for heart disease risk assessment.
"""
import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ──────────────────────────────────────────────
# Custom CSS - Clean, medical aesthetic
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Root variables */
    :root {
        --primary: #C44D53;
        --primary-dark: #9B3A3E;
        --bg: #FFF9ED;
        --card-bg: #FFFFFF;
        --text: #2D2D2D;
        --text-muted: #6B6B6B;
        --border: #E8DFD4;
        --success: #2E7D32;
        --warning: #E65100;
        --danger: #C62828;
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --primary: #E57373;
            --primary-dark: #EF5350;
            --bg: #1A1A2E;
            --card-bg: #16213E;
            --text: #E8E8E8;
            --text-muted: #A0A0A0;
            --border: #2A2A4A;
            --success: #66BB6A;
            --warning: #FFA726;
            --danger: #EF5350;
        }
    }

    .stApp {
        background-color: var(--bg);
        color: var(--text);
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 680px;
    }

    /* Typography */
    h1 {
        font-family: 'Inter', -apple-system, sans-serif;
        font-weight: 700;
        font-size: 2.5rem;
        line-height: 1.2;
        color: var(--text);
        margin-bottom: 0.25rem;
    }

    .subtitle {
        font-size: 1.1rem;
        color: var(--text-muted);
        margin-bottom: 2.5rem;
        font-weight: 400;
    }

    /* Cards */
    .input-card {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    .input-card h3 {
        font-size: 1rem;
        font-weight: 600;
        color: var(--text);
        margin: 0 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid var(--border);
    }

    /* Result cards */
    .result-card {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 2rem;
        margin-top: 1.5rem;
        text-align: center;
    }

    .risk-none { border-left: 4px solid var(--success); }
    .risk-low { border-left: 4px solid var(--warning); }
    .risk-high { border-left: 4px solid var(--danger); }

    .risk-label {
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .risk-desc {
        color: var(--text-muted);
        font-size: 1rem;
        line-height: 1.6;
    }

    .probability-bar {
        height: 8px;
        background: var(--border);
        border-radius: 4px;
        margin: 1rem 0;
        overflow: hidden;
    }

    .probability-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.6s ease;
    }

    /* Form elements */
    .stSelectbox > div > div {
        background-color: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 8px;
    }

    .stNumberInput > div > div > input {
        background-color: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 8px;
    }

    .stSlider > div > div > div > div {
        background-color: var(--card-bg);
    }

    /* Button */
    .stButton > button {
        width: 100%;
        background: var(--primary);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.875rem 1.5rem;
        font-size: 1rem;
        font-weight: 600;
        transition: background 0.2s, transform 0.1s;
    }

    .stButton > button:hover {
        background: var(--primary-dark);
    }

    .stButton > button:active {
        transform: scale(0.98);
    }

    /* Disclaimer */
    .disclaimer {
        font-size: 0.85rem;
        color: var(--text-muted);
        text-align: center;
        margin-top: 2rem;
        padding: 1rem;
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 8px;
        line-height: 1.5;
    }

    /* Section spacing */
    .section-divider {
        height: 1px;
        background: var(--border);
        margin: 1.5rem 0;
    }

    /* Label styling */
    label {
        font-weight: 500 !important;
        color: var(--text) !important;
    }

    /* Help text */
    .help-text {
        font-size: 0.8rem;
        color: var(--text-muted);
        margin-top: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Load Model
# ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        artifacts = joblib.load('heart_disease_model.pkl')
        return artifacts
    except FileNotFoundError:
        return None

artifacts = load_model()

if artifacts is None:
    st.error("❌ Model not found. Please run `python train_model.py` first.")
    st.stop()

model = artifacts['model']
label_encoders = artifacts['label_encoders']
feature_cols = artifacts['feature_cols']
categorical_cols = artifacts['categorical_cols']
numerical_cols = artifacts['numerical_cols']
target_names = artifacts['target_names']

# ──────────────────────────────────────────────
# Feature metadata for UI
# ──────────────────────────────────────────────
FEATURE_INFO = {
    'age': {
        'label': 'Age',
        'type': 'number',
        'min': 20, 'max': 100, 'default': 55,
        'help': 'Patient age in years'
    },
    'sex': {
        'label': 'Sex',
        'type': 'select',
        'options': ['Male', 'Female'],
        'help': 'Biological sex'
    },
    'cp': {
        'label': 'Chest Pain Type',
        'type': 'select',
        'options': ['Typical Angina', 'Atypical Angina', 'Non-anginal Pain', 'Asymptomatic'],
        'help': 'Type of chest pain experienced'
    },
    'trestbps': {
        'label': 'Resting Blood Pressure (mmHg)',
        'type': 'number',
        'min': 80, 'max': 200, 'default': 130,
        'help': 'Resting systolic blood pressure'
    },
    'chol': {
        'label': 'Serum Cholesterol (mg/dl)',
        'type': 'number',
        'min': 100, 'max': 600, 'default': 240,
        'help': 'Total cholesterol level'
    },
    'fbs': {
        'label': 'Fasting Blood Sugar > 120 mg/dl',
        'type': 'select',
        'options': ['No', 'Yes'],
        'help': 'Fasting blood sugar greater than 120 mg/dl'
    },
    'restecg': {
        'label': 'Resting ECG Results',
        'type': 'select',
        'options': ['Normal', 'ST-T Wave Abnormality', 'Left Ventricular Hypertrophy'],
        'help': 'Resting electrocardiographic results'
    },
    'thalach': {
        'label': 'Maximum Heart Rate Achieved',
        'type': 'number',
        'min': 60, 'max': 220, 'default': 150,
        'help': 'Maximum heart rate during exercise test'
    },
    'exang': {
        'label': 'Exercise Induced Angina',
        'type': 'select',
        'options': ['No', 'Yes'],
        'help': 'Chest pain induced by exercise'
    },
    'oldpeak': {
        'label': 'ST Depression (Oldpeak)',
        'type': 'number',
        'min': 0.0, 'max': 6.5, 'default': 1.0, 'step': 0.1,
        'help': 'ST depression induced by exercise relative to rest'
    },
    'slope': {
        'label': 'Slope of Peak Exercise ST Segment',
        'type': 'select',
        'options': ['Upsloping', 'Flat', 'Downsloping'],
        'help': 'Slope of the peak exercise ST segment'
    },
    'ca': {
        'label': 'Major Vessels Colored by Fluoroscopy',
        'type': 'select',
        'options': ['0', '1', '2', '3'],
        'help': 'Number of major vessels (0-3) colored by fluoroscopy'
    },
    'thal': {
        'label': 'Thalassemia',
        'type': 'select',
        'options': ['Normal', 'Fixed Defect', 'Reversible Defect'],
        'help': 'Thalassemia type from stress test'
    },
}

# ──────────────────────────────────────────────
# Input encoding helpers
# ──────────────────────────────────────────────
CP_MAP = {
    'Typical Angina': 0,
    'Atypical Angina': 1,
    'Non-anginal Pain': 2,
    'Asymptomatic': 3,
}

RESTECG_MAP = {
    'Normal': 0,
    'ST-T Wave Abnormality': 1,
    'Left Ventricular Hypertrophy': 2,
}

SLOPE_MAP = {
    'Upsloping': 0,
    'Flat': 1,
    'Downsloping': 2,
}

THAL_MAP = {
    'Normal': 1,
    'Fixed Defect': 2,
    'Reversible Defect': 3,
}

def encode_inputs(raw_inputs: dict) -> np.ndarray:
    """Convert user-friendly inputs to model-ready encoded array."""
    encoded = {}

    for col in feature_cols:
        val = raw_inputs[col]

        if col == 'sex':
            encoded[col] = 1 if val == 'Male' else 0
        elif col == 'cp':
            encoded[col] = CP_MAP[val]
        elif col == 'fbs':
            encoded[col] = 1 if val == 'Yes' else 0
        elif col == 'restecg':
            encoded[col] = RESTECG_MAP[val]
        elif col == 'exang':
            encoded[col] = 1 if val == 'Yes' else 0
        elif col == 'slope':
            encoded[col] = SLOPE_MAP[val]
        elif col == 'ca':
            encoded[col] = int(val)
        elif col == 'thal':
            encoded[col] = THAL_MAP[val]
        else:
            encoded[col] = float(val)

    # Return in correct feature order
    return np.array([[encoded[col] for col in feature_cols]])

# ──────────────────────────────────────────────
# UI Rendering
# ──────────────────────────────────────────────
def render_header():
    st.markdown('<h1>Heart Disease Predictor</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">Enter patient clinical data to assess heart disease risk. '
        'This tool uses a Random Forest model trained on clinical datasets.</p>',
        unsafe_allow_html=True
    )

def render_input_form():
    """Render the input form organized in logical sections."""
    inputs = {}

    # ─── Demographics ───
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<h3>👤 Demographics</h3>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        info = FEATURE_INFO['age']
        inputs['age'] = st.number_input(
            info['label'], min_value=info['min'], max_value=info['max'],
            value=info['default'], help=info['help']
        )
    with col2:
        info = FEATURE_INFO['sex']
        inputs['sex'] = st.selectbox(info['label'], info['options'], help=info['help'])

    st.markdown('</div>', unsafe_allow_html=True)

    # ─── Symptoms & History ───
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<h3>🩺 Symptoms & History</h3>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        info = FEATURE_INFO['cp']
        inputs['cp'] = st.selectbox(info['label'], info['options'], help=info['help'])
    with col2:
        info = FEATURE_INFO['exang']
        inputs['exang'] = st.selectbox(info['label'], info['options'], help=info['help'])

    info = FEATURE_INFO['fbs']
    inputs['fbs'] = st.selectbox(info['label'], info['options'], help=info['help'])

    st.markdown('</div>', unsafe_allow_html=True)

    # ─── Vitals & Labs ───
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<h3>📊 Vitals & Labs</h3>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        info = FEATURE_INFO['trestbps']
        inputs['trestbps'] = st.number_input(info['label'], min_value=info['min'], max_value=info['max'], value=info['default'], help=info['help'])
    with col2:
        info = FEATURE_INFO['chol']
        inputs['chol'] = st.number_input(info['label'], min_value=info['min'], max_value=info['max'], value=info['default'], help=info['help'])
    with col3:
        info = FEATURE_INFO['thalach']
        inputs['thalach'] = st.number_input(info['label'], min_value=info['min'], max_value=info['max'], value=info['default'], help=info['help'])

    st.markdown('</div>', unsafe_allow_html=True)

    # ─── Exercise Test Results ───
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<h3>🏃 Exercise Test Results</h3>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        info = FEATURE_INFO['oldpeak']
        inputs['oldpeak'] = st.number_input(info['label'], min_value=info['min'], max_value=info['max'], value=info['default'], step=info.get('step', 1), help=info['help'])
    with col2:
        info = FEATURE_INFO['slope']
        inputs['slope'] = st.selectbox(info['label'], info['options'], help=info['help'])

    col1, col2 = st.columns(2)
    with col1:
        info = FEATURE_INFO['restecg']
        inputs['restecg'] = st.selectbox(info['label'], info['options'], help=info['help'])
    with col2:
        info = FEATURE_INFO['ca']
        inputs['ca'] = st.selectbox(info['label'], info['options'], help=info['help'])

    st.markdown('</div>', unsafe_allow_html=True)

    # ─── Thalassemia ───
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown('<h3>🧬 Thalassemia</h3>', unsafe_allow_html=True)

    info = FEATURE_INFO['thal']
    inputs['thal'] = st.selectbox(info['label'], info['options'], help=info['help'])

    st.markdown('</div>', unsafe_allow_html=True)

    return inputs

def render_result(prediction: int, probabilities: np.ndarray):
    """Render prediction result with visual probability bar."""
    classes = list(model.classes_)
    prediction_index = classes.index(prediction)
    risk_class = ""
    risk_label = ""
    risk_desc = ""

    if prediction == 0:
        risk_class = "risk-none"
        risk_label = "No Heart Disease Detected"
        risk_desc = "The model predicts low likelihood of heart disease. Continue regular check-ups and maintain a healthy lifestyle."
        prob_color = "var(--success)"
    elif prediction <= 2:
        risk_class = "risk-low"
        risk_label = f"Mild Risk (Level {prediction})"
        risk_desc = "Some indicators suggest mild risk. Consult a cardiologist for further evaluation and preventive measures."
        prob_color = "var(--warning)"
    else:
        risk_class = "risk-high"
        risk_label = f"Elevated Risk (Level {prediction})"
        risk_desc = "Multiple indicators suggest significant risk. Please consult a healthcare professional promptly for comprehensive cardiac evaluation."
        prob_color = "var(--danger)"

    # Class 0 means no disease; all other class probabilities indicate disease.
    disease_prob = sum(
        probability for class_id, probability in zip(classes, probabilities)
        if class_id != 0
    ) * 100

    st.markdown(f'''
    <div class="result-card {risk_class}">
        <div class="risk-label" style="color: {prob_color};">{risk_label}</div>
        <div class="risk-desc">{risk_desc}</div>
        <div class="probability-bar">
            <div class="probability-fill" style="width: {disease_prob:.1f}%; background: {prob_color};"></div>
        </div>
        <div style="font-size: 0.9rem; color: var(--text-muted);">
            Model confidence: {probabilities[prediction_index]*100:.1f}% | Disease probability: {disease_prob:.1f}%
        </div>
    </div>
    ''', unsafe_allow_html=True)

    # Show all class probabilities
    with st.expander("View detailed class probabilities"):
        prob_df = pd.DataFrame({
            'Condition': [target_names.get(class_id, f"Class {class_id}") for class_id in classes],
            'Probability': [f"{probability*100:.1f}%" for probability in probabilities]
        })
        st.dataframe(prob_df, hide_index=True, use_container_width=True)

def render_disclaimer():
    st.markdown('''
    <div class="disclaimer">
        <strong>⚠️ Medical Disclaimer:</strong> This tool is for informational and educational purposes only.
        It does not constitute medical advice, diagnosis, or treatment.
        Always consult with a qualified healthcare professional for medical concerns.
        The model was trained on historical clinical data and may not generalize to all populations.
    </div>
    ''', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────
def main():
    render_header()

    inputs = render_input_form()

    # Predict button
    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🔍 Assess Risk", type="primary", use_container_width=True)

    if predict_clicked:
        with st.spinner("Analyzing..."):
            # Encode and predict
            X = encode_inputs(inputs)
            prediction = int(model.predict(X)[0])
            probabilities = model.predict_proba(X)[0]

        render_result(prediction, probabilities)

    render_disclaimer()

if __name__ == "__main__":
    main()