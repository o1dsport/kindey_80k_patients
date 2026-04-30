import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

# ------------------------------------------------------------------------------
# 1. SETUP AND CONFIG
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="CKD Prediction Dashboard",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a premium "glassmorphism" & modern dark theme
st.markdown("""
<style>
    /* Global styling */
    body, .stApp {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        color: #e0e0e0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide Streamlit header & footer */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Title styling */
    .main-title {
        font-size: 3.5rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #00C9FF, #92FE9D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
        padding-top: 2rem;
    }
    .sub-title {
        text-align: center;
        font-size: 1.2rem;
        color: #A0AAB2;
        margin-bottom: 3rem;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: rgba(255,255,255,0.05);
        border-radius: 8px 8px 0px 0px;
        padding: 10px 20px;
        border: 1px solid rgba(255,255,255,0.1);
        border-bottom: none;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(255, 255, 255, 0.15) !important;
        border-bottom: 2px solid #00C9FF !important;
    }

    /* Metric cards (Glassmorphism) */
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    }
    
    /* Buttons */
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        color: #0f2027;
        font-weight: bold;
        font-size: 1.2rem;
        border: none;
        padding: 12px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0, 201, 255, 0.4);
    }
    
    /* Result box styling */
    .result-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin-top: 20px;
        backdrop-filter: blur(10px);
    }
    .result-danger {
        background: rgba(255, 75, 75, 0.15);
        border: 2px solid #ff4b4b;
        color: #ffb4b4;
    }
    .result-success {
        background: rgba(43, 204, 113, 0.15);
        border: 2px solid #2bcc71;
        color: #a8f0c6;
    }
    
    /* Glass containers */
    .glass-container {
        background: rgba(255,255,255,0.02); 
        padding: 30px; 
        border-radius: 15px; 
        border: 1px solid rgba(255,255,255,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 2. DATA & MODEL LOADING
# ------------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("xgb_model.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("Chronickidneydiseases.csv")
    df['Diagnosis_Label'] = df['Diagnosis'].map({1: 'CKD', 0: 'Healthy'})
    return df

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file 'xgb_model.pkl' not found. Please train the model first.")
    st.stop()

df = load_data()

# ------------------------------------------------------------------------------
# 3. HEADER
# ------------------------------------------------------------------------------
st.markdown('<div class="main-title">NephroAI Diagnostics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Advanced Chronic Kidney Disease Analysis & Prediction</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 4. TABS
# ------------------------------------------------------------------------------
tab1, tab2 = st.tabs(["📊 Data Insights & Analytics", "🔮 Patient Prediction"])

# Global Colors
COLOR_CKD = "#FF4B4B"
COLOR_HEALTHY = "#00C9FF"
COLOR_USER = "#E6A522"
PLOT_BG = "rgba(0,0,0,0)"

# --- TAB 1: INSIGHTS ---
with tab1:
    st.markdown("### 📈 Population Overview")
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    total_patients = len(df)
    ckd_patients = len(df[df['Diagnosis'] == 1])
    non_ckd_patients = len(df[df['Diagnosis'] == 0])
    ckd_prev = (ckd_patients / total_patients) * 100
    
    col1.metric("Total Patients Analyzed", f"{total_patients:,}")
    col2.metric("CKD Diagnosed", f"{ckd_patients:,}")
    col3.metric("Prevalence Rate", f"{ckd_prev:.1f}%")
    
    st.markdown("---")
    
    # Sub-tabs for better organization
    sub_tab1, sub_tab2, sub_tab3, sub_tab4 = st.tabs([
        "Overview", "Demographics", "Clinical & Symptoms", "Model Explainability"
    ])
    
    sample_df = df.sample(n=min(5000, len(df)), random_state=42)

    with sub_tab1:
        colA, colB = st.columns(2)
        with colA:
            st.markdown("#### Diagnosis Distribution")
            fig1 = px.pie(
                values=[ckd_patients, non_ckd_patients], 
                names=["CKD", "Healthy"],
                color_discrete_sequence=[COLOR_CKD, COLOR_HEALTHY],
                hole=0.4
            )
            fig1.update_layout(paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, font_color="white")
            st.plotly_chart(fig1, use_container_width=True)
            
        with colB:
            st.markdown("#### GFR vs Serum Creatinine")
            fig2 = px.scatter(
                sample_df, x="GFR", y="SerumCreatinine", color="Diagnosis_Label",
                color_discrete_map={"CKD": COLOR_CKD, "Healthy": COLOR_HEALTHY},
                opacity=0.6,
                labels={"GFR": "Glomerular Filtration Rate (GFR)", "SerumCreatinine": "Serum Creatinine"}
            )
            fig2.update_layout(paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, font_color="white")
            st.plotly_chart(fig2, use_container_width=True)

    with sub_tab2:
        st.markdown("#### Demographic Risk Breakdown")
        colA, colB = st.columns(2)
        with colA:
            fig_age = px.violin(
                sample_df, y="Age", x="Diagnosis_Label", color="Diagnosis_Label",
                box=True, points="all",
                color_discrete_map={"CKD": COLOR_CKD, "Healthy": COLOR_HEALTHY},
                title="Age Distribution"
            )
            fig_age.update_layout(paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, font_color="white", showlegend=False)
            st.plotly_chart(fig_age, use_container_width=True)
        with colB:
            fig_bmi = px.violin(
                sample_df, y="BMI", x="Diagnosis_Label", color="Diagnosis_Label",
                box=True, points="all",
                color_discrete_map={"CKD": COLOR_CKD, "Healthy": COLOR_HEALTHY},
                title="BMI Distribution"
            )
            fig_bmi.update_layout(paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, font_color="white", showlegend=False)
            st.plotly_chart(fig_bmi, use_container_width=True)
            
        st.markdown("#### Socioeconomic Trends")
        socio_counts = df.groupby(['SocioeconomicStatus', 'Diagnosis_Label']).size().reset_index(name='Count')
        fig_socio = px.bar(
            socio_counts, x="SocioeconomicStatus", y="Count", color="Diagnosis_Label",
            barmode="group",
            color_discrete_map={"CKD": COLOR_CKD, "Healthy": COLOR_HEALTHY},
        )
        fig_socio.update_layout(paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, font_color="white")
        st.plotly_chart(fig_socio, use_container_width=True)

    with sub_tab3:
        st.markdown("#### Comorbidities & Symptoms Analysis")
        colA, colB = st.columns(2)
        with colA:
            st.markdown("##### Blood Pressure Mapping")
            fig_bp = px.scatter(
                sample_df, x="DiastolicBP", y="SystolicBP", color="Diagnosis_Label",
                color_discrete_map={"CKD": COLOR_CKD, "Healthy": COLOR_HEALTHY},
                opacity=0.6,
                marginal_x="histogram", marginal_y="histogram"
            )
            fig_bp.update_layout(paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, font_color="white")
            st.plotly_chart(fig_bp, use_container_width=True)
            
        with colB:
            st.markdown("##### Common Physical Symptoms Frequency")
            symptoms = ['Edema', 'FatigueLevels', 'NauseaVomiting', 'MuscleCramps']
            symp_ckd = df[df['Diagnosis']==1][symptoms].mean() * 100 # Assuming they are 0-1 or 0-10, normalizing to percentage if 0-1
            # If values are 0-10, just take mean
            symp_ckd = df[df['Diagnosis']==1][symptoms].mean()
            symp_healthy = df[df['Diagnosis']==0][symptoms].mean()
            
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=symp_ckd.values, theta=symptoms, fill='toself', name='CKD Average',
                line_color=COLOR_CKD
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=symp_healthy.values, theta=symptoms, fill='toself', name='Healthy Average',
                line_color=COLOR_HEALTHY
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, max(symp_ckd.max(), symp_healthy.max())*1.2])),
                showlegend=True, paper_bgcolor=PLOT_BG, font_color="white"
            )
            st.plotly_chart(fig_radar, use_container_width=True)
            
    with sub_tab4:
        st.markdown("#### AI Model Explainability (XGBoost Feature Importance)")
        st.markdown("This chart reveals exactly what the AI prioritizes when deciding if a patient has CKD.")
        
        # Get feature importances from the model
        model_features = ['SerumCreatinine', 'GFR', 'ProteinInUrine', 'FastingBloodSugar', 'HbA1c', 'BUNLevels', 'SerumElectrolytesSodium']
        importances = model.feature_importances_
        
        fi_df = pd.DataFrame({'Feature': model_features, 'Importance': importances})
        fi_df = fi_df.sort_values(by='Importance', ascending=True)
        
        fig_fi = px.bar(
            fi_df, x='Importance', y='Feature', orientation='h',
            color='Importance', color_continuous_scale="Teal"
        )
        fig_fi.update_layout(paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, font_color="white")
        st.plotly_chart(fig_fi, use_container_width=True)


# --- TAB 2: PREDICTION ---
with tab2:
    st.markdown("### 🧪 Enter Patient Diagnostics")
    st.markdown("Please input the clinical measurements to evaluate the probability of Chronic Kidney Disease.")
    
    with st.container():
        st.markdown('<div class="glass-container">', unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        
        with c1:
            serum_cr = st.slider("Serum Creatinine (mg/dL)", min_value=0.1, max_value=15.0, value=1.0, step=0.1)
            gfr = st.slider("GFR (mL/min/1.73m²)", min_value=0, max_value=150, value=90, step=1)
            protein_urine = st.slider("Protein in Urine (g/day)", min_value=0.0, max_value=10.0, value=0.1, step=0.1)
            fasting_bs = st.slider("Fasting Blood Sugar (mg/dL)", min_value=50, max_value=350, value=90, step=1)
            
        with c2:
            hba1c = st.slider("HbA1c (%)", min_value=3.0, max_value=15.0, value=5.0, step=0.1)
            bun_levels = st.slider("BUN Levels (mg/dL)", min_value=5, max_value=120, value=15, step=1)
            sodium = st.slider("Serum Electrolytes Sodium (mEq/L)", min_value=120, max_value=160, value=140, step=1)
            
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        if st.button("Predict CKD Probability 🚀"):
            model_features = ['SerumCreatinine', 'GFR', 'ProteinInUrine', 'FastingBloodSugar', 'HbA1c', 'BUNLevels', 'SerumElectrolytesSodium']
            user_values = [serum_cr, gfr, protein_urine, fasting_bs, hba1c, bun_levels, sodium]
            
            input_data = pd.DataFrame([user_values], columns=model_features)
            
            # Predict
            pred_prob = model.predict_proba(input_data)[0][1]
            prediction = model.predict(input_data)[0]
            
            st.markdown("<hr>", unsafe_allow_html=True)
            
            col_res, col_radar = st.columns([1, 1])
            
            with col_res:
                if prediction == 1:
                    st.markdown(f"""
                    <div class="result-box result-danger">
                        <h2>⚠️ High Risk of CKD Detected</h2>
                        <p style="font-size: 1.5rem; margin: 10px 0;">Probability: <strong>{pred_prob * 100:.1f}%</strong></p>
                        <p>The model indicates a high likelihood of Chronic Kidney Disease based on the clinical features provided. Immediate medical consultation is advised.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(float(pred_prob))
                else:
                    st.markdown(f"""
                    <div class="result-box result-success">
                        <h2>✅ Low Risk of CKD</h2>
                        <p style="font-size: 1.5rem; margin: 10px 0;">Probability: <strong>{pred_prob * 100:.1f}%</strong></p>
                        <p>The patient's clinical markers appear to be within normal ranges concerning CKD risk. Maintain a healthy lifestyle and regular checkups.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(float(pred_prob))
            
            with col_radar:
                st.markdown("<h4 style='text-align: center;'>🕸️ Personal Risk Radar</h4>", unsafe_allow_html=True)
                
                # Calculate averages
                avg_healthy = df[df['Diagnosis']==0][model_features].mean()
                avg_ckd = df[df['Diagnosis']==1][model_features].mean()
                
                # Normalize for radar chart (Min-Max scaling using global dataset bounds)
                norm_user = []
                norm_healthy = []
                norm_ckd = []
                
                for i, feat in enumerate(model_features):
                    f_min = df[feat].min()
                    f_max = df[feat].max()
                    rng = f_max - f_min if f_max > f_min else 1
                    
                    norm_user.append((user_values[i] - f_min) / rng)
                    norm_healthy.append((avg_healthy[feat] - f_min) / rng)
                    norm_ckd.append((avg_ckd[feat] - f_min) / rng)
                
                fig_radar2 = go.Figure()
                fig_radar2.add_trace(go.Scatterpolar(r=norm_ckd, theta=model_features, fill='toself', name='Average CKD', line_color=COLOR_CKD, opacity=0.5))
                fig_radar2.add_trace(go.Scatterpolar(r=norm_healthy, theta=model_features, fill='toself', name='Average Healthy', line_color=COLOR_HEALTHY, opacity=0.5))
                fig_radar2.add_trace(go.Scatterpolar(r=norm_user, theta=model_features, fill='toself', name='Patient Input', line_color=COLOR_USER, line_width=3))
                
                fig_radar2.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=False, range=[0, 1])
                    ),
                    showlegend=True, paper_bgcolor=PLOT_BG, font_color="white",
                    margin=dict(l=40, r=40, t=20, b=20)
                )
                st.plotly_chart(fig_radar2, use_container_width=True)

