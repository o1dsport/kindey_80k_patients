# 🩸 NephroAI Diagnostics: Advanced CKD Prediction Dashboard

> **NephroAI Diagnostics** is a premium, state-of-the-art Streamlit web application designed to analyze clinical data and predict the likelihood of Chronic Kidney Disease (CKD). Powered by an optimized XGBoost machine learning model, it features an interactive and responsive dark-themed "glassmorphism" UI for an unparalleled user experience.

---

## 📸 Dashboard Previews

*(Replace the placeholder images below with your actual dashboard screenshots)*

### Data Insights & Analytics Tab
![Data Insights Tab](https://via.placeholder.com/1000x500.png?text=Data+Insights+Tab+Screenshot)

### Patient Prediction Tab
![Patient Prediction Tab](https://via.placeholder.com/1000x500.png?text=Patient+Prediction+Tab+Screenshot)

---

## 🧠 Model & Data Insights

The application is powered by an `XGBoost Classifier` trained on clinical records. It offers deep explainability and demographic breakdowns directly within the app. 

### Key AI Drivers (Feature Importance)
Our model identifies the following as the most critical features for diagnosing CKD:
1. **Serum Creatinine** & **Glomerular Filtration Rate (GFR)**: The most profound indicators of kidney function.
2. **Protein in Urine (Proteinuria)**: High correlation with kidney damage.
3. **Fasting Blood Sugar** & **HbA1c**: Strong indicators of diabetic nephropathy (a leading cause of CKD).
4. **Blood Urea Nitrogen (BUN) Levels**: Secondary indicator of waste filtration efficiency.
5. **Serum Electrolytes (Sodium)**: Measures fluid balance regulation by the kidneys.

### Population Risk Demographics
- **Prevalence Rates**: The dataset highlights a specific distribution of CKD among demographics, heavily skewed towards older populations and individuals with specific comorbidities (e.g., Hypertension and Diabetes).
- **Physical Symptoms**: High frequency of *Edema*, *Fatigue*, *Nausea/Vomiting*, and *Muscle Cramps* in diagnosed patients compared to healthy individuals.

---

## ✨ Key Features

- **Dynamic Dark Theme UI**: Custom CSS utilizing glassmorphism for a modern aesthetic.
- **Interactive Visualizations**: Embedded Plotly graphs including pie charts, scatter plots, violin plots, and radar charts.
- **Real-Time Predictions**: Input clinical diagnostics and receive instant, probability-backed predictions.
- **Personal Risk Radar**: Visually compare patient inputs against average healthy and CKD populations.
- **Model Explainability**: Direct visualization of XGBoost feature importances to build trust in the AI's decision-making.

---

## 🚀 Local Setup & Installation

Follow these steps to run the dashboard locally on your machine.

### 1. Prerequisites
Ensure you have Python 3.8+ installed. 

### 2. Clone the Repository
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd <YOUR_REPO_NAME>
```

### 3. Create a Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Train the Model
Before running the dashboard, generate the required `xgb_model.pkl` file:
```bash
python train_model.py
```

### 6. Run the Application
Launch the Streamlit server:
```bash
streamlit run app.py
```

Open your browser and navigate to `http://localhost:8501`.

---

*Built with ❤️ using Python, Streamlit, Plotly, and XGBoost.*
