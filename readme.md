# 🌾 Agro-Loan Risk Prediction Using Geospatial Data (Azerbaijan)

This project is an AI-powered credit risk management system designed to predict default risks for agricultural loans (Agro Loans) in Azerbaijan. It seamlessly fuses **tabular financial data** with **satellite and geospatial indicators**. To bridge the gap between machine learning and real-world operations, an interactive **FastAPI Dashboard** was built for field agents to perform real-time risk assessments.

---

## 🎯 Project Core Architecture & Requirements
* **Spatial Join (`geopandas`):** Farmer geographic coordinates are dynamically mapped and intersected with the official Azerbaijan district boundaries (`GeoJSON`) using spatial join operations.
* **Satellite Data Engineering (`rasterio`):** Point statistics and pixel sampling are conducted on simulated `.tif` satellite maps to extract the Normalized Difference Vegetation Index (`NDVI`) and terrain topography (`Elevation`).
* **Machine Learning (`XGBoost`):** A robust multi-class gradient boosting model handles the high-risk, medium-risk, and low-risk categories while proactively countering data imbalance issues.
* **Model Explainability (`SHAP`):** Moves the model out of the "black box" realm by mapping features and their impact directionality using SHAP Beeswarm and bar plots.
* **Bonus Implementations:** Calculated proximity metrics to top wholesale markets and built a web-based **FastAPI + Bootstrap Dashboard** UI.

---

## 📊 Model Performance & Metrics

By computing balanced sample weights to address class imbalance and fine-tuning hyper-parameters, the model achieves industrial-grade predictive stability:

* 🚀 **ROC-AUC Score:** 0.9934
* 🎯 **Macro F1-Score:** 0.9381
* 📈 **Overall Accuracy:** 0.95

### Classification Report

              precision    recall  f1-score   support

        High       0.97      0.96      0.96       454
         Low       0.85      0.97      0.91        89
      Medium       0.95      0.94      0.94       454
Crucially for financial institutions, the High risk class achieved a recall of 0.96, while the minority Low risk class reached 0.97, substantially mitigating potential credit default blind spots.

## 🏗️ Project File Structure
```
├── code.ipynb                 # Data cleaning, Geospatial Join, Model Training, and SHAP analysis
├── dashboard.py               # FastAPI backend pipeline (Model deployment script)
├── templates/
│   └── dashboard.html         # Front-end Bootstrap UI for field agents
├── az.json                    # Azerbaijan district boundaries (GeoJSON)
├── AgriRiskFin_Dataset.csv    # Original agro-financial tabular dataset
├── model_tuned.pkl            # Serialized XGBoost model object
├── target_encoder.pkl         # Serialized target label encoder
├── features.pkl               # Serialized finalized model feature list
└── gdf_enriched_final.csv     # Final processed database with geospatial metrics
```

## ⚙️ Setup and Installation Guide
1. Library Installation
Set up a clean virtual environment and install the required dependencies:

```
pip install pandas numpy xgboost shap geopandas rasterio scikit-learn fastapi uvicorn jinja2 python-multipart joblib matplotlib seaborn
``` 
2. Training the Model & Exporting Assets
```
Run the code.ipynb notebook from top to bottom. During execution, rasterio will automatically generate temporary geospatial .tif files, perform pixel sampling, and export the necessary .pkl files and .csv matrices onto your local directory.
```
3. Launching the FastAPI Dashboard
Open your terminal inside the project directory and spin up the Uvicorn ASGI server:
```
uvicorn dashboard:app --reload
Once the server initializes, open your web browser and navigate to:
👉 http://127.0.0.1:8000
```

## 🖥️ Field Agent Dashboard UI Overview
When a credit officer inputs a unique enterprise ID (e.g., ENT0001) and triggers "Analiz Et" (Analyze), the application dynamically renders the following blocks:

* AI Risk Prediction Card: Displays either a HIGH, MEDIUM, or LOW risk badge along with the exact model confidence percentage.

* Geospatial & Satellite Analytics: Displays the district name, longitude/latitude, altitude extracted via rasterio, vegetation health (NDVI), and logistical distance to major trade hubs.

* Financial & Climate Profile: Evaluates net profits against requested loan amounts, paired with local annual rainfall patterns, average temperature, and regional drought indices.

## 🛠️ Technology Stack
* Language: Python 3.10+

* Geospatial Processing: Geopandas, Shapely, Rasterio

* Machine Learning: XGBoost, Scikit-Learn

* Model Explainability: SHAP (Shapley Additive exPlanations)

* Backend Architecture: FastAPI (Asynchronous ASGI framework)

* Frontend Design: HTML5, Jinja2 Templates, Bootstrap 5

---