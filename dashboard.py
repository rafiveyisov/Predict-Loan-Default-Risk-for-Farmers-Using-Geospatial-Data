from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pandas as pd
import numpy as np
import joblib  

app       = FastAPI(title="Agro-Loan Risk Dashboard")
templates = Jinja2Templates(directory="templates")


try:
    model_tuned    = joblib.load("model_tuned.pkl")
    target_encoder = joblib.load("target_encoder.pkl")
    features       = joblib.load("features.pkl")
    gdf_enriched   = pd.read_csv("gdf_enriched_final.csv")

except Exception as e:
    print(f"Fayllar yüklənərkən xəta baş verdi: {e}")
    print("Zəhmət olmasa Jupyter Notebook-da save kodunu işlətdiyinizdən əmin olun.")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request =request, 
        name    ="dashboard.html", 
        context ={"farmer": None}
    )

@app.post("/search", response_class=HTMLResponse)
async def search_farmer(request: Request, enterprise_id: str = Form(...)):
    farmer_data = gdf_enriched[gdf_enriched["Enterprise_ID"] == enterprise_id.strip()]
    
    if farmer_data.empty:
        error_msg = f" {enterprise_id} nömrəli fermer sistemdə tapılmadı!"
        return templates.TemplateResponse(
            request = request, 
            name    = "dashboard.html", 
            context = {"farmer": None, "error": error_msg}
        )    
    row = farmer_data.iloc[0]
    
    farmer_features = pd.DataFrame([row[features]])
    
    pred_class_idx = model_tuned.predict(farmer_features)[0]
    pred_proba     = model_tuned.predict_proba(farmer_features)[0]
    
    predicted_label = target_encoder.classes_[pred_class_idx]
    confidence      = pred_proba[pred_class_idx] * 100
    
    badge_color = "danger" if predicted_label == "High" else ("warning" if predicted_label == "Medium" else "success")

    farmer_info = {
        "id":     row["Enterprise_ID"],
        "region": row["Region_AZ"],
        "district": row["name"],
        "lon":    f"{row['Longitude']:.4f}",
        "lat":    f"{row['Latitude']:.4f}",
        "elevation":   f"{row['Elevation_Meters']:.1f}",
        "market_dist": f"{row['Market_Distance_KM']:.1f}",
        "revenue":  f"{row['Revenue']:.2f}",
        "expenses": f"{row['Expenses']:.2f}",
        "profit": f"{row['Net_Profit']:.2f}",
        "loan":   f"{row['Loan_Amount']:.2f}",
        "ndvi":   f"{row['NVDI']:.3f}",
        "rainfall": f"{row['Rainfall']:.1f}",
        "temp":     f"{row['Avg_Temperature']:.1f}",
        "drought":  f"{row['Drought_Index']:.2f}",
        "risk_prediction": predicted_label.upper(),
        "confidence":  f"{confidence:.2f}",
        "badge_color": badge_color
    }
    
    return templates.TemplateResponse( request=request, 
                                        name="dashboard.html", 
                                        context={"farmer": farmer_info}
                                    )