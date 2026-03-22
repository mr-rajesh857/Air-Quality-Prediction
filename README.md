# 🌫️ AQI Predictor — Full-Stack Web Application

> ML-powered Air Quality Index classification for Indian monitoring stations.  
> **Stack:** HTML · CSS · Vanilla JS (Frontend) + Flask (Backend) + XGBoost / Random Forest (ML)

---

## 📁 Project Structure

```
aqi_webapp/
│
├── backend/
│   ├── app.py                  # Flask API server
│   ├── requirements.txt        # Python dependencies
│   └── aqi_model_artifacts/    # ← Extract your downloaded ZIP here
│       ├── preprocessor.pkl
│       ├── aqi_classifier.pkl
│       ├── label_encoder.pkl
│       ├── selected_features.pkl
│       └── selected_idx.pkl
│
├── frontend/
│   └── index.html              # Single-page app (HTML + CSS + JS)
│
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Extract Model Artifacts

Unzip the `aqi_model_artifacts.zip` you downloaded from Google Colab and place the folder inside `backend/`:

```bash
unzip aqi_model_artifacts.zip -d backend/aqi_model_artifacts
```

Your `backend/` folder should now look like:
```
backend/
├── app.py
├── requirements.txt
└── aqi_model_artifacts/
    ├── preprocessor.pkl
    ├── aqi_classifier.pkl
    ├── label_encoder.pkl
    ├── selected_features.pkl
    └── selected_idx.pkl
```

---

### 2. Set Up Python Environment

```bash
# Navigate to backend folder
cd backend

# Create a virtual environment (recommended)
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

### 3. Run the Flask Backend

```bash
# From inside the backend/ folder (with venv active)
python app.py
```

You should see:
```
 * Running on http://127.0.0.1:5000
 * Debug mode: on
```

---

### 4. Open the Frontend

Open `frontend/index.html` directly in your browser:

```bash
# Option A: Double-click the file
# Option B: From terminal
open frontend/index.html         # macOS
start frontend/index.html        # Windows
xdg-open frontend/index.html     # Linux
```

The status indicator in the top-right will turn **green** when the frontend successfully connects to the backend.

---

## 🔌 API Reference

### `GET /api/health`
Check if the backend is running and model is loaded.

**Response:**
```json
{
  "status": "ok",
  "model": "AQI Classifier",
  "features": ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"]
}
```

---

### `POST /api/predict`
Predict AQI category from pollutant readings.

**Request Body:**
```json
{
  "PM2.5":   120.5,
  "PM10":    230.0,
  "NO":       18.2,
  "NO2":      45.0,
  "NOx":      62.0,
  "NH3":      20.0,
  "CO":        1.8,
  "SO2":      22.0,
  "O3":       40.0,
  "Benzene":   3.5,
  "Toluene":   8.0
}
```

**Response:**
```json
{
  "category":    "Poor",
  "color":       "#f97316",
  "icon":        "😷",
  "advice":      "Everyone may begin to experience health effects...",
  "confidence":  87.3,
  "probabilities": {
    "Good":         0.0012,
    "Satisfactory": 0.0034,
    "Moderate":     0.0821,
    "Poor":         0.8731,
    "Very Poor":    0.0389,
    "Severe":       0.0013
  },
  "selected_features": ["PM2.5", "PM10", "NO2", "NOx", "CO", "SO2", "O3"]
}
```

---

## 🌡️ AQI Categories

| Category     | Color    | Health Impact |
|--------------|----------|---------------|
| Good         | 🟢 Green  | No health risk |
| Satisfactory | 🟡 Lime   | Minor discomfort for sensitive individuals |
| Moderate     | 🟡 Yellow | Discomfort for sensitive groups |
| Poor         | 🟠 Orange | Health effects for all, severe for sensitive |
| Very Poor    | 🔴 Red    | Serious health effects for all |
| Severe       | 🟣 Purple | Emergency conditions |

---

## 🧪 Input Reference

| Feature  | Full Name              | Unit   | Typical Range |
|----------|------------------------|--------|---------------|
| PM2.5    | Fine Particulate Matter | µg/m³  | 0 – 500       |
| PM10     | Coarse Particulate Matter | µg/m³ | 0 – 600     |
| NO       | Nitric Oxide           | µg/m³  | 0 – 200       |
| NO2      | Nitrogen Dioxide       | µg/m³  | 0 – 200       |
| NOx      | Nitrogen Oxides        | µg/m³  | 0 – 300       |
| NH3      | Ammonia                | µg/m³  | 0 – 100       |
| CO       | Carbon Monoxide        | mg/m³  | 0 – 10        |
| SO2      | Sulfur Dioxide         | µg/m³  | 0 – 100       |
| O3       | Ozone                  | µg/m³  | 0 – 200       |
| Benzene  | Benzene                | µg/m³  | 0 – 20        |
| Toluene  | Toluene                | µg/m³  | 0 – 50        |

---

## 🛠️ ML Pipeline (Inside the PKL Files)

```
Raw Input (11 features)
        ↓
  Median Imputer          ← handles missing/null values
        ↓
  Standard Scaler         ← normalizes feature scale
        ↓
  Feature Selection       ← top features by ANOVA F-test + RF importance
        ↓
  SMOTE-balanced model    ← XGBoost or Random Forest trained on balanced classes
        ↓
  AQI Category (6 classes)
```

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| Status shows "Backend offline" | Make sure Flask is running on port 5000 |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` with venv active |
| `FileNotFoundError` for `.pkl` | Check the `aqi_model_artifacts/` folder is inside `backend/` |
| CORS error in browser console | `flask-cors` should handle this; verify it's installed |
| Version mismatch error on `.pkl` | Train the model with the same library versions as `requirements.txt` |

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| flask | 3.0.3 | Web server |
| flask-cors | 4.0.1 | Cross-origin requests |
| scikit-learn | 1.5.1 | Preprocessing + metrics |
| xgboost | 2.1.1 | Classifier |
| imbalanced-learn | 0.12.3 | SMOTE (training only) |
| pandas | 2.2.2 | Data handling |
| numpy | 1.26.4 | Numerical ops |
| joblib | 1.4.2 | Model serialization |

---

*Dataset: `station_day.csv` — 110 Indian air quality monitoring stations, 2015–2020*