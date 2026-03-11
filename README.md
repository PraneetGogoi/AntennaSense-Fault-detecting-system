# 📡 AntennaSense — Antenna Fault Detection AI

A full-stack AI-powered antenna fault detection system combining RF parameter analysis, multi-model machine learning, and real-time visual inspection via Claude Vision API.

---
<img width="1710" height="987" alt="Screenshot 2026-03-11 at 11 41 35 PM" src="https://github.com/user-attachments/assets/598f02a7-4c32-4285-8bbb-1ff91807c9cd" />


<img width="1710" height="986" alt="Screenshot 2026-03-11 at 11 42 08 PM" src="https://github.com/user-attachments/assets/749b18d1-a870-40a7-8767-f41ede4542d4" />


## 📁 Project Structure

```
AntennaSense/
├── index.html                  # Main website (self-contained, open in browser)
├── antenna_fault.csv           # Training dataset (2,688 antenna samples)
├── model.ipynb                 # Jupyter notebook: EDA + model training
├── model_train.py              # Python script: train & export ML models
├── predict.py                  # Python script: run predictions from CLI
├── requirements.txt            # Python dependencies
├── Antenna_performance.png     # Dataset overview chart
└── README.md                   # This file
```

---

## 🚀 Quick Start

### 1. Open the Website (No Setup Required)
Just open `index.html` in any modern browser. The site works fully client-side using the Anthropic API.

### 2. Train the ML Models (Optional)
```bash
pip install -r requirements.txt
python model_train.py
```
This trains XGBoost, Random Forest, Gradient Boosting, and Logistic Regression classifiers on `antenna_fault.csv` and saves the best model as `best_model.pkl`.

### 3. Run CLI Predictions
```bash
python predict.py --s11 -12.5 --vswr 2.1 --gain 4.5 --efficiency 65 --bandwidth 110
```

### 4. Run the Jupyter Notebook
```bash
jupyter notebook model.ipynb
```

---

## 📊 Dataset

**File:** `antenna_fault.csv`  
**Samples:** 2,688 antenna measurements

| Column | Description |
|--------|-------------|
| Length, Width, Height | Physical patch dimensions (mm) |
| Permittivity | Substrate dielectric permittivity |
| Conductivity | Material conductivity (S/m) |
| Bend | Mechanical bending value |
| Feed | Feed point offset |
| S11 | Return loss (dB) — ideal: ≤ −10 dB |
| VSWR | Voltage Standing Wave Ratio — ideal: ≤ 2.0 |
| Gain | Antenna gain (dBi) |
| Efficiency | Radiation efficiency (%) |
| Bandwidth | Operating bandwidth (MHz) |
| WiFi Fault | WiFi fault type label |
| BT Fault | Bluetooth fault type label |
| WiFi Status | Fault / Normal |
| BT Status | Fault / Normal |
| epsilon_r | Relative permittivity |

### Fault Types

**WiFi (7 types):** Cracks, Rupture_Coupure, Bending, Body_Effect, Strong_Flexion, Humidity_Sweat, Conductivity_Degradation  
**BT (8 types):** Cracks, Coupure, Bending, Body_Effect, Strong_Flexion, Humidity_or_Sweat, Conductivity_Degradation, Rupture

---

## 🤖 Models

| Model | CV Accuracy | Test Accuracy |
|-------|-------------|---------------|
| XGBoost | ~95.4% | ~95.4% |
| Random Forest | ~94.8% | ~94.8% |
| Gradient Boosting | ~93.2% | ~93.2% |
| Logistic Regression | ~78.5% | ~78.5% |

Best model auto-selected by test accuracy after 5-fold stratified cross-validation.

---

## 🌐 Website Features

- **Glass liquid morphism UI** — macOS-style dark theme with blur, shimmer, animated orbs
- **Live antenna image analysis** — upload photo → Claude Vision AI inspects for physical defects
- **RF parameter diagnosis** — enter 13 RF metrics → ML model predicts fault type + probabilities
- **Real-time scrolling animations** — ticker strip, floating particles, parallax orbs, scroll reveals
- **Interactive charts** — Chart.js doughnuts, bar charts, radar charts from live dataset
- **Model leaderboard** — animated accuracy bars for all 4 classifiers
- **Mobile responsive** — works as a PWA-like mobile web app
- **How It Works** — detailed 4-stage pipeline explanation with signal flow diagram

---

## 🔑 API Key

The website calls the Anthropic API at `https://api.anthropic.com/v1/messages`.  
In claude.ai, the API key is handled automatically.  
If hosting independently, add your key to the fetch headers in `index.html`:
```javascript
headers: {
  'Content-Type': 'application/json',
  'x-api-key': 'YOUR_ANTHROPIC_API_KEY',
  'anthropic-version': '2023-06-01'
}
```

---

## 📦 Requirements

See `requirements.txt` for Python dependencies.  
The website itself requires **no server** — pure HTML/CSS/JS.

---

## 📄 License

Built for educational and research purposes using real antenna telemetry data.
