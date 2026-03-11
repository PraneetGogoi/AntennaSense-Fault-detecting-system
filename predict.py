"""
AntennaSense — predict.py
===========================================
Run antenna fault predictions from the command line
using a pre-trained model bundle (best_model.pkl).

Usage examples:
    # Predict from RF parameters
    python predict.py --s11 -12.5 --vswr 2.1 --gain 4.5 --efficiency 65 --bandwidth 110

    # Predict with all 13 parameters
    python predict.py \
        --length 44.5 --width 37.0 --height 1.6 \
        --permittivity 4.4 --conductivity 57700000 \
        --bend 0.1 --feed -12.5 --epsilon 4.4 \
        --s11 -18.5 --vswr 1.3 --gain 7.2 \
        --efficiency 88.0 --bandwidth 150.0

    # Predict from a CSV row index
    python predict.py --csv antenna_fault.csv --row 42

    # Batch predict entire CSV
    python predict.py --csv antenna_fault.csv --batch --output predictions.csv
"""

import argparse
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "Length", "Width", "Height", "Permittivity",
    "Conductivity", "Bend", "Feed", "epsilon_r",
    "S11", "VSWR", "Gain", "Efficiency", "Bandwidth"
]

DEFAULTS = {
    "Length": 43.5, "Width": 37.2, "Height": 1.4,
    "Permittivity": 2.5, "Conductivity": 10000.0,
    "Bend": 0.5, "Feed": -11.0, "epsilon_r": 3.5,
    "S11": -13.49, "VSWR": 2.67, "Gain": 2.37,
    "Efficiency": 59.5, "Bandwidth": 100.0,
}


def load_model(model_path: str) -> dict:
    if not os.path.exists(model_path):
        print(f"❌ Model not found at '{model_path}'.")
        print("   Run model_train.py first to generate best_model.pkl")
        sys.exit(1)
    return joblib.load(model_path)


def health_check(params: dict) -> list:
    checks = []
    s11 = params.get("S11", -13.49)
    vswr = params.get("VSWR", 2.67)
    gain = params.get("Gain", 2.37)
    eff  = params.get("Efficiency", 59.5)

    checks.append(("S11",        f"{s11} dB",  "✓ Good" if s11 <= -10 else "✗ Poor (> -10 dB)"))
    checks.append(("VSWR",       f"{vswr}",     "✓ Good" if vswr <= 3.0 else "✗ Poor (> 3.0)"))
    checks.append(("Gain",       f"{gain} dBi", "✓ Good" if gain >= 2.0  else "✗ Low (< 2 dBi)"))
    checks.append(("Efficiency", f"{eff}%",     "✓ Good" if eff  >= 50.0 else "✗ Low (< 50%)"))
    return checks


def predict_single(bundle: dict, params: dict, verbose: bool = True) -> dict:
    model    = bundle["model"]
    le       = bundle["label_encoder"]
    scaler   = bundle["scaler"]
    use_sc   = bundle["use_scaler"]

    row = np.array([[params.get(col, DEFAULTS[col]) for col in FEATURE_COLS]])

    X_input = scaler.transform(row) if use_sc else row
    pred_idx  = model.predict(X_input)[0]
    pred_prob = model.predict_proba(X_input)[0]
    pred_label = le.classes_[pred_idx]
    confidence = pred_prob.max()

    # Performance score
    from sklearn.preprocessing import MinMaxScaler as MMS
    perf_raw = np.array([[params.get("Gain", 2.37),
                          params.get("Efficiency", 59.5),
                          params.get("Bandwidth", 100.0)]])
    perf_score = float(MMS().fit_transform(perf_raw / np.array([[10, 100, 200]])).mean() * 100)

    result = {
        "predicted_fault": pred_label,
        "wifi_status":     "Normal" if pred_label == "No_Fault" else "Fault",
        "confidence":      round(float(confidence), 4),
        "performance_score": round(perf_score, 1),
        "probabilities": {le.classes_[i]: round(float(p), 4) for i, p in enumerate(pred_prob)},
    }

    if verbose:
        sep = "─" * 50
        print(f"\n{sep}")
        print(f"  🔍 AntennaSense Prediction Result")
        print(f"{sep}")
        print(f"  Predicted Fault  : {pred_label}")
        print(f"  WiFi Status      : {result['wifi_status']}")
        print(f"  Confidence       : {confidence*100:.1f}%")
        print(f"  Performance Score: {perf_score:.1f}/100")
        print(f"\n  {'─'*46}")
        print(f"  Parameter Health Check:")
        for name, val, status in health_check(params):
            print(f"    {name:<12} {val:<14} {status}")
        print(f"\n  Top Fault Probabilities:")
        top = sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True)[:5]
        for label, prob in top:
            bar = "█" * int(prob * 30)
            print(f"    {label:<32} {prob:.4f}  {bar}")
        print(f"{sep}\n")

    return result


def predict_batch(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for i, row in df.iterrows():
        params = {col: row[col] for col in FEATURE_COLS if col in row}
        r = predict_single(bundle, params, verbose=False)
        results.append({
            "row_index":        i,
            "predicted_fault":  r["predicted_fault"],
            "wifi_status":      r["wifi_status"],
            "confidence":       r["confidence"],
            "performance_score": r["performance_score"],
        })
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(df)} rows...")
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="AntennaSense — Antenna Fault Predictor")
    parser.add_argument("--model",       default="models/best_model.pkl", help="Path to trained model pkl")

    # Single prediction params
    parser.add_argument("--length",       type=float, default=None)
    parser.add_argument("--width",        type=float, default=None)
    parser.add_argument("--height",       type=float, default=None)
    parser.add_argument("--permittivity", type=float, default=None)
    parser.add_argument("--conductivity", type=float, default=None)
    parser.add_argument("--bend",         type=float, default=None)
    parser.add_argument("--feed",         type=float, default=None)
    parser.add_argument("--epsilon",      type=float, default=None)
    parser.add_argument("--s11",          type=float, default=None)
    parser.add_argument("--vswr",         type=float, default=None)
    parser.add_argument("--gain",         type=float, default=None)
    parser.add_argument("--efficiency",   type=float, default=None)
    parser.add_argument("--bandwidth",    type=float, default=None)

    # Batch / CSV
    parser.add_argument("--csv",    default=None,               help="CSV file for batch or row prediction")
    parser.add_argument("--row",    type=int, default=None,     help="Row index in CSV to predict")
    parser.add_argument("--batch",  action="store_true",        help="Run batch prediction on entire CSV")
    parser.add_argument("--output", default="predictions.csv",  help="Output file for batch predictions")

    args = parser.parse_args()

    bundle = load_model(args.model)
    print(f"✓ Loaded model: {bundle['model_name']}  (acc={bundle['test_accuracy']:.4f})")

    # Batch mode
    if args.batch and args.csv:
        print(f"\nRunning batch prediction on: {args.csv}")
        df = pd.read_csv(args.csv)
        preds = predict_batch(bundle, df)
        preds.to_csv(args.output, index=False)
        print(f"✓ Saved {len(preds)} predictions → {args.output}")
        print(preds["predicted_fault"].value_counts().to_string())
        return

    # Single row from CSV
    if args.row is not None and args.csv:
        df  = pd.read_csv(args.csv)
        row = df.iloc[args.row]
        params = {col: row[col] for col in FEATURE_COLS if col in row}
        if "WiFi Fault" in row:
            print(f"\n  Actual WiFi Fault: {row['WiFi Fault']}")
        predict_single(bundle, params)
        return

    # Single prediction from CLI args
    params = {}
    mapping = {
        "length": "Length", "width": "Width", "height": "Height",
        "permittivity": "Permittivity", "conductivity": "Conductivity",
        "bend": "Bend", "feed": "Feed", "epsilon": "epsilon_r",
        "s11": "S11", "vswr": "VSWR", "gain": "Gain",
        "efficiency": "Efficiency", "bandwidth": "Bandwidth",
    }
    for arg_name, col_name in mapping.items():
        val = getattr(args, arg_name)
        if val is not None:
            params[col_name] = val

    if not params:
        print("⚠  No parameters provided — using dataset averages as demo input.")
        params = DEFAULTS.copy()

    predict_single(bundle, params)


if __name__ == "__main__":
    main()
