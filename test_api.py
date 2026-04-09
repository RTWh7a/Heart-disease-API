"""
test_api.py  –  Manual + automated tests for Heart Disease Prediction API
Run: python test_api.py
Requires: pip install requests
"""

import json
import requests

BASE_URL = "http://127.0.0.1:8000/"

# ─── Sample patients ─────────────────────────────────────────────────────────
PATIENTS = {
    "high_risk": {
        "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1,
    },
    "low_risk": {
        "age": 52, "sex": 1, "cp": 0, "trestbps": 125, "chol": 212,
        "fbs": 0, "restecg": 1, "thalach": 168, "exang": 0,
        "oldpeak": 1.0, "slope": 2, "ca": 2, "thal": 3,
    },
    "female_patient": {
        "age": 58, "sex": 0, "cp": 0, "trestbps": 100, "chol": 248,
        "fbs": 0, "restecg": 0, "thalach": 122, "exang": 0,
        "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 2,
    },
}

INVALID_PATIENT = {
    "age": -5,        # invalid
    "sex": 3,         # invalid
    "cp": 0, "trestbps": 125, "chol": 212, "fbs": 0,
    "restecg": 1, "thalach": 168, "exang": 0, "oldpeak": 1.0,
    "slope": 2, "ca": 2, "thal": 3,
}


def separator(title: str):
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")


def test_root():
    separator("GET /  →  Root check")
    r = requests.get(f"{BASE_URL}/")
    print(f"Status : {r.status_code}")
    print(f"Body   : {r.json()}")
    assert r.status_code == 200, "Root endpoint failed"
    print("✅ PASSED")


def test_health():
    separator("GET /health  →  Health probe")
    r = requests.get(f"{BASE_URL}/health")
    print(f"Status : {r.status_code}")
    print(f"Body   : {r.json()}")
    assert r.status_code == 200
    print("✅ PASSED")


def test_single_prediction(label: str, payload: dict):
    separator(f"POST /predict  →  {label}")
    r = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"Status : {r.status_code}")
    body = r.json()
    print(json.dumps(body, indent=2))
    assert r.status_code == 200, f"Prediction failed: {body}"
    print("✅ PASSED")
    return body


def test_invalid_input():
    separator("POST /predict  →  Invalid input (expect 422)")
    r = requests.post(f"{BASE_URL}/predict", json=INVALID_PATIENT)
    print(f"Status : {r.status_code}  (expected 422)")
    assert r.status_code == 422, "Should have rejected invalid input"
    print("✅ PASSED")


def test_batch():
    separator("POST /predict/batch  →  Batch of 2 patients")
    payload = [PATIENTS["high_risk"], PATIENTS["low_risk"]]
    r = requests.post(f"{BASE_URL}/predict/batch", json=payload)
    print(f"Status : {r.status_code}")
    body = r.json()
    print(f"Total  : {body['total']}")
    for i, result in enumerate(body["results"]):
        print(f"  Patient {i+1}: {result['prediction']} | Risk: {result['risk_level']}")
    assert r.status_code == 200
    print("✅ PASSED")


def test_docs_reachable():
    separator("GET /docs  →  Swagger UI reachable")
    r = requests.get(f"{BASE_URL}/docs")
    assert r.status_code == 200
    print("✅ Swagger docs are live at /docs")


# ─── Run all tests ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🫀  Heart Disease API — Test Suite")
    print("=" * 55)

    try:
        test_root()
        test_health()
        test_docs_reachable()

        for label, patient in PATIENTS.items():
            test_single_prediction(label, patient)

        test_invalid_input()
        test_batch()

        print("\n" + "=" * 55)
        print("  🎉  ALL TESTS PASSED")
        print("=" * 55)

    except requests.exceptions.ConnectionError:
        print("\n❌  Cannot connect to the API.")
        print("   Make sure the server is running:  uvicorn main:app --reload")
    except AssertionError as e:
        print(f"\n❌  TEST FAILED: {e}")
