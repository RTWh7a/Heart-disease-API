# 🫀 Heart Disease Prediction API

Production-ready FastAPI deployment for heart disease risk classification.

---

## 📁 Project Structure

```
heart_api/
├── main.py              # FastAPI application (production-grade)
├── heart_model.pkl      # Trained ML classifier
├── scaler.pkl           # Fitted StandardScaler
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container definition
├── docker-compose.yml   # One-command deployment
├── test_api.py          # Full test suite
└── README.md
```

---

## 🚀 Option 1: Run Locally (Dev)

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
.venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# 4. Open Swagger docs
# http://localhost:8000/docs
```

---

## 🐳 Option 2: Docker (Production)

```bash
# Build and run
docker-compose up --build

# Stop
docker-compose down
```

---

## 🧪 Run Tests

```bash
# While server is running:
python test_api.py
```

---

## 📡 API Endpoints

| Method | Path              | Description                        |
|--------|-------------------|------------------------------------|
| GET    | `/`               | Service info                       |
| GET    | `/health`         | Health probe (for Docker/K8s)      |
| GET    | `/docs`           | Interactive Swagger UI             |
| POST   | `/predict`        | Single patient prediction          |
| POST   | `/predict/batch`  | Batch predictions (max 100)        |

---

## 📥 Prediction Request Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
    "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
    "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
  }'
```

### Response

```json
{
  "prediction": "Heart Disease Detected",
  "status_code": 1,
  "confidence": 0.87,
  "risk_level": "HIGH",
  "features_received": 13,
  "processing_time_ms": 1.243
}
```

---

## 🌐 Deploy to the Cloud

### Render (free tier)
1. Push code to GitHub
2. Go to render.com → New Web Service
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

### Railway
```bash
railway init
railway up
```

### AWS EC2
```bash
scp -r heart_api/ ubuntu@<your-ec2-ip>:~/
ssh ubuntu@<your-ec2-ip>
cd heart_api && docker-compose up -d
```

---

## 🔐 Production Checklist

- [ ] Replace `allow_origins=["*"]` with your frontend domain in CORS middleware
- [ ] Add an API key header check for authentication
- [ ] Set up HTTPS (use Nginx or a cloud load balancer)
- [ ] Configure log aggregation (e.g. CloudWatch, Datadog)
- [ ] Monitor `/health` endpoint with an uptime service (UptimeRobot)

---

## 🧬 Feature Reference

| Feature   | Description                        | Range   |
|-----------|------------------------------------|---------|
| age       | Age in years                       | 1–120   |
| sex       | 1=Male, 0=Female                   | 0–1     |
| cp        | Chest pain type                    | 0–3     |
| trestbps  | Resting blood pressure (mm Hg)     | 50–250  |
| chol      | Serum cholesterol (mg/dl)          | 100–600 |
| fbs       | Fasting blood sugar > 120 mg/dl    | 0–1     |
| restecg   | Resting ECG results                | 0–2     |
| thalach   | Max heart rate achieved            | 50–250  |
| exang     | Exercise-induced angina            | 0–1     |
| oldpeak   | ST depression (exercise relative)  | 0–10    |
| slope     | Slope of peak exercise ST segment  | 0–2     |
| ca        | Major vessels colored by fluoro.   | 0–4     |
| thal      | Thalassemia type                   | 0–3     |
