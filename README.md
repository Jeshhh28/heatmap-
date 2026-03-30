# 🎯 VisionAI — Real-Time Object Intelligence Platform

Full-stack AI application with YOLOv8 object detection, live camera streaming, analytics dashboard, and AI chat.

---

## 🗂 Project Structure

```
visionai/
├── backend/
│   ├── app/
│   │   ├── main.py         ← FastAPI app, all endpoints
│   │   ├── detector.py     ← YOLOv8 wrapper
│   │   ├── database.py     ← SQLite store (swap to Mongo/Postgres)
│   │   └── models.py       ← Pydantic schemas
│   ├── uploads/            ← Uploaded files (auto-created)
│   ├── results/            ← Annotated outputs (auto-created)
│   ├── requirements.txt
│   ├── Dockerfile
│   └── run.py
├── frontend/
│   └── index.html          ← Complete SPA (no build step needed)
├── docker-compose.yml
├── nginx.conf
└── README.md
```

---

## 🚀 Quick Start (Local)

### Option A — Manual

**Backend:**
```bash
cd backend
pip install -r requirements.txt
python run.py
# API running at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

**Frontend:**
```bash
# Just open frontend/index.html in your browser
# OR serve with Python:
cd frontend
python -m http.server 3000
# Open http://localhost:3000
```

### Option B — Docker Compose (Recommended)
```bash
docker-compose up --build
# Frontend → http://localhost:3000
# Backend  → http://localhost:8000
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET    | `/api/health` | Health check + model info |
| POST   | `/api/upload` | Upload image/video for detection |
| WS     | `/ws/live` | WebSocket live camera detection |
| GET    | `/api/history` | List past sessions |
| GET    | `/api/history/{id}` | Get single session |
| DELETE | `/api/history/{id}` | Delete session |
| POST   | `/api/chat` | Chat about a session |
| GET    | `/api/export/csv/{id}` | Download CSV report |
| GET    | `/api/export/json/{id}` | Download JSON report |
| GET    | `/api/export/video/{id}` | Download annotated video |
| GET    | `/api/models` | List available models |
| POST   | `/api/models/switch` | Switch active model |

---

## ⚙️ Configuration

All settings are in the frontend UI:
- **Model**: YOLOv8n / s / m / x (nano → extra-large)
- **Confidence threshold**: 0.01 – 0.99
- **IoU threshold**: 0.01 – 0.99
- **Mode**: Fast (yolov8n) / Accurate (yolov8x)

---

## 🌐 Deployment

### Backend → Render / Railway / AWS
```bash
# Set environment variable if needed:
# YOLO_MODEL=yolov8n

# Health check URL: /api/health
```

### Frontend → Vercel / Netlify / GitHub Pages
Update the `API` constant at the top of `frontend/index.html`:
```js
const API = 'https://your-backend-url.com';
```

---

## 🔄 Swap Database

The `database.py` uses SQLite out of the box. To use **MongoDB**:

```python
# pip install motor
import motor.motor_asyncio
client = motor.motor_asyncio.AsyncIOMotorClient(MONGO_URL)
db     = client.visionai
```

To use **PostgreSQL**:
```python
# pip install asyncpg databases
DATABASE_URL = "postgresql+asyncpg://user:pass@host/db"
```

---

## 🤖 Upgrade AI Chat

Replace the `generate_chat_answer` function in `main.py` with a real LLM call:

```python
import anthropic

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

def generate_chat_answer(question, session):
    context = json.dumps(session.get("stats", {}))
    message = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": f"Detection data: {context}\n\nQuestion: {question}"
        }]
    )
    return message.content[0].text
```

---

## 📦 Tech Stack

| Layer | Tech |
|-------|------|
| Frontend | Vanilla HTML/CSS/JS (SPA, no build step) |
| Backend | FastAPI + Uvicorn |
| ML | YOLOv8 (ultralytics) |
| CV | OpenCV |
| DB | SQLite (swappable) |
| Live | WebSocket + base64 frames |
| Deploy | Docker Compose / Nginx |
