# Vayu-Drishti — Backend

Two services:

1. **`server/`** — Node/Express API. This is the only thing the React frontend talks to.
2. **`ml-service/`** — Python/Flask + PyTorch. Runs the actual cyclone detection/classification model. Only `server/` talks to this; the frontend never calls it directly.

```
React frontend  →  Node/Express (port 5000)  →  Python/Flask ML service (port 8000)
   (Vite)              /api/predict                  /predict (PyTorch model)
                        /api/storms
                        /api/alerts
```

## 1. Install VS Code extensions (recommended, not required)
- **ESLint**
- **Python** (Microsoft) — for `ml-service`
- **Pylance**
- **Thunder Client** or **REST Client** — handy for testing `/api/predict` without the frontend

## 2. Install the Python ML service

```bash
cd ml-service
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Runs on **http://localhost:8000**. Check it's alive: open `http://localhost:8000/health` in a browser — you should see `{"ok": true, ...}`.

The model (`model.py`) is a ResNet18 backbone with an untrained classification head, so predictions are placeholders (`"demo": true` in the response) until you train it and point `CYCLONE_WEIGHTS` at a `.pt` file:
```bash
export CYCLONE_WEIGHTS=/path/to/your/trained_weights.pt   # Windows: set CYCLONE_WEIGHTS=...
python app.py
```

## 3. Install the Node/Express server

```bash
cd server
npm install
cp .env.example .env
npm run dev
```
Runs on **http://localhost:5000**. It reads `ML_SERVICE_URL` from `.env` (defaults to `http://localhost:8000`) to reach the Python service.

Packages installed (already in `package.json`, `npm install` gets all of them):
- `express` — the web server
- `cors` — lets the React dev server (different port) call this API
- `multer` — reads the uploaded image from the frontend's form
- `node-fetch` + `form-data` — forwards that image on to the Python service
- `dotenv` — reads `.env`

## 4. Connect the frontend

The React app already calls `/api/predict`, and its `vite.config.js` proxies `/api/*` to `http://localhost:5000` during development, so **nothing in the frontend needs to change**. Just run all three:

```bash
# terminal 1
cd ml-service && source venv/bin/activate && python app.py

# terminal 2
cd server && npm run dev

# terminal 3
cd vayu-drishti && npm run dev
```
Open the frontend URL (usually `http://localhost:5173`), go to **Forecast → Analyse a satellite image**, upload any image, click **Run analysis**. It now goes: React → Express → Flask → PyTorch → back up the chain, and the "Backend not connected" demo note disappears.

### If you deploy the frontend separately (not on localhost)
The Vite proxy only works in dev. For a built/deployed frontend, open `vayu-drishti/src/api.js` and change the fetch URL from `/api/predict` to your deployed Express URL, e.g. `https://your-api.example.com/api/predict`. You'll also need to add your frontend's domain to `cors()` in `server/index.js`:
```js
app.use(cors({ origin: 'https://your-frontend.example.com' }))
```

## 5. API reference

| Method | Route | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | — | `{ ok: true }` |
| POST | `/api/predict` | `multipart/form-data`, field `image` | `{ category, confidence, windKt, pressure, gradcamUrl, demo }` |
| GET | `/api/storms` | — | all demo storms (Fani, Amphan) for Replay |
| GET | `/api/storms/:id` | — | one storm |
| GET | `/api/alerts` | — | alert list |
| POST | `/api/alerts/:id/ack` | — | marks one alert acknowledged |

## 6. Next steps to make this real
- Replace the in-memory `alerts.js` and `storms.js` data with real PostgreSQL/PostGIS queries (your tech stack already lists these).
- Train `CycloneNet` in `model.py` on INSAT-3D imagery labelled with IMD best-track categories (IBTrACS), then set `CYCLONE_WEIGHTS`.
- Add a scheduled job (e.g. `node-cron` in `server/`) that pulls new MOSDAC imagery periodically and calls the ML service automatically, instead of waiting for a manual upload.
