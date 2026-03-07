# EvoSim Dashboard - Portfolio Export Guide

## Files to Copy

Copy the entire `frontend/dashboard/` folder to your portfolio project:

```
frontend/dashboard/
├── index.html    # Main HTML structure
├── style.css     # All styling (dark theme, grid layout, etc.)
└── app.js        # API calls, rendering logic, event handlers
```

## File Summary

| File | Purpose | Lines |
|------|---------|-------|
| `index.html` | Dashboard layout with evolution controls, status display, runs table, genome viewer | ~92 |
| `style.css` | Dark theme styling, responsive grid, form elements, canvas styling | ~285 |
| `app.js` | API integration, status polling, mask/robot rendering, all interactivity | ~490 |

## Integration Options

### Option A: Static Demo (No Backend)
Best for: Portfolio showcase without running server

**Changes needed in `app.js`:**
```javascript
// Replace API_URL line at top
const API_URL = null; // Demo mode

// Add mock data for demonstration
const DEMO_MODE = true;
const MOCK_RUNS = [
  { run_id: "hill_climber_demo", algorithm: "hill_climber", generations: 50, best_fitness: 0.8234 },
  { run_id: "genetic_demo", algorithm: "genetic", generations: 100, best_fitness: 0.9156 },
  { run_id: "afpo_demo", algorithm: "afpo", generations: 75, best_fitness: 0.8891 }
];
```

### Option B: Connected to Deployed Backend
Best for: Full working demo

1. Deploy backend to Railway/Render/Heroku
2. Update `API_URL` in `app.js`:
```javascript
const API_URL = "https://your-backend-url.railway.app";
```

### Option C: Local Development Instructions
Best for: Recruiters who want to run it locally

Provide README with:
```bash
# Terminal 1: Backend
cd backend
pip install -r requirements.txt
python api.py

# Terminal 2: Frontend
cd frontend/dashboard
python -m http.server 8000
# Open http://localhost:8000
```

## Instructions for Claude (Portfolio Integration)

When integrating into your portfolio, give Claude these instructions:

---

**Prompt for Claude:**

```
I'm adding an EvoSim Dashboard to my portfolio. Here are the files:
- index.html (main structure)
- style.css (dark theme styling)
- app.js (API logic and rendering)

Please help me:

1. [CHOOSE ONE]
   a) Convert to demo mode with mock data (no backend needed)
   b) Update API_URL to point to: [YOUR_BACKEND_URL]
   c) Integrate into my existing portfolio framework: [React/Vue/Next.js/etc.]

2. Modifications needed:
   - Update page title/branding if needed
   - [Optional] Add navigation back to main portfolio
   - [Optional] Add project description section
   - Ensure styles don't conflict with portfolio CSS

3. The dashboard features:
   - Evolution algorithm controls (Hill Climber, Genetic, AFPO)
   - Real-time status with progress bar
   - Completed runs table with view/delete actions
   - Genome visualization (8x8 grid + robot structure canvas)
   - Seed population selection for chained runs
```

---

## Backend Deployment (If Needed)

### Required Backend Files
```
backend/
├── api.py              # FastAPI server
├── database.py         # SQLite persistence
├── robot.py            # Genome to robot conversion
├── genome/
│   └── cppn.py         # CPPN genome class
├── algorithms/
│   ├── base.py
│   ├── hill_climber.py
│   ├── genetic.py
│   ├── afpo.py
│   └── pipeline.py
├── simulator.py        # Taichi physics (optional for API-only)
configs/
└── config.yaml         # Simulation parameters
```

### Backend Dependencies
```
fastapi
uvicorn
numpy
pydantic
taichi  # Only needed if running simulations
pyyaml
```

### Deploy to Railway (Recommended)
1. Create `requirements.txt` with dependencies
2. Add `Procfile`: `web: uvicorn api:app --host 0.0.0.0 --port $PORT`
3. Push to GitHub, connect to Railway
4. Set any environment variables needed

## Quick Start for Portfolio

**Minimal steps to add as a portfolio project:**

1. Copy `frontend/dashboard/*` to your portfolio's projects folder
2. Rename folder to `evosim` or similar
3. Edit `app.js` line 2:
   ```javascript
   const API_URL = null;  // or your deployed backend URL
   const DEMO_MODE = true;
   ```
4. Add mock data functions (see Option A above)
5. Link from your portfolio's projects page

## Features to Highlight in Portfolio

- Real-time WebSocket/polling for evolution progress
- Canvas-based robot structure visualization
- Responsive CSS Grid layout
- Dark theme UI design
- CRUD operations (create runs, view, delete)
- Algorithm selection with parameter configuration
