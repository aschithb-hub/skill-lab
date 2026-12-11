# Customer Support Ticket Triage

An LLM-powered customer support triage application built with **FastAPI**, **Pydantic**, **SQLite**, **Tailwind CSS**, and **Chart.js**.

## Problem Statement

Support teams at **fast food chains**, **e-commerce storefronts**, and **fintech companies** lose hours manually reading, categorizing, prioritizing, and routing incoming customer tickets. Slow triage delays urgent resolutions (like duplicate charges, food allergen mix-ups, or account takeovers) and increases customer churn.

This app automates first-touch triage:
- **Classify** tickets into `Billing`, `Bug report`, `Account`, `Order/Delivery`, or `Other`.
- **Prioritize** urgency from `P1` (Critical) to `P4` (Low).
- **Detect sentiment** (`Angry`, `Frustrated`, `Neutral`, `Positive`).
- **Route** to the right team (`Payments team`, `Engineering`, `Account Support`, `Operations`, `General Support`).
- **Draft** an empathetic, concise, actionable first reply ready for one-click copy or editing.

---

## Architecture & Tech Stack

- **Backend:** Python 3.11+, FastAPI, Uvicorn
- **LLM Integration:** OpenAI-compatible SDK (`openai.OpenAI`) targeting Groq (`openai/gpt-oss-120b`) or any OpenAI-compatible endpoint
- **Structured Validation & Retry:** Pydantic v2 schemas (`TicketInput`, `TriageResult`) with an automatic **3-attempt retry loop** that feeds JSON/validation errors back to the model
- **Concurrency:** `asyncio.gather` with `asyncio.Semaphore(5)` for fast, rate-limit-safe CSV batch processing
- **Persistence:** SQLite (`tickets.db`) storing triaged tickets and aggregate analytics
- **Frontend:** Single-page HTML5 + Tailwind CSS + Vanilla JavaScript + Chart.js

### Project Structure

```text
.
├── main.py              # FastAPI app, REST endpoints, CSV batch handler, static UI serving
├── database.py          # SQLite setup, CRUD helpers, and Chart.js aggregation queries
├── llm_service.py       # Pydantic schemas, system prompt, and 3-attempt LLM retry loop
├── generate_data.py     # Generates 35 sample tickets + 20 hand-labeled test tickets
├── evaluate.py          # Runs the 20-ticket benchmark and reports accuracy metrics
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── Procfile             # Render / Heroku start command
├── render.yaml          # One-click Render Blueprint deployment config
├── data/
│   ├── sample_tickets.csv
│   └── labeled_test_set.csv
└── static/
    └── index.html       # Ticket Triage Assistant UI & live analytics dashboard
```

---

## Setup & Local Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Groq (or OpenAI-compatible) API key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```env
   LLM_API_KEY=your_key_here
   LLM_BASE_URL=https://api.groq.com/openai/v1
   LLM_MODEL=openai/gpt-oss-120b
   ```

3. **Generate sample and evaluation datasets:**
   ```bash
   python generate_data.py
   ```

4. **Start the FastAPI server:**
   ```bash
   uvicorn main:app --reload
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

---

## Evaluation & Accuracy Benchmark

Run the automated benchmark across all **20 hand-labeled test tickets** in `data/labeled_test_set.csv`:

```bash
python evaluate.py
```

Observed results from `python evaluate.py` (using `openai/gpt-oss-120b` via Groq):

| Metric | Score |
| --- | --- |
| **Category Accuracy** | `100.0% (20/20)` |
| **Priority Accuracy** | `100.0% (20/20)` |
| **Routing (Team) Accuracy** | `100.0% (20/20)` |
| **Overall Accuracy (Exact-Match)** | `100.0% (20/20)` |

---

## Deployment (Render)

This repository includes both `render.yaml` and `Procfile` for one-click deployment on Render:

1. Push this project to a GitHub repository.
2. On [Render](https://render.com), create a **New Blueprint** (uses `render.yaml`) or a **New Web Service** (uses `Procfile`: `web: uvicorn main:app --host 0.0.0.0 --port $PORT`).
3. Add your `LLM_API_KEY` environment variable in the Render dashboard.

**Live Demo URL:** `[Add your deployed Render URL here]`

---

## Screenshots

- **Input & CSV Batch Upload:** `[Add screenshot of Ticket Triage Assistant input card]`
- **Result Card & Chart.js Dashboard:** `[Add screenshot of Ticket Result & Category/Priority chart]`
- **Filtered Tickets Table:** `[Add screenshot of bottom tickets table]`
