# Monte Carlo Option Pricing Lab

A full-stack quantitative finance web application that combines a research-grade Monte Carlo pricing engine with a production-style web interface.

## Features

### Supported Products
- **European Options** (Call/Put)
- **American Options** (Call/Put, Longstaff–Schwartz early exercise)
- **Asian Options** (Arithmetic Average)
- **Barrier Options** (Up/Down, In/Out)
- **Digital Options** (Cash-or-Nothing)

### Quantitative Methods
- Standard Monte Carlo simulation
- Variance reduction techniques:
  - Antithetic variates
  - Control variates for European and American options (Black–Scholes benchmark)
- 95% confidence intervals
- Greeks computation (Delta via pathwise estimator)

### Technology Stack
- **Backend**: FastAPI (Python)
- **Frontend**: Next.js + TypeScript
- **Database**: Supabase (PostgreSQL)
- **Quant Engine**: Pure Python (`mc_core/`)

## Project Structure

```
mc-option-engine/
├── mc_core/                    # Pure Python quant library
│   ├── volatility.py           # Volatility models
│   ├── models.py               # GBM asset dynamics
│   ├── payoffs.py              # Option payoffs
│   ├── engine.py               # Monte Carlo engine
│   ├── greeks.py               # Greeks estimators
│   ├── black_scholes.py        # Analytical formulas
│   └── tests/                  # Unit tests
├── backend/                    # FastAPI backend
│   ├── app/
│   │   ├── main.py             # App entry point
│   │   ├── routers/            # API endpoints
│   │   ├── schemas/            # Pydantic models
│   │   └── services/           # Business logic
│   └── requirements.txt
├── frontend/                   # Next.js frontend
│   ├── src/
│   │   ├── app/                # Pages
│   │   ├── components/         # React components
│   │   └── lib/                # Utilities
│   └── package.json
├── supabase/                   # Database migrations
│   └── migrations/
├── .env                        # Environment variables
└── pyproject.toml              # Python project config
```

## Quick Start

### Prerequisites
- Python 3.10+
- Node.js 18+
- Supabase account

### Backend Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e ".[dev,backend]"

# Copy environment file and configure
cp .env.example .env
# Edit .env with your Supabase credentials

# Run backend server
cd backend
uvicorn app.main:app --reload
```

### Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Run development server
npm run dev
```

### Running Tests

```bash
# Run quant library tests
pytest mc_core/tests/ -v

# Run with coverage
pytest mc_core/tests/ --cov=mc_core
```

## API Usage

### Price an Option

```bash
curl -X POST http://localhost:8000/v1/price \
  -H "Content-Type: application/json" \
  -d '{
    "product": {
      "type": "EUROPEAN_CALL",
      "S0": 100,
      "K": 100,
      "T": 1.0
    },
    "market": {
      "r": 0.05,
      "q": 0.0
    },
    "vol": {
      "mode": "constant",
      "params": { "sigma": 0.2 }
    },
    "mc": {
      "paths": 100000,
      "steps": 1,
      "variance_reduction": {
        "antithetic": true,
        "control_variate": false
      }
    }
  }'
```

### Response

```json
{
  "price": 10.45,
  "stderr": 0.03,
  "ci95": [10.39, 10.51],
  "greeks": { "delta": 0.64 },
  "runtime_ms": 150,
  "n_paths": 100000
}
```

## Environment Variables

See `.env.example` for all configuration options:

- `SUPABASE_URL` - Your Supabase project URL
- `SUPABASE_ANON_KEY` - Supabase anonymous key
- `CORS_ORIGINS` - Allowed CORS origins
- `MAX_MC_PATHS` - Maximum Monte Carlo paths (default: 1,000,000)

## License

Amanda Achiangia reserves all rights in the original project materials she owns. Commercial use requires her prior express written permission. See [LICENSE](LICENSE) for the full terms.

Any rights validly granted for earlier versions remain in effect for those versions.
