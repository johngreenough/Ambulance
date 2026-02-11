# Ambulance Zoning Optimization & Simulation (Toronto EMS)

This project turns the Toronto Open Data sources into a decision support workflow:

- Builds a **demand model** from paramedic incident volume and severity.
- Uses station locations + street travel times to optimize **zone assignments**.
- Runs a discrete-event **dispatch simulation** to estimate response performance.
- Exposes outputs in a small **DSS dashboard**.

## Data Sources

- https://open.toronto.ca/dataset/paramedic-services-incident-data/
- https://open.toronto.ca/dataset/ambulance-station-locations/
- https://open.toronto.ca/dataset/land-ambulance-response-time-standard/

The pipeline now reads local CSV files from `data/` directly.

Expected local files:
- incident files: yearly CSVs like `2021.csv`, `2022.csv`, `2023.csv`, `2024.csv` (or fallback `paramedic-services-incident-data-2020-2024.xlsx.csv`)
- station file: `ambulance_stations.csv`
- response standard file: `Response Time (2014 - 2024).csv` (or fallback `Land Ambulance Comm.csv`)

## Google Maps Integration (Street Knowledge)

This project uses Google Maps Distance Matrix API for realistic road-network travel times.

- Set `GOOGLE_MAPS_API_KEY` in `.env`.
- If no key is set, the system falls back to haversine + average speed estimates.
- Travel times are cached in `cache/travel_time_cache.json` to reduce repeated API calls.
- Route-aware option is enabled: the engine can query Google Maps Directions with alternative routes,
  then aggregate route times (for example `p75`) and feed that directly into optimization.

## Project Structure

- `ambulance_zoning/eda.ipynb`: local ingestion + EDA + cleaned outputs
- `ambulance_zoning/demand_model.ipynb`: demand ML model + evaluations
- `ambulance_zoning/optimization.ipynb`: zone optimization scenarios
- `ambulance_zoning/simulation.ipynb`: dispatch simulation scenarios
- `app.py`: Streamlit DSS (reads outputs)

## Quick Start

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Note: optimization uses IBM CPLEX through `docplex`.  
> Install IBM CPLEX so `docplex` can solve MIP models locally.
> The optimizer automatically limits candidate station choices per zone to stay within CPLEX Community Edition model-size limits.

2. Add env vars:

```bash
cp .env.example .env
# then set GOOGLE_MAPS_API_KEY in .env
```

3. Run the notebook pipeline (in order):

```bash
# 1) ambulance_zoning/eda.ipynb
# 2) ambulance_zoning/demand_model.ipynb
# 3) ambulance_zoning/optimization.ipynb
# 4) ambulance_zoning/simulation.ipynb
```

4. Launch dashboard:

```bash
streamlit run app.py
```

## Outputs

Generated in `output/`:

- `incidents_clean.csv`
- `stations_clean.csv`
- `response_standard_clean.csv`
- `demand_model.csv`
- `travel_time_matrix.csv`
- `zone_assignments.csv`
- `simulation_metrics.csv`

## Notebook Workflow

- `eda.ipynb` writes core clean files to `output/`
- `demand_model.ipynb` writes ML predictions and evaluation metrics
- `optimization.ipynb` writes optimized assignments
- `simulation.ipynb` writes replication-level and summary simulation results

## Modeling Notes

- Demand score = `incident_frequency * average_severity_weight`.
- Each neighborhood is assigned to one station via mixed-integer optimization.
- Capacity is enforced as weighted demand per station (`station_capacity_per_shift` in `config.yaml`).
- Simulation models queueing at stations and reports average/p90 response plus SLA compliance.

## Configuration

Edit `config.yaml` for:

- dataset slugs
- severity weights
- fallback speed
- station capacity
- route strategy (`best`, `average`, `p75`, `worst`) and number of alternatives considered
- simulation horizon and service-time assumptions

