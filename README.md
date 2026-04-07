# Ambulance Zoning Optimization & Simulation (Toronto EMS)

A decision-support workflow for Toronto EMS that models paramedic demand, optimizes ambulance station zone assignments, and simulates dispatch performance. Results are surfaced in an interactive Streamlit dashboard.

**Live dashboard:** https://ambulance-mse433-final-proj-john-g.streamlit.app/

---

## How it works

The project is a four-stage notebook pipeline followed by a dashboard:

| Stage | Notebook | What it does |
|---|---|---|
| 1 | `eda.ipynb` | Ingests raw CSVs, cleans data, computes EDA metrics, writes core output files |
| 2 | `demand_model.ipynb` | Builds an ML demand model (incident frequency × severity weight), cross-validates, writes predictions |
| 3 | `optimization.ipynb` | Assigns neighborhoods to stations via mixed-integer optimization (Gurobi), respects capacity constraints |
| 4 | `simulation.ipynb` | Runs discrete-event dispatch simulation over multiple scenarios, reports response times and SLA compliance |
| 5 | `statistical_analysis.ipynb` | Post-hoc statistical tests (Kruskal-Wallis, Dunn) comparing scenario performance |
| — | `app.py` | Streamlit dashboard that reads all `output/` CSVs and visualises results |

---

## Data sources

Download from Toronto Open Data and place in `data/`:

| File | Source |
|---|---|
| `2021.csv`, `2022.csv`, `2023.csv`, `2024.csv` | [Paramedic Services Incident Data](https://open.toronto.ca/dataset/paramedic-services-incident-data/) |
| `ambulance_stations.csv` | [Ambulance Station Locations](https://open.toronto.ca/dataset/ambulance-station-locations/) |
| `Response Time (2014 - 2024).csv` | [Land Ambulance Response Time Standard](https://open.toronto.ca/dataset/land-ambulance-response-time-standard/) |

Fallback filenames are also accepted: `paramedic-services-incident-data-2020-2024.xlsx.csv` and `Land Ambulance Comm.csv`.

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** the optimization stage requires a Gurobi licence (`gurobipy`). Academic licences are free at gurobi.com.

### Google Maps API (optional)

Street-network travel times come from the Google Maps Distance Matrix API. Without a key the system falls back to haversine + 35 km/h average speed.

```bash
cp .env.example .env
# Set GOOGLE_MAPS_API_KEY=your_key in .env
```

Travel times are cached in `cache/travel_time_cache.json` so repeated runs don't re-query the API.

---

## Running the pipeline

Open and run the notebooks **in order** in Jupyter or VS Code:

```
ambulance_zoning/eda.ipynb
ambulance_zoning/demand_model.ipynb
ambulance_zoning/optimization.ipynb
ambulance_zoning/simulation.ipynb
ambulance_zoning/statistical_analysis.ipynb   # optional, for hypothesis testing
```

Each notebook writes its outputs to `output/` before the next one reads them.

### Launch the dashboard

```bash
streamlit run app.py
```

---

## Configuration

Edit `config.yaml` to change model parameters:

```yaml
random_seed: 42

modeling:
  station_capacity_per_shift: 5        # max weighted demand units per station
  average_kmh_if_no_street_data: 35.0  # fallback speed when no Google Maps key

simulation:
  days: 14                             # simulation horizon
  calls_per_day_scale: 1.0             # scale factor on call volume
  service_time_mean_minutes: 20        # mean on-scene + transport time
  service_time_std_minutes: 5
```

---

## Outputs

All files are written to `output/`:

| File | Produced by |
|---|---|
| `incidents_clean.csv` | `eda.ipynb` |
| `stations_clean.csv` | `eda.ipynb` |
| `response_standard_clean.csv` | `eda.ipynb` |
| `neighborhood_centroids.csv` | `eda.ipynb` |
| `eda_*.csv` | `eda.ipynb` (various EDA tables) |
| `demand_model.csv` | `demand_model.ipynb` |
| `demand_cv_*.csv`, `demand_ml_*.csv` | `demand_model.ipynb` (evaluation) |
| `travel_time_matrix.csv` | `optimization.ipynb` |
| `zone_assignments.csv` | `optimization.ipynb` |
| `optimization_scenario_summary.csv` | `optimization.ipynb` |
| `simulation_metrics.csv` | `simulation.ipynb` |
| `simulation_replications.csv` | `simulation.ipynb` |
| `simulation_scenario_summary.csv` | `simulation.ipynb` |
| `stat_*.csv`, `stat_*.png` | `statistical_analysis.ipynb` |

---

## Modeling notes

- **Demand score** = `incident_frequency × average_severity_weight` per neighborhood (FSA).
- **Optimization** assigns each neighborhood to exactly one station; total weighted demand per station is capped at `station_capacity_per_shift`.
- **Simulation** models a queueing system at each station and reports mean, p90 response times, and % of calls meeting the SLA threshold.
- **Route strategy** (set in `config.yaml` or overridden in the optimization notebook): `best`, `average`, `p75`, or `worst` across alternative Google Maps routes.
