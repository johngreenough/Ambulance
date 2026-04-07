from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
DATA = ROOT / "data"

MODULES_AVAILABLE = True
try:
    sys.path.insert(0, str(ROOT / "src"))
    from ambulance_zoning.demand_model import build_demand_model
    from ambulance_zoning.optimize import optimize_zone_assignments
    from ambulance_zoning.settings import load_config
    from ambulance_zoning.simulate import run_dispatch_simulation
except Exception:
    MODULES_AVAILABLE = False

    def load_config(root: Path) -> dict[str, Any]:
        with (root / "config.yaml").open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def build_demand_model(incidents: pd.DataFrame, severity_weights: dict[str, float], default_weight: float) -> pd.DataFrame:
        working = incidents.copy()

        def _w(val: Any) -> float:
            try:
                n = float(str(val))
                if n <= 1:
                    return 2.5
                if n <= 2:
                    return 2.2
                if n <= 3:
                    return 2.0
                if n <= 4:
                    return 1.8
                if n <= 8:
                    return 1.4
            except Exception:
                pass
            token = str(val).lower()
            for k, w in severity_weights.items():
                if k in token:
                    return w
            return default_weight

        working["severity_weight"] = working.get("severity", pd.Series(["Unknown"] * len(working))).apply(_w)
        demand = working.groupby("neighborhood", as_index=False).agg(
            frequency=("neighborhood", "size"),
            avg_severity_weight=("severity_weight", "mean"),
        )
        demand["demand_score"] = demand["frequency"] * demand["avg_severity_weight"]
        return demand.sort_values("demand_score", ascending=False).reset_index(drop=True)

    def optimize_zone_assignments(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Optimization module unavailable in notebook-only mode. Use `ambulance_zoning/optimization.ipynb`.")

    def run_dispatch_simulation(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Simulation module unavailable in notebook-only mode. Use `ambulance_zoning/simulation.ipynb`.")


@st.cache_data(show_spinner=False)
def load_outputs() -> dict[str, pd.DataFrame]:
    files = {
        "demand": OUTPUT / "demand_model.csv",
        "assignments": OUTPUT / "zone_assignments.csv",
        "stations": OUTPUT / "stations_clean.csv",
        "metrics": OUTPUT / "simulation_metrics.csv",
        "travel": OUTPUT / "travel_time_matrix.csv",
        "incidents_clean": OUTPUT / "incidents_clean.csv",
        "response_standard": OUTPUT / "response_standard_clean.csv",
    }
    missing = [k for k, p in files.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing output artifacts: "
            + ", ".join(missing)
            + ". Run notebooks in order: `ambulance_zoning/eda.ipynb` -> `demand_model.ipynb` -> `optimization.ipynb` -> `simulation.ipynb`."
        )
    data = {k: pd.read_csv(p) for k, p in files.items()}
    # optimization.ipynb outputs 'priority_weighted_demand'; app expects 'demand_score'
    if "priority_weighted_demand" in data["assignments"].columns:
        data["assignments"] = data["assignments"].rename(columns={"priority_weighted_demand": "demand_score"})
    return data


@st.cache_data(show_spinner=False)
def load_raw_incidents(data_dir: Path) -> pd.DataFrame:
    files = sorted(data_dir.glob("20*.csv"))
    if not files:
        fallback = data_dir / "paramedic-services-incident-data-2020-2024.xlsx.csv"
        files = [fallback] if fallback.exists() else []
    if not files:
        return pd.DataFrame()

    cols = [
        "ID",
        "Dispatch_Time",
        "Incident_Type",
        "Priority_Number",
        "Units_Arrived_At_Scene",
        "Forward_Sortation_Area",
    ]
    parts: list[pd.DataFrame] = []
    for f in files:
        try:
            df = pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False)
        except Exception:
            df = pd.read_csv(f, low_memory=False)
            for c in cols:
                if c not in df.columns:
                    df[c] = np.nan
            df = df[cols]
        parts.append(df)
    raw = pd.concat(parts, ignore_index=True)
    raw["Dispatch_Time"] = pd.to_datetime(raw["Dispatch_Time"], errors="coerce")
    raw["Priority_Number"] = pd.to_numeric(raw["Priority_Number"], errors="coerce")
    raw["Units_Arrived_At_Scene"] = pd.to_numeric(raw["Units_Arrived_At_Scene"], errors="coerce")
    raw["Forward_Sortation_Area"] = raw["Forward_Sortation_Area"].astype(str).str.strip().str.upper()
    raw["hour"] = raw["Dispatch_Time"].dt.hour
    raw["dow"] = raw["Dispatch_Time"].dt.day_name()
    return raw


def baseline_assignments(travel: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    if travel.empty:
        return pd.DataFrame(columns=["neighborhood", "station", "demand_score", "travel_time_minutes"])
    baseline = travel.sort_values("travel_time_minutes").groupby("neighborhood", as_index=False).first()
    baseline = baseline.merge(demand[["neighborhood", "demand_score"]], on="neighborhood", how="left")
    return baseline[["neighborhood", "station", "demand_score", "travel_time_minutes"]]


def weighted_avg_time(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    w = df["demand_score"].fillna(1.0).to_numpy()
    t = df["travel_time_minutes"].fillna(df["travel_time_minutes"].median()).to_numpy()
    return float(np.average(t, weights=w))


def weighted_p90_time(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    ordered = df.sort_values("travel_time_minutes")
    w = ordered["demand_score"].fillna(1.0)
    cut = 0.9 * float(w.sum())
    row = ordered.loc[w.cumsum() >= cut].head(1)
    return float(row["travel_time_minutes"].iloc[0]) if not row.empty else float(ordered["travel_time_minutes"].max())


def _is_whole(v: float) -> bool:
    return abs(v - round(v)) < 1e-9


def fmt_minutes(value: Any) -> str:
    if pd.isna(value):
        return "-"
    v = float(value)
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v >= 120:
        return f"{sign}{v / 60:.1f} hr"
    if v >= 10 or _is_whole(v):
        return f"{sign}{int(round(v))} min"
    return f"{sign}{v:.1f} min"


def fmt_seconds(value: Any) -> str:
    if pd.isna(value):
        return "-"
    v = float(value)
    if abs(v) >= 300:
        return fmt_minutes(v / 60.0)
    if _is_whole(v):
        return f"{int(round(v))} s"
    return f"{v:.1f} s"


def fmt_percent(value: Any, fraction: bool = True) -> str:
    if pd.isna(value):
        return "-"
    v = float(value)
    if fraction:
        v *= 100.0
    return f"{v:.1f}%"


def fmt_count(value: Any) -> str:
    if pd.isna(value):
        return "-"
    return f"{int(round(float(value))):,}"


def fmt_number(value: Any) -> str:
    if pd.isna(value):
        return "-"
    v = float(value)
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if _is_whole(v):
        return f"{int(round(v))}"
    return f"{v:.1f}"


def format_display_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        lc = str(col).lower()
        if "second" in lc:
            out[col] = out[col].apply(fmt_seconds)
        elif "minute" in lc or "travel_time" in lc or "response" in lc or "delta" in lc:
            out[col] = out[col].apply(fmt_minutes)
        elif "rate" in lc or "compliance" in lc or "utilization" in lc or "busy_fraction" in lc:
            fraction = float(out[col].dropna().max()) <= 1.5 if not out[col].dropna().empty else True
            out[col] = out[col].apply(lambda x: fmt_percent(x, fraction=fraction))
        elif "count" in lc or "calls" in lc or lc in {"cells"}:
            out[col] = out[col].apply(fmt_count)
        elif "demand" in lc:
            out[col] = out[col].apply(fmt_number)
        else:
            out[col] = out[col].apply(fmt_number)
    return out


def _station_color(station: str) -> tuple[int, int, int]:
    seed = abs(hash(station)) % 255
    return (
        int(50 + (seed % 205)),
        int(50 + ((seed * 37) % 205)),
        int(50 + ((seed * 73) % 205)),
    )


def _demand_cell_polygon(lon: float, lat: float, delta_lon: float, delta_lat: float) -> list[list[float]]:
    return [
        [lon - delta_lon, lat - delta_lat],
        [lon + delta_lon, lat - delta_lat],
        [lon + delta_lon, lat + delta_lat],
        [lon - delta_lon, lat + delta_lat],
        [lon - delta_lon, lat - delta_lat],
    ]


def build_zone_polygons(assignments: pd.DataFrame, demand: pd.DataFrame, mode: str = "demand_cells") -> pd.DataFrame:
    merged = assignments.merge(demand[["neighborhood", "lat", "lon"]], on="neighborhood", how="left")
    merged = merged.dropna(subset=["lat", "lon", "station"])
    if merged.empty:
        return pd.DataFrame(columns=["station", "neighborhood", "polygon", "zone_demand", "zone_count"])

    zones: list[dict[str, Any]] = []
    lat_span = float(merged["lat"].max() - merged["lat"].min()) if merged.shape[0] > 1 else 0.3
    lon_span = float(merged["lon"].max() - merged["lon"].min()) if merged.shape[0] > 1 else 0.3
    delta_lat = max(0.0015, lat_span / 140.0)
    delta_lon = max(0.0015, lon_span / 140.0)

    if mode != "demand_cells":
        mode = "demand_cells"

    zone_stats = merged.groupby("station", as_index=False).agg(
        zone_demand=("demand_score", "sum"),
        zone_count=("neighborhood", "size"),
    )
    zone_lookup = {
        row["station"]: {"zone_demand": float(row["zone_demand"]), "zone_count": int(row["zone_count"])}
        for _, row in zone_stats.iterrows()
    }

    for _, row in merged.iterrows():
        station = str(row["station"])
        r, g, b = _station_color(station)
        zones.append(
            {
                "station": station,
                "neighborhood": row["neighborhood"],
                "polygon": _demand_cell_polygon(float(row["lon"]), float(row["lat"]), delta_lon, delta_lat),
                "zone_demand": zone_lookup[station]["zone_demand"],
                "zone_count": zone_lookup[station]["zone_count"],
                "color_r": r,
                "color_g": g,
                "color_b": b,
            }
        )
    return pd.DataFrame(zones)


def zone_geojson_polygons(assignments: pd.DataFrame, demand: pd.DataFrame, mode: str = "demand_cells") -> dict[str, Any]:
    zones = build_zone_polygons(assignments, demand, mode=mode)
    features: list[dict[str, Any]] = []
    for _, row in zones.iterrows():
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [row["polygon"]]},
                "properties": {
                    "station": row["station"],
                    "neighborhood": row.get("neighborhood", ""),
                    "zone_demand": float(row["zone_demand"]),
                    "zone_count": int(row["zone_count"]),
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def report_html(metrics: dict[str, float], comparison: dict[str, float], assumptions: dict[str, Any]) -> str:
    return f"""
<html><body>
<h1>Toronto Ambulance Zoning Report</h1>
<h2>Operational KPIs</h2>
<ul>
<li>Avg response: {metrics.get("avg_response_minutes", 0):.2f} min</li>
<li>P90 response: {metrics.get("p90_response_minutes", 0):.2f} min</li>
<li>SLA compliance: {100*metrics.get("sla_compliance_rate", 0):.1f}%</li>
<li>Objective value: {metrics.get("objective_value", 0):.2f}</li>
</ul>
<h2>Before vs After</h2>
<ul>
<li>Baseline weighted avg: {comparison.get("baseline_avg", 0):.2f} min</li>
<li>Optimized weighted avg: {comparison.get("optimized_avg", 0):.2f} min</li>
<li>Improvement: {comparison.get("avg_improvement", 0):.2f} min</li>
</ul>
<h2>Assumptions</h2>
<pre>{json.dumps(assumptions, indent=2)}</pre>
</body></html>
"""


st.set_page_config(page_title="Ambulance Zoning DSS", layout="wide")
st.title("Toronto Ambulance Zoning Optimization & Simulation")
st.caption("Operational dashboard for shift briefing, planning, simulation, and policy testing.")
if not MODULES_AVAILABLE:
    st.info(
        "Notebook-only mode detected. Use notebooks for optimize/simulate pipeline runs: "
        "`ambulance_zoning/eda.ipynb`, `demand_model.ipynb`, `optimization.ipynb`, `simulation.ipynb`."
    )

try:
    outputs = load_outputs()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

config = load_config(ROOT)
raw_incidents = load_raw_incidents(DATA)
demand = outputs["demand"].copy()
stations = outputs["stations"].copy()
travel = outputs["travel"].copy()
response_standard = outputs["response_standard"].copy()
incidents_clean = outputs["incidents_clean"].copy()
metrics = outputs["metrics"].iloc[0].to_dict()
initial_assignments = outputs["assignments"].copy()

st.sidebar.header("Controls")
scenario = st.sidebar.selectbox(
    "Scenario selector",
    ["Baseline", "Optimized A", "Optimized B", "Storm day", "Maintenance day"],
    index=1,
)
if not raw_incidents.empty and pd.notna(raw_incidents["Dispatch_Time"]).any():
    dmin = raw_incidents["Dispatch_Time"].min().date()
    dmax = raw_incidents["Dispatch_Time"].max().date()
else:
    dmin, dmax = pd.Timestamp("2021-01-01").date(), pd.Timestamp("2024-12-31").date()
date_range = st.sidebar.date_input("Date range", (dmin, dmax))
preset = st.sidebar.selectbox("Priority weighting preset", ["Balanced", "Critical-first", "Volume-first"], index=0)
station_capacity = st.sidebar.slider("Station capacity", 2, 50, int(config["modeling"]["station_capacity_per_shift"]))
sim_days = st.sidebar.slider("Simulation days", 1, 30, int(config["simulation"]["days"]))
sim_reps = st.sidebar.slider("Replications", 1, 30, 10)
sim_scale = st.sidebar.slider("Call load scale", 0.5, 2.0, float(config["simulation"]["calls_per_day_scale"]), 0.1)

if "active_assignments" not in st.session_state:
    st.session_state.active_assignments = initial_assignments.copy()
if "sim_results" not in st.session_state:
    st.session_state.sim_results = None
if "compare_results" not in st.session_state:
    st.session_state.compare_results = None
if "solver_status" not in st.session_state:
    st.session_state.solver_status = "Loaded assignments from output."

if st.sidebar.button("Optimize", disabled=not MODULES_AVAILABLE):
    started = time.perf_counter()
    try:
        result = optimize_zone_assignments(demand, stations, travel, station_capacity)
        st.session_state.active_assignments = result.assignments
        st.session_state.solver_status = (
            f"Optimal solve complete in {time.perf_counter()-started:.2f}s, "
            f"objective={result.objective_value:.2f}"
        )
    except Exception as exc:
        st.session_state.solver_status = f"Optimization failed: {exc}"

if st.sidebar.button("Simulate", disabled=not MODULES_AVAILABLE):
    rows: list[dict[str, float]] = []
    for rep in range(sim_reps):
        m = run_dispatch_simulation(
            demand=demand,
            assignments=st.session_state.active_assignments,
            days=sim_days,
            service_time_mean=float(config["simulation"]["service_time_mean_minutes"]),
            service_time_std=float(config["simulation"]["service_time_std_minutes"]),
            calls_per_day_scale=sim_scale,
            response_standard=response_standard,
            random_seed=int(config["random_seed"]) + rep,
        )
        rows.append(
            {
                "replication": float(rep + 1),
                "avg_response_minutes": m.avg_response_minutes,
                "p90_response_minutes": m.p90_response_minutes,
                "calls_served": float(m.calls_served),
                "sla_compliance_rate": m.sla_compliance_rate,
            }
        )
    st.session_state.sim_results = pd.DataFrame(rows)

if st.sidebar.button("Compare"):
    base = baseline_assignments(travel, demand)
    opt = st.session_state.active_assignments
    st.session_state.compare_results = {
        "baseline_avg": weighted_avg_time(base),
        "optimized_avg": weighted_avg_time(opt),
        "baseline_p90": weighted_p90_time(base),
        "optimized_p90": weighted_p90_time(opt),
    }
    st.session_state.compare_results["avg_improvement"] = (
        st.session_state.compare_results["baseline_avg"] - st.session_state.compare_results["optimized_avg"]
    )

tabs = st.tabs(
    [
        "Overview",
        "Data & Assumptions",
        "Demand",
        "Optimization",
        "Simulation",
        "Comparison",
        "Sensitivity",
        "Export / Report",
    ]
)

with tabs[0]:
    st.subheader("Home: Operational Overview")

    # Infer SLA target from response standards (mirrors simulation.ipynb logic)
    rsp_plan = pd.to_numeric(
        response_standard.get("Plan in Minutes", pd.Series([], dtype=float)), errors="coerce"
    )
    sla_candidates = rsp_plan[(rsp_plan >= 3) & (rsp_plan <= 20)]
    sla_target = float(sla_candidates.median()) if not sla_candidates.empty else 9.0

    # Optimization metrics: demand-weighted travel times from active zone assignments
    opt = st.session_state.active_assignments
    opt_avg = weighted_avg_time(opt)
    opt_p90 = weighted_p90_time(opt)

    # Baseline metrics for delta comparison
    base = baseline_assignments(travel, demand)
    base_avg = weighted_avg_time(base)
    improvement = base_avg - opt_avg

    # SLA compliance: demand-weighted share of FSAs with travel_time <= SLA target
    if not opt.empty and "travel_time_minutes" in opt.columns:
        w = opt["demand_score"].fillna(1.0)
        within = w[opt["travel_time_minutes"].fillna(9999) <= sla_target].sum()
        sla_compliance = float(within / max(1.0, w.sum()))
    else:
        sla_compliance = 0.0

    # Peak station utilization: station carrying the largest share of total demand
    station_util = opt.groupby("station", as_index=False)["demand_score"].sum()
    station_util["busy_fraction"] = station_util["demand_score"] / max(1.0, station_util["demand_score"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Avg travel time (optimized)",
        fmt_minutes(opt_avg),
        delta=f"{fmt_minutes(improvement)} vs baseline",
        delta_color="normal",
    )
    k2.metric("P90 travel time", fmt_minutes(opt_p90))
    k3.metric(
        f"Within {fmt_minutes(sla_target)} SLA",
        fmt_percent(sla_compliance, fraction=True),
    )
    k4.metric(
        "Avg gap vs SLA",
        fmt_minutes(max(0.0, opt_avg - sla_target)),
        delta=f"SLA target: {fmt_minutes(sla_target)}",
        delta_color="off",
    )
    k5.metric("Peak station load", fmt_percent(station_util["busy_fraction"].max(), fraction=True))

    if {"lat", "lon"}.issubset(demand.columns):
        map_demand = demand.merge(
            st.session_state.active_assignments[["neighborhood", "station", "travel_time_minutes"]],
            on="neighborhood",
            how="left",
        ).dropna(subset=["lat", "lon"])
        map_stations = stations.dropna(subset=["lat", "lon"]).copy()
        zone_mode = "demand_cells"
        zone_polygons = build_zone_polygons(st.session_state.active_assignments, demand, mode=zone_mode)
        heat = pdk.Layer("HeatmapLayer", map_demand, get_position="[lon, lat]", get_weight="demand_score", opacity=0.6)
        zones_layer = pdk.Layer(
            "PolygonLayer",
            zone_polygons,
            get_polygon="polygon",
            get_fill_color="[color_r, color_g, color_b, 70]",
            get_line_color="[color_r, color_g, color_b, 220]",
            line_width_min_pixels=2,
            stroked=True,
            filled=True,
            pickable=True,
        )
        stations_layer = pdk.Layer(
            "ScatterplotLayer",
            map_stations,
            get_position="[lon, lat]",
            get_radius=350,
            get_fill_color=[30, 120, 230, 190],
            pickable=True,
        )
        speed = float(config["modeling"]["average_kmh_if_no_street_data"])
        ring = int((speed * 8.0 / 60.0) * 1000)
        rings_layer = pdk.Layer(
            "ScatterplotLayer",
            map_stations,
            get_position="[lon, lat]",
            get_radius=ring,
            get_fill_color=[0, 0, 0, 0],
            get_line_color=[80, 170, 255, 100],
            line_width_min_pixels=1,
            stroked=True,
            filled=False,
        )
        view = pdk.ViewState(latitude=float(map_demand["lat"].mean()), longitude=float(map_demand["lon"].mean()), zoom=10.8)
        st.pydeck_chart(pdk.Deck(layers=[zones_layer, heat, rings_layer, stations_layer], initial_view_state=view))
        st.caption(
            "Patrol areas are demand-cell polygons assigned to stations by optimization. "
            "No synthetic fallback rectangles are used."
        )
        legend = (
            zone_polygons.groupby(["station", "color_r", "color_g", "color_b"], as_index=False)
            .agg(zone_demand=("zone_demand", "max"), cells=("neighborhood", "nunique"))
            .sort_values("zone_demand", ascending=False)
            .head(12)
        )
        st.dataframe(format_display_df(legend), use_container_width=True)
    else:
        st.info("No coordinates available for map rendering.")

with tabs[1]:
    st.subheader("Data & Assumptions")
    d1, d2 = st.columns(2)
    d1.write("### Data quality")
    if raw_incidents.empty:
        d1.warning("Raw incident files were not found in expected local format.")
    else:
        miss = raw_incidents.isna().mean().sort_values(ascending=False).head(8).rename("missing_rate")
        d1.dataframe(miss.to_frame(), use_container_width=True)
        d1.write(f"Invalid timestamps: `{int(raw_incidents['Dispatch_Time'].isna().sum()):,}`")
        d1.write(f"Outlier units (>10): `{int((raw_incidents['Units_Arrived_At_Scene'] > 10).sum()):,}`")
    d2.write("### Assumptions")
    d2.json(
        {
            "travel_model": "Google Maps Distance Matrix with fallback",
            "service_time_distribution": {
                "mean_minutes": config["simulation"]["service_time_mean_minutes"],
                "std_minutes": config["simulation"]["service_time_std_minutes"],
            },
            "station_capacity": station_capacity,
            "priority_preset": preset,
            "scenario": scenario,
            "model_version": "streamlit-v2",
            "run_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )

with tabs[2]:
    st.subheader("Demand Model")
    w1, w2, w3 = st.columns(3)
    high_w = w1.slider("Critical/high weight", 1.0, 4.0, 2.2, 0.1)
    med_w = w2.slider("Medium/moderate weight", 1.0, 3.0, 1.4, 0.1)
    low_w = w3.slider("Low/default weight", 0.5, 2.0, 1.0, 0.1)
    recomputed = build_demand_model(
        incidents_clean,
        {"critical": high_w, "high": high_w, "medium": med_w, "moderate": med_w, "low": low_w},
        low_w,
    )
    recomputed = recomputed.merge(demand[["neighborhood", "lat", "lon"]], on="neighborhood", how="left")
    if not raw_incidents.empty:
        p1, p2 = st.columns(2)
        p1.write("Hourly pattern")
        p1.bar_chart(raw_incidents.groupby("hour").size())
        p2.write("Day-of-week pattern")
        p2.bar_chart(raw_incidents.groupby("dow").size())
    st.write("Top demand zones")
    st.dataframe(format_display_df(recomputed.sort_values("demand_score", ascending=False).head(25)), use_container_width=True)

with tabs[3]:
    st.subheader("Optimization Builder")
    o1, o2, o3 = st.columns(3)
    zone_type = o1.selectbox("Zone type", ["FSA district", "Hex proxy", "k-means proxy", "Custom polygon (future)"])
    k = o2.slider("Number of zones (k)", 5, 60, 25)
    amb = o3.slider("Ambulances available", 5, 80, 30)
    c1, c2, c3, c4 = st.columns(4)
    min_amb = c1.slider("Min ambulances/zone", 0, 5, 1)
    util_cap = c2.slider("Workload cap", 0.5, 2.0, 1.0, 0.05)
    must_cover = c3.checkbox("Must-cover critical areas", value=True)
    equity = c4.checkbox("Equity constraint", value=True)
    objective = st.selectbox("Objective", ["Min expected response", "Min p90 proxy", "Severity weighted", "Multi-objective"])
    st.info(f"Solver status: {st.session_state.solver_status}")
    st.dataframe(
        format_display_df(st.session_state.active_assignments.sort_values("demand_score", ascending=False)),
        use_container_width=True,
    )
    st.write(
        {
            "zone_type": zone_type,
            "k": k,
            "ambulances_available": amb,
            "min_ambulances_per_zone": min_amb,
            "utilization_cap": util_cap,
            "must_cover": must_cover,
            "equity_enabled": equity,
            "objective": objective,
        }
    )

with tabs[4]:
    st.subheader("Simulation Sandbox")
    s1, s2, s3 = st.columns(3)
    arrival = s1.selectbox("Arrival process", ["Poisson", "Empirical replay (proxy)"])
    dispatch = s2.selectbox("Dispatch policy", ["Closest available", "Zone-first (proxy)", "Priority-first (proxy)"])
    redeploy = s3.selectbox("Redeployment policy", ["Static posting", "Move-up (proxy)"])
    st.caption("Use sidebar `Simulate` to run replications.")
    sim_df = st.session_state.sim_results
    if sim_df is None:
        st.info("No simulation results yet.")
    else:
        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Avg response mean", fmt_minutes(sim_df["avg_response_minutes"].mean()))
        sm2.metric("Avg response std", fmt_minutes(sim_df["avg_response_minutes"].std(ddof=0)))
        sm3.metric("P90 mean", fmt_minutes(sim_df["p90_response_minutes"].mean()))
        sm4.metric("SLA mean", fmt_percent(sim_df["sla_compliance_rate"].mean(), fraction=True))
        st.line_chart(sim_df.set_index("replication")[["avg_response_minutes", "p90_response_minutes"]])

with tabs[5]:
    st.subheader("Before vs After Comparison")
    base = baseline_assignments(travel, demand)
    opt = st.session_state.active_assignments
    cmp = st.session_state.compare_results
    if cmp is None:
        cmp = {
            "baseline_avg": weighted_avg_time(base),
            "optimized_avg": weighted_avg_time(opt),
            "baseline_p90": weighted_p90_time(base),
            "optimized_p90": weighted_p90_time(opt),
        }
        cmp["avg_improvement"] = cmp["baseline_avg"] - cmp["optimized_avg"]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Baseline avg", fmt_minutes(cmp["baseline_avg"]))
    b2.metric("Optimized avg", fmt_minutes(cmp["optimized_avg"]), delta=fmt_minutes(cmp["avg_improvement"]))
    b3.metric("Baseline p90", fmt_minutes(cmp["baseline_p90"]))
    b4.metric("Optimized p90", fmt_minutes(cmp["optimized_p90"]))
    diff = opt.merge(
        base[["neighborhood", "travel_time_minutes"]].rename(columns={"travel_time_minutes": "baseline_minutes"}),
        on="neighborhood",
        how="left",
    )
    diff["delta_minutes"] = diff["baseline_minutes"] - diff["travel_time_minutes"]
    st.dataframe(
        format_display_df(
            diff[["neighborhood", "station", "baseline_minutes", "travel_time_minutes", "delta_minutes", "demand_score"]]
            .sort_values("delta_minutes", ascending=False)
        ),
        use_container_width=True,
    )

with tabs[6]:
    st.subheader("Policy & Sensitivity")
    sh1, sh2, sh3 = st.columns(3)
    demand_shock = sh1.slider("Downtown demand shock (%)", -30, 60, 20, 5)
    travel_shock = sh2.slider("Snowstorm travel + (%)", 0, 80, 30, 5)
    amb_delta = sh3.slider("Ambulance count delta", -10, 10, -2)
    if st.button("Run sensitivity"):
        s_demand = demand.copy()
        s_demand["is_downtown"] = s_demand["neighborhood"].astype(str).str[:2].isin({"M4", "M5", "M6"})
        s_demand.loc[s_demand["is_downtown"], "demand_score"] *= 1 + demand_shock / 100.0
        s_travel = travel.copy()
        s_travel["travel_time_minutes"] *= 1 + travel_shock / 100.0
        new_cap = max(1, station_capacity + amb_delta)
        sen = optimize_zone_assignments(s_demand.drop(columns=["is_downtown"]), stations, s_travel, new_cap)
        base_avg = weighted_avg_time(st.session_state.active_assignments)
        sen_avg = weighted_avg_time(sen.assignments)
        sensitivity = pd.DataFrame(
            [
                {"factor": "Downtown demand", "value": demand_shock, "impact_avg_minutes": sen_avg - base_avg},
                {"factor": "Snowstorm travel", "value": travel_shock, "impact_avg_minutes": sen_avg - base_avg},
                {"factor": "Ambulance delta", "value": amb_delta, "impact_avg_minutes": sen_avg - base_avg},
            ]
        )
        st.dataframe(format_display_df(sensitivity), use_container_width=True)
        st.bar_chart(sensitivity.set_index("factor")["impact_avg_minutes"])

with tabs[7]:
    st.subheader("Outputs & Integration")
    active = st.session_state.active_assignments
    base = baseline_assignments(travel, demand)
    comparison = st.session_state.compare_results or {
        "baseline_avg": weighted_avg_time(base),
        "optimized_avg": weighted_avg_time(active),
        "avg_improvement": weighted_avg_time(base) - weighted_avg_time(active),
    }
    st.download_button(
        "Download station assignments (CSV)",
        data=active.to_csv(index=False).encode("utf-8"),
        file_name="zone_assignments_export.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download zones (GeoJSON)",
        data=json.dumps(zone_geojson_polygons(active, demand, mode="demand_cells"), indent=2).encode("utf-8"),
        file_name="zones.geojson",
        mime="application/geo+json",
    )
    st.download_button(
        "Download summary report (HTML)",
        data=report_html(metrics, comparison, config).encode("utf-8"),
        file_name="ambulance_zoning_report.html",
        mime="text/html",
    )
    hv1, hv2 = st.columns(2)
    hv1.metric("Scenario", scenario)
    hv1.metric("Solver status", st.session_state.solver_status)
    hv2.metric("Weighted avg travel", fmt_minutes(weighted_avg_time(active)))
    hv2.metric("Weighted p90 travel", fmt_minutes(weighted_p90_time(active)))
    st.dataframe(format_display_df(active.sort_values("demand_score", ascending=False).head(20)), use_container_width=True)

