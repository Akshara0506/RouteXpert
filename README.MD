# 📦 RouteXpert — Multi-Strategy Algorithmic Framework for Smart Delivery Route Optimization

> **Multi-City Delivery Route Dataset** · India  
> A structured, real-world-style dataset capturing last-mile delivery parameters across major Indian cities — designed for route optimization, vehicle routing problem (VRP) research, time-window scheduling, priority-based dispatching, and geospatial analytics.

---

## 🧭 Dataset Overview

**`delivery_dataset.csv`** is a curated logistics dataset representing 15 delivery orders spanning 8 Indian cities. Each record encodes a complete delivery profile — from geocoordinates and order value to weight constraints, priority tiers, and service time windows.

**Problem domains it supports:**
- **Vehicle Routing Problem (VRP)** — Multi-stop route optimization with time window constraints
- **Priority-Based Scheduling** — HIGH / MEDIUM / LOW tier dispatch sequencing
- **Geospatial Clustering** — Grouping deliveries by proximity using lat/lon coordinates
- **Weight & Capacity Planning** — Fleet load balancing based on `weight_kg`
- **Revenue-Weighted Routing** — Optimizing routes by `order_value` alongside distance
- **Time Window Optimization** — Ensuring deliveries fall within customer-specified intervals
- **ETA & Service Time Modeling** — Estimating realistic stop durations with `service_time_min`

---

## 📋 Dataset Schema

| Column | Type | Description | Example |
|---|---|---|---|
| `delivery_id` | `string` | Unique delivery order identifier | `D001` |
| `customer_name` | `string` | Recipient full name | `Arjun Sharma` |
| `address` | `string` | Street-level delivery address | `12 MG Road` |
| `city` | `string` | City of delivery | `Coimbatore` |
| `latitude` | `float` | GPS latitude (decimal degrees) | `11.0168` |
| `longitude` | `float` | GPS longitude (decimal degrees) | `76.9558` |
| `order_value` | `integer` | Order value in Indian Rupees (₹) | `1200` |
| `weight_kg` | `float` | Package weight in kilograms | `2.5` |
| `priority` | `string` | Delivery priority tier | `HIGH` / `MEDIUM` / `LOW` |
| `time_window_start` | `string` | Earliest acceptable delivery time (HH:MM) | `09:00` |
| `time_window_end` | `string` | Latest acceptable delivery time (HH:MM) | `12:00` |
| `service_time_min` | `integer` | Time required at delivery location (minutes) | `10` |

---

## 📊 Dataset Statistics

| Metric | Value |
|---|---|
| Total Records | 15 deliveries |
| Cities Covered | 8 (Coimbatore, Chennai, Bangalore, Pune, Kolkata, Kochi, Hyderabad, Mumbai, Delhi) |
| Priority — HIGH | 7 deliveries |
| Priority — MEDIUM | 4 deliveries |
| Priority — LOW | 4 deliveries |
| Order Value Range | ₹430 – ₹3,200 |
| Weight Range | 0.5 kg – 5.5 kg |
| Service Time Range | 4 min – 20 min |
| Time Window Width | 3 – 6 hours per delivery |
| Geographic Span | South India to North India (lat 9.9° – 28.6°, lon 72.8° – 88.3°) |

---

## 🗺️ City Distribution

| City | Deliveries | Avg Order Value (₹) | Avg Weight (kg) |
|---|---|---|---|
| Coimbatore | 5 | ₹922 | 1.42 |
| Chennai | 2 | ₹1,100 | 1.65 |
| Bangalore | 1 | ₹2,100 | 4.00 |
| Pune | 1 | ₹650 | 0.80 |
| Kolkata | 1 | ₹1,800 | 3.20 |
| Kochi | 1 | ₹950 | 1.50 |
| Hyderabad | 1 | ₹720 | 1.00 |
| Mumbai | 1 | ₹3,200 | 5.50 |
| Delhi | 1 | ₹2,800 | 4.80 |

---

## 🏗️ Data Architecture Diagram

```mermaid
flowchart TD
    A([📦 Raw Delivery Orders]) --> B[delivery_dataset.csv]

    B --> C{Field Categories}

    C --> D[🆔 Identity Fields\ndelivery_id · customer_name\naddress · city]
    C --> E[🌍 Geospatial Fields\nlatitude · longitude]
    C --> F[💰 Order Fields\norder_value · weight_kg]
    C --> G[⚡ Scheduling Fields\npriority · time_window_start\ntime_window_end · service_time_min]

    D & E & F & G --> H{Downstream Use Cases}

    H --> H1[🗺️ Route Optimization\nVRP · TSP · Nearest Neighbor\nGoogle OR-Tools · OpenRouteService]
    H --> H2[📍 Geospatial Clustering\nK-Means · DBSCAN on lat/lon\nfolium · geopandas]
    H --> H3[⏱️ Time-Window Scheduling\nConstraint Programming\nHeuristic Dispatching]
    H --> H4[⚖ Capacity Planning\nBin-Packing · Fleet Sizing\nWeight-based vehicle allocation]
    H --> H5[📊 Analytics & EDA\nPriority distribution · City heatmaps\nOrder value correlations]
    H --> H6[🤖 ML Modeling\nDelivery time prediction\nPriority classification\nDemand forecasting]

    H1 --> I[Optimized Delivery Schedule\nOrdered Route · ETA per stop]
    H2 --> J[Zone Clusters\nDelivery Hub Assignment]
    H3 --> K[Feasibility Check\nSLA Compliance Report]
    H4 --> L[Vehicle Load Plan\nFleet Utilization %]
    H5 --> M[Business Intelligence\nRevenue by City · Priority KPIs]
    H6 --> N[Predictive Models\nClassifiers · Regressors]
```

---

## 📂 Repository Structure

```
delivery-dataset/
│
├── delivery_dataset.csv          # Primary dataset (15 delivery records)
├── README.md                     # Dataset documentation
│
├── notebooks/                    # (suggested) Analysis notebooks
│   ├── 01_eda.ipynb              # Exploratory data analysis
│   ├── 02_geospatial.ipynb       # Map visualization & clustering
│   ├── 03_vrp_routing.ipynb      # Vehicle routing optimization
│   └── 04_ml_modeling.ipynb      # Predictive model experiments
│
└── outputs/                      # (suggested) Generated artifacts
    ├── route_map.html             # Interactive folium route map
    └── cluster_report.csv        # City/zone cluster assignments
```

---

## 🚀 Quick Start

### Load the dataset

```python
import pandas as pd

df = pd.read_csv("delivery_dataset.csv")
print(df.shape)       # (15, 12)
print(df.dtypes)
print(df.head())
```

### Parse time windows

```python
from datetime import datetime

def parse_time(t):
    return datetime.strptime(t, "%H:%M").time()

df["window_start"] = df["time_window_start"].apply(parse_time)
df["window_end"]   = df["time_window_end"].apply(parse_time)
df["window_hours"] = (
    pd.to_datetime(df["time_window_end"],   format="%H:%M") -
    pd.to_datetime(df["time_window_start"], format="%H:%M")
).dt.total_seconds() / 3600
```

### Filter by priority

```python
high_priority = df[df["priority"] == "HIGH"].sort_values("time_window_start")
print(f"HIGH priority deliveries: {len(high_priority)}")
print(high_priority[["delivery_id","city","time_window_start","time_window_end","order_value"]])
```

### Visualize on an interactive map

```python
import folium

color_map = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}
m = folium.Map(location=[df["latitude"].mean(), df["longitude"].mean()], zoom_start=5)

for _, row in df.iterrows():
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=8,
        color=color_map[row["priority"]],
        fill=True,
        fill_opacity=0.8,
        popup=folium.Popup(
            f"<b>{row['delivery_id']}</b> — {row['customer_name']}<br>"
            f"City: {row['city']}<br>"
            f"Priority: {row['priority']}<br>"
            f"Value: ₹{row['order_value']:,}<br>"
            f"Window: {row['time_window_start']} – {row['time_window_end']}",
            max_width=220
        )
    ).add_to(m)

m.save("delivery_map.html")
```

### Compute haversine distance matrix

```python
import numpy as np

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

coords = df[["latitude","longitude"]].values
n = len(coords)
dist_matrix = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        dist_matrix[i, j] = haversine(
            coords[i, 0], coords[i, 1],
            coords[j, 0], coords[j, 1]
        )

print(f"Distance matrix shape: {dist_matrix.shape}")
```

---

## 🔬 Suggested Analyses

**Exploratory Data Analysis**
- Priority distribution (pie / bar chart)
- Order value vs weight scatter plot by priority
- City-wise heatmap of delivery volume and revenue
- Time window width distribution (narrow vs flexible)

**Geospatial Analytics**
- Cluster deliveries by lat/lon using K-Means or DBSCAN
- Plot delivery density maps using `folium` or `geopandas`
- Identify natural delivery zones for hub-and-spoke planning

**Optimization**
- Solve the Travelling Salesman Problem (TSP) for the Coimbatore cluster (5 stops)
- Apply Google OR-Tools to generate a VRP solution respecting time windows and vehicle capacity
- Compare nearest-neighbor heuristic vs. OR-Tools optimal tour

**Machine Learning**
- Classify `priority` (HIGH / MEDIUM / LOW) from `order_value`, `weight_kg`, `window_hours`
- Predict `service_time_min` from order and weight features
- Cluster stores/cities into delivery zones and estimate zone-level revenue

---

## 🔮 Future Improvements

- **Expand dataset size** — Scale to 500–5,000 records across all major Indian metros
- **Add traffic & distance columns** — Integrate Google Maps API or OSRM for real road distances and travel time estimates
- **Vehicle profiles** — Add a `vehicles.csv` with fleet capacity, speed, and operating shift data for proper CVRPTW modeling
- **Historical timestamps** — Include `order_placed_at` and `delivered_at` to enable SLA compliance and late delivery modeling
- **Return & failed deliveries** — Add a `status` column (`DELIVERED`, `FAILED`, `RESCHEDULED`) for attrition analysis
- **Weather & traffic features** — Augment with external API data for predictive delay modeling
- **Benchmark solutions** — Include a `solutions/` folder with OR-Tools, Google Maps, and heuristic route outputs for comparison

---

## 🤝 Contributing

Contributions to the dataset or accompanying analysis code are welcome:

1. **Fork** the repository
2. Create a branch: `git checkout -b data/add-new-cities`
3. Add records following the existing 12-column schema exactly
4. Validate coordinate accuracy against Google Maps / OpenStreetMap
5. Ensure no duplicate `delivery_id` values and consistent `priority` casing (`HIGH` / `MEDIUM` / `LOW`)
6. Open a **Pull Request** with a brief description of what was added

---

## 📄 License

This dataset is released under the **MIT License** for academic, research, and educational use.

```
MIT License — Copyright (c) 2024 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this dataset and associated documentation files, to use, copy, modify,
merge, publish, and distribute without restriction, subject to the condition
that the above copyright notice appears in all copies.

THE DATASET IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
```

---

> 📌 **Note:** Coordinates, names, and addresses in this dataset are representative of real Indian city locations but the customer records are synthetically generated for research and educational purposes. This dataset is **not intended for production logistics operations**.
