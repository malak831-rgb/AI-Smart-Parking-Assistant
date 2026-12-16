import streamlit as st
import serial
import random
import heapq
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# ==========================================================
# [Member 1]: Initialize Garage Map & Spot Metadata
# ==========================================================
def create_garage_map():
    # 0 = Drivable Road, 1 = Obstacle / Wall
    grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0],
    ]
    entrance = (0, 0)
    spots = {
        "Spot A1": {"coord": (1, 0), "price_per_hr": 10},
        "Spot A2": {"coord": (1, 4), "price_per_hr": 15},
        "Spot B1": {"coord": (3, 0), "price_per_hr": 8},
        "Spot B2": {"coord": (3, 4), "price_per_hr": 12},
    }
    return grid, entrance, spots

# ==========================================================
# [Member 2]: Read Live Sensor Data (Arduino Serial / Sim)
# ==========================================================
def read_parking_sensors(use_simulation=True, port="COM3"):
    if not use_simulation:
        try:
            ser = serial.Serial(port, 9600, timeout=1)
            line = ser.readline().decode("utf-8").strip()
            ser.close()
            if line:
                values = [int(x) for x in line.split(",")]
                if len(values) == 4:
                    return values
        except Exception:
            pass
    return [random.choice([0, 1]) for _ in range(4)]

# ==========================================================
# [Member 3]: Heuristic Function (Manhattan Distance)
# ==========================================================
def manhattan_distance(point_a, point_b):
    return abs(point_a[0] - point_b[0]) + abs(point_a[1] - point_b[1])

# ==========================================================
# [Member 4]: A* Search Algorithm for Shortest Path
# ==========================================================
def find_shortest_path_astar(grid, start, goal):
    rows, cols = len(grid), len(grid[0])
    open_set = [(0, start)]
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (current[0] + dx, current[1] + dy)
            if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols:
                if grid[neighbor[0]][neighbor[1]] == 0:
                    tentative_g = g_score[current] + 1
                    if tentative_g < g_score.get(neighbor, float("inf")):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f_score = tentative_g + manhattan_distance(neighbor, goal)
                        heapq.heappush(open_set, (f_score, neighbor))
    return []

# ==========================================================
# [Member 5]: Historical Occupancy Dataset Generator
# ==========================================================
def generate_historical_data():
    data = {
        "hour": [7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 19, 21, 9, 12, 16, 20],
        "is_weekend": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
        "occupancy_rate": [0.2, 0.5, 0.85, 0.9, 0.95, 0.88, 0.8, 0.75, 0.6, 0.4, 0.3, 0.2, 0.3, 0.65, 0.85, 0.9],
        "is_crowded": [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1],
    }
    return pd.DataFrame(data)

# ==========================================================
# [Member 6]: Train Random Forest Occupancy Predictor
# ==========================================================
@st.cache_resource
def train_ml_predictor(df):
    X = df[["hour", "is_weekend"]]
    y = df["is_crowded"]
    model = RandomForestClassifier(n_estimators=15, random_state=42)
    model.fit(X, y)
    return model

# ==========================================================
# [Member 7]: Predict Crowd Probability for Given Time
# ==========================================================
def predict_crowd_status(model, hour, is_weekend):
    input_df = pd.DataFrame([[hour, is_weekend]], columns=["hour", "is_weekend"])
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    return pred, round(prob * 100, 1)

# ==========================================================
# [Member 8]: Multi-Objective Cost Evaluation Function
# ==========================================================
def evaluate_spot_score(distance_steps, price_per_hr, priority="balanced"):
    if priority == "shortest":
        return distance_steps
    elif priority == "cheapest":
        return price_per_hr
    else:
        return (distance_steps * 0.6) + (price_per_hr * 0.4)

# ==========================================================
# [Member 9]: Optimal Parking Spot Recommendation Engine
# ==========================================================
def select_optimal_spot(statuses, grid, entrance, spots, priority="balanced"):
    best_spot = None
    best_path = []
    best_score = float("inf")

    for idx, (spot_name, info) in enumerate(spots.items()):
        if statuses[idx] == 0:
            path = find_shortest_path_astar(grid, entrance, info["coord"])
            if path:
                steps = len(path) - 1
                score = evaluate_spot_score(steps, info["price_per_hr"], priority)
                if score < best_score:
                    best_score = score
                    best_spot = spot_name
                    best_path = path

    return best_spot, best_path, round(best_score, 2)

# ==========================================================
# Helper to Render Visual Grid Map
# ==========================================================
def render_visual_grid(grid, entrance, spots, statuses, best_path):
    spot_lookup = {info["coord"]: (name, statuses[i]) for i, (name, info) in enumerate(spots.items())}
    path_set = set(best_path)

    html = "<table style='border-collapse: collapse; width: 100%; text-align: center; font-family: sans-serif;'>"
    for r in range(len(grid)):
        html += "<tr>"
        for c in range(len(grid[0])):
            pos = (r, c)
            bg = "#1e293b"
            label = "Road"
            color = "#94a3b8"

            if pos == entrance:
                bg = "#2563eb"
                label = "🚪 GATE"
                color = "#ffffff"
            elif pos in spot_lookup:
                s_name, is_occ = spot_lookup[pos]
                if is_occ == 1:
                    bg = "#7f1d1d"
                    label = f"🚘 {s_name}<br><small>Occupied</small>"
                    color = "#fca5a5"
                else:
                    bg = "#14532d"
                    label = f"🅿️ {s_name}<br><small>Available</small>"
                    color = "#86efac"
            elif grid[r][c] == 1:
                bg = "#0f172a"
                label = "🧱 Wall"
                color = "#475569"

            if pos in path_set and pos != entrance:
                bg = "#047857"
                color = "#ffffff"
                if pos not in spot_lookup:
                    label = "🟩 Path"

            html += f"<td style='border: 2px solid #0f172a; padding: 14px; background-color: {bg}; color: {color}; border-radius: 8px; font-weight: bold;'>{label}</td>"
        html += "</tr>"
    html += "</table>"
    return html
# ==========================================================
# [Member 10]: Streamlit UI & System Integration
# ==========================================================
def main():
    st.set_page_config(page_title="AI Smart Parking Assistant", page_icon="🚗", layout="wide")

    st.markdown("""
        <style>
        .spot-card {
            padding: 18px;
            border-radius: 12px;
            text-align: center;
            border: 1px solid rgba(255,255,255,0.1);
            margin-bottom: 10px;
        }
        .spot-free { background: linear-gradient(135deg, #064e3b, #065f46); color: #ecfdf5; }
        .spot-busy { background: linear-gradient(135deg, #7f1d1d, #991b1b); color: #fef2f2; }
        </style>
    """, unsafe_allow_html=True)

    st.title("🚗 AI Smart Parking Assistant")
    st.caption("Real-Time IoT Sensor Integration • A* Pathfinding Navigation • Random Forest Occupancy Forecasting")

    with st.sidebar:
        st.header("⚙️ System Control Panel")
        sim_mode = st.toggle("Simulation Mode (No Hardware)", value=True)
        port_name = st.text_input("Arduino Serial Port", "COM3", disabled=sim_mode)
        st.divider()
        st.subheader("🕒 Forecast Parameters")
        hour = st.slider("Hour of Day (24h)", 0, 23, 11)
        is_weekend = st.selectbox("Day Type", [0, 1], format_func=lambda x: "Weekend" if x == 1 else "Weekday")
        priority = st.selectbox(
            "Routing Optimization Priority",
            ["balanced", "shortest", "cheapest"],
            format_func=lambda x: {
                "balanced": "Balanced (Distance + Cost)",
                "shortest": "Shortest Distance (A*)",
                "cheapest": "Lowest Hourly Rate"
            }[x],
        )
        st.divider()
        if st.button("🔄 Refresh Sensor Readings", use_container_width=True):
            st.rerun()

    grid, entrance, spots = create_garage_map()
    statuses = read_parking_sensors(use_simulation=sim_mode, port=port_name)
    df = generate_historical_data()
    model = train_ml_predictor(df)
    is_crowded, crowd_prob = predict_crowd_status(model, hour, is_weekend)
    best_spot, best_path, score = select_optimal_spot(statuses, grid, entrance, spots, priority)

    total_spots = len(statuses)
    available_count = statuses.count(0)
    occupied_count = statuses.count(1)
    occupancy_pct = int((occupied_count / total_spots) * 100)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Capacity", f"{total_spots} Spots")
    k2.metric("Available Now", f"{available_count} Spots", delta="Open" if available_count > 0 else "Full")
    k3.metric("Occupied", f"{occupied_count} Spots")
    k4.metric("Current Occupancy", f"{occupancy_pct}%")

    st.divider()

    st.subheader("🅿️ Live Parking Slot Status")
    cols = st.columns(4)
    for i, (name, info) in enumerate(spots.items()):
        is_free = (statuses[i] == 0)
        card_class = "spot-free" if is_free else "spot-busy"
        status_badge = "🟢 AVAILABLE" if is_free else "🔴 OCCUPIED"
        with cols[i]:
            st.markdown(f"""
                <div class="spot-card {card_class}">
                    <h3 style="margin:0;">{name}</h3>
                    <p style="margin:6px 0; font-size:1.1em; font-weight:bold;">{status_badge}</p>
                    <small>Rate: {info['price_per_hr']} EGP/hr • Coord: {info['coord']}</small>
                </div>
            """, unsafe_allow_html=True)

    st.divider()

    left_col, right_col = st.columns([1.3, 1])

    with left_col:
        st.subheader("🗺️ Live Garage Navigation Map (A* Path)")
        st.markdown(render_visual_grid(grid, entrance, spots, statuses, best_path), unsafe_allow_html=True)

    with right_col:
        st.subheader("🧭 AI Routing Recommendation")
        if best_spot:
            st.success(f"**Recommended Spot:** {best_spot}")
            st.write(f"**Optimization Score:** `{score}` | **Steps:** `{len(best_path) - 1}`")
            st.code(" -> ".join(str(step) for step in best_path), language="text")
        else:
            st.error("Garage is currently at 100% capacity. No spots available.")

        st.subheader("📈 ML Occupancy Forecast")
        if is_crowded == 1:
            st.warning(f"**High Traffic Expected** — Predicted congestion probability: **{crowd_prob}%**")
        else:
            st.info(f"**Low Traffic Expected** — Predicted congestion probability: **{crowd_prob}%**")

if __name__ == "__main__":
    main()