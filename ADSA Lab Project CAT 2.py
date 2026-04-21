import math
import heapq
from collections import deque
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import warnings
warnings.filterwarnings("ignore")

try:
    import folium
    from streamlit_folium import st_folium
    FOLIUM_OK = True
except ImportError:
    FOLIUM_OK = False

st.set_page_config(page_title="RouteXpert", page_icon="🚚",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800;900&display=swap');
html,body,[class*="css"]{font-family:'Syne',sans-serif;}
.stApp{background:#060610;color:#e2e2f0;}
section[data-testid="stSidebar"]{background:#0a0a18!important;border-right:1px solid #15153a;}
section[data-testid="stSidebar"] *{color:#8080b0!important;}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p{font-family:'Space Mono',monospace!important;font-size:0.72rem!important;}
.hero{background:linear-gradient(135deg,#0a0a1f,#150a30,#0a1530);
      border:1px solid #2a1560;border-radius:20px;padding:2rem 2.8rem;
      margin-bottom:1.5rem;position:relative;overflow:hidden;}
.hero::after{content:'🚚';position:absolute;right:2rem;top:50%;
             transform:translateY(-50%);font-size:5rem;opacity:0.1;}
.hero-title{font-size:3rem;font-weight:900;
            background:linear-gradient(100deg,#c084fc,#60a5fa,#34d399);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;
            line-height:1;margin:0;}
.hero-sub{font-family:'Space Mono',monospace;font-size:0.7rem;color:#4040a0;
          letter-spacing:0.18em;text-transform:uppercase;margin-top:0.5rem;}
.card{background:#0d0d20;border:1px solid #1a1a35;border-radius:14px;
      padding:1.4rem 1.6rem;margin-bottom:1rem;}
.card-title{font-weight:700;font-size:1rem;color:#c084fc;margin-bottom:0.6rem;}
.badge{display:inline-block;background:#150a30;border:1px solid #4c1d95;
       color:#a855f7;font-family:'Space Mono',monospace;font-size:0.6rem;
       padding:2px 9px;border-radius:4px;margin-bottom:0.5rem;
       letter-spacing:0.12em;text-transform:uppercase;}
.node-pill{display:inline-block;background:#1a0a35;border:1px solid #6d28d9;
           color:#c084fc;font-family:'Space Mono',monospace;font-size:0.68rem;
           padding:2px 9px;border-radius:20px;margin:2px;}
.result-ok{background:#071a07;border:1px solid #166534;border-radius:8px;
           padding:0.8rem 1rem;font-family:'Space Mono',monospace;
           font-size:0.78rem;color:#86efac;margin-top:0.6rem;}
.result-info{background:#060d1a;border:1px solid #1e40af;border-radius:8px;
             padding:0.8rem 1rem;font-family:'Space Mono',monospace;
             font-size:0.78rem;color:#93c5fd;margin-top:0.6rem;}
.stButton>button{background:linear-gradient(135deg,#7c3aed,#1d4ed8)!important;
                 color:#fff!important;border:none!important;border-radius:8px!important;
                 font-family:'Space Mono',monospace!important;font-size:0.78rem!important;
                 font-weight:700!important;padding:0.5rem 1.4rem!important;}
.stButton>button:hover{opacity:0.82!important;}
.stTextInput input,.stNumberInput input{background:#0d0d20!important;
    border:1px solid #222250!important;color:#e2e2f0!important;
    border-radius:7px!important;font-family:'Space Mono',monospace!important;
    font-size:0.8rem!important;}
div[data-testid="stMetricValue"]{font-family:'Space Mono',monospace!important;
    color:#a855f7!important;}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# ① HAVERSINE DISTANCE
# ═══════════════════════════════════════════════════════════════
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat/2)**2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon/2)**2)
    return R * 2 * math.asin(math.sqrt(min(a, 1.0)))


# ═══════════════════════════════════════════════════════════════
# ② BINARY SEARCH TREE (BST)
# ═══════════════════════════════════════════════════════════════
class BSTNode:
    def __init__(self, key, data):
        self.key   = key
        self.data  = data
        self.left  = None
        self.right = None

class BST:
    def __init__(self):
        self.root = None

    def insert(self, key, data):
        def _insert(node, key, data):
            if node is None:
                return BSTNode(key, data)
            if key < node.key:
                node.left = _insert(node.left, key, data)
            elif key > node.key:
                node.right = _insert(node.right, key, data)
            return node
        self.root = _insert(self.root, key, data)

    def search(self, key):
        def _search(node, key):
            if node is None or node.key == key:
                return node
            if key < node.key:
                return _search(node.left, key)
            return _search(node.right, key)
        return _search(self.root, key)

    def inorder(self):
        result = []
        def _inorder(node):
            if node:
                _inorder(node.left)
                result.append((node.key, node.data))
                _inorder(node.right)
        _inorder(self.root)
        return result

    def range_search(self, lo, hi):
        result = []
        def _range(node):
            if node is None:
                return
            if lo < node.key:
                _range(node.left)
            if lo <= node.key <= hi:
                result.append((node.key, node.data))
            if node.key < hi:
                _range(node.right)
        _range(self.root)
        return result

def build_order_bst(dff):
    bst = BST()
    for i, row in dff.iterrows():
        bst.insert(row['order_value'], i)
    return bst


# ═══════════════════════════════════════════════════════════════
# ③ HASH TABLE WITH SEPARATE CHAINING
# ═══════════════════════════════════════════════════════════════
class HashTableChaining:
    def __init__(self, size=64):
        self.size    = size
        self.buckets = [[] for _ in range(size)]
        self.count   = 0

    def _hash(self, key):
        h = 0
        for ch in str(key):
            h = (h * 31 + ord(ch)) % self.size
        return h

    def put(self, key, value):
        idx = self._hash(key)
        for i, (k, v) in enumerate(self.buckets[idx]):
            if k == key:
                self.buckets[idx][i] = (key, value)
                return
        self.buckets[idx].append((key, value))
        self.count += 1

    def get(self, key, default=None):
        idx = self._hash(key)
        for k, v in self.buckets[idx]:
            if k == key:
                return v
        return default

    def load_factor(self):
        return self.count / self.size

    def chain_lengths(self):
        return [len(b) for b in self.buckets]

def build_customer_hash(dff):
    ht = HashTableChaining(size=64)
    for i, row in dff.iterrows():
        ht.put(row['customer_name'], {
            'index': i,
            'order_value': row['order_value'],
            'priority': row['priority'],
            'lat': row['latitude'],
            'lon': row['longitude'],
        })
    return ht


# ═══════════════════════════════════════════════════════════════
# ④ MERGE SORT (Divide & Conquer)
# ═══════════════════════════════════════════════════════════════
def merge_sort(arr, key_fn):
    if len(arr) <= 1:
        return arr
    mid   = len(arr) // 2
    left  = merge_sort(arr[:mid], key_fn)
    right = merge_sort(arr[mid:], key_fn)
    return _merge(left, right, key_fn)

def _merge(left, right, key_fn):
    result = []
    i = j  = 0
    while i < len(left) and j < len(right):
        if key_fn(left[i]) <= key_fn(right[j]):
            result.append(left[i]); i += 1
        else:
            result.append(right[j]); j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result

def merge_sort_deliveries(dff):
    indices = list(range(len(dff)))
    sorted_by_profit   = merge_sort(indices, key_fn=lambda i: -dff.iloc[i]['order_value'])
    sorted_by_time     = merge_sort(indices, key_fn=lambda i:  dff.iloc[i]['service_time_min'])
    prio_rank          = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
    sorted_by_priority = merge_sort(indices, key_fn=lambda i: prio_rank.get(dff.iloc[i]['priority'], 3))
    return sorted_by_profit, sorted_by_time, sorted_by_priority


# ═══════════════════════════════════════════════════════════════
# ⑤ BINARY SEARCH — on merge-sorted profit list
# ═══════════════════════════════════════════════════════════════
def binary_search_profit(sorted_indices, dff, target_value):
    vals = [dff.iloc[i]['order_value'] for i in sorted_indices]
    lo, hi = 0, len(vals) - 1
    steps  = []
    while lo <= hi:
        mid = (lo + hi) // 2
        steps.append({'step': len(steps)+1, 'lo': lo, 'hi': hi, 'mid': mid,
                      'mid_val': vals[mid]})
        if vals[mid] == target_value:
            return mid, steps
        elif vals[mid] < target_value:
            hi = mid - 1
        else:
            lo = mid + 1
    closest = min(range(len(vals)), key=lambda x: abs(vals[x] - target_value))
    return closest, steps


# ═══════════════════════════════════════════════════════════════
# ⑥ KRUSKAL'S MST
# ═══════════════════════════════════════════════════════════════
def kruskal_mst(n, edges):
    parent = list(range(n))
    rank   = [0] * n
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb: return False
        if rank[ra] < rank[rb]: ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]: rank[ra] += 1
        return True
    mst = []
    for w, u, v in merge_sort(edges, key_fn=lambda e: e[0]):
        if union(u, v):
            mst.append((w, u, v))
            if len(mst) == n - 1: break
    return mst


# ═══════════════════════════════════════════════════════════════
# ⑦ PRIM'S ALGORITHM
# ═══════════════════════════════════════════════════════════════
def prim_mst(n, d_mat):
    in_mst = [False] * n
    key    = [math.inf] * n
    parent = [-1]  * n
    key[0] = 0
    mst_edges = []
    for _ in range(n):
        u = min((i for i in range(n) if not in_mst[i]), key=lambda i: key[i])
        in_mst[u] = True
        if parent[u] != -1:
            mst_edges.append((key[u], parent[u], u))
        for v in range(n):
            if not in_mst[v] and d_mat[u][v] < key[v]:
                key[v]    = d_mat[u][v]
                parent[v] = u
    return mst_edges


# ═══════════════════════════════════════════════════════════════
# ⑧ BRANCH & BOUND TSP (with explicit backtracking)
# ═══════════════════════════════════════════════════════════════
def bb_tsp(d_mat):
    n          = len(d_mat)
    best_cost  = [math.inf]
    best_tour  = [[]]
    nodes_explored = [0]

    def search(path, visited, cost):
        nodes_explored[0] += 1
        if len(path) == n:
            total = cost + d_mat[path[-1]][path[0]]
            if total < best_cost[0]:
                best_cost[0] = total
                best_tour[0] = path + [path[0]]
            return
        if cost >= best_cost[0]:
            return
        for i in range(n):
            if not visited[i]:
                visited[i] = True
                search(path + [i], visited, cost + d_mat[path[-1]][i])
                visited[i] = False

    vis    = [False]*n; vis[0] = True
    search([0], vis, 0)
    return best_cost[0], best_tour[0], nodes_explored[0]


# ═══════════════════════════════════════════════════════════════
# ⑨ MULTISTAGE GRAPH DYNAMIC PROGRAMMING
# ═══════════════════════════════════════════════════════════════
def multistage_dp(dff, d_mat, o_dists):
    n     = len(dff)
    prio  = dff['priority'].tolist()

    stages = {
        'HIGH':   [i for i in range(n) if prio[i] == 'HIGH'],
        'MEDIUM': [i for i in range(n) if prio[i] == 'MEDIUM'],
        'LOW':    [i for i in range(n) if prio[i] == 'LOW'],
    }
    stage_order = ['HIGH', 'MEDIUM', 'LOW']

    INF    = math.inf
    dp     = [INF] * n
    prev   = [-1]  * n

    first_stage = next((s for s in stage_order if stages[s]), None)
    if first_stage is None:
        return list(range(n))

    for i in stages[first_stage]:
        dp[i]   = o_dists[i]
        prev[i] = -1

    for s_idx in range(len(stage_order) - 1):
        cur_s  = stage_order[s_idx]
        nxt_s  = stage_order[s_idx + 1]
        if not stages[cur_s] or not stages[nxt_s]:
            continue
        for j in stages[nxt_s]:
            for i in stages[cur_s]:
                cost = dp[i] + d_mat[i][j]
                if cost < dp[j]:
                    dp[j]   = cost
                    prev[j] = i

    last_stage  = next((s for s in reversed(stage_order) if stages[s]), None)
    best_last   = min(stages[last_stage], key=lambda i: dp[i]) if stages[last_stage] else 0

    path = []
    cur  = best_last
    while cur != -1:
        path.append(cur)
        cur = prev[cur]
    path.reverse()

    visited_set = set(path)
    for s in stage_order:
        for i in stages[s]:
            if i not in visited_set:
                path.append(i)
                visited_set.add(i)

    return path


# ═══════════════════════════════════════════════════════════════
# ⑩ BFS ON MST
# ═══════════════════════════════════════════════════════════════
def bfs_on_mst(adj_mst, n):
    order   = []; visited = set(); q = deque([0]); visited.add(0)
    while q:
        node = q.popleft(); order.append(node)
        for nb in sorted(adj_mst.get(node, [])):
            if nb not in visited:
                visited.add(nb); q.append(nb)
    return order


# ═══════════════════════════════════════════════════════════════
# ⑪ SCORING
# ═══════════════════════════════════════════════════════════════
def score_route(route, d_mat, dff, origin):
    if not route: return {}
    dist_km  = 0
    first    = dff.iloc[route[0]]
    last     = dff.iloc[route[-1]]
    dist_km += haversine(origin[0], origin[1], first['latitude'], first['longitude'])
    for k in range(len(route)-1):
        dist_km += d_mat[route[k]][route[k+1]]
    dist_km += haversine(last['latitude'], last['longitude'], origin[0], origin[1])
    travel_min = (dist_km / 40) * 60
    svc_min    = dff.iloc[route]['service_time_min'].sum()
    total_time = travel_min + svc_min
    profit     = dff.iloc[route]['order_value'].sum()
    prio_bonus = dff.iloc[route]['priority'].map(
                     {'HIGH':300,'MEDIUM':100,'LOW':0}).sum()
    score = (profit + prio_bonus) / max(total_time, 1)
    return {"distance_km":   round(dist_km,   2),
            "time_min":      round(total_time, 1),
            "total_profit":  round(profit,     2),
            "score":         round(score,      4),
            "priority_bonus":int(prio_bonus)}


# ═══════════════════════════════════════════════════════════════
# MATPLOTLIB ROUTE MAP (all routes overview)
# ═══════════════════════════════════════════════════════════════
def plot_route_map(origin, dff, routes_ranked):
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor('#060610')
    ax.set_facecolor('#0a0a1a')

    route_colors  = ['#22c55e','#3b82f6','#f59e0b','#ec4899','#8b5cf6']
    route_alphas  = [0.95, 0.45, 0.30, 0.22, 0.18]
    route_widths  = [3.5,  1.8,  1.4,  1.0,  1.0]
    route_zorders = [5,    4,    3,    2,    1]

    for rank in range(min(5, len(routes_ranked))-1, -1, -1):
        route, stats, label = routes_ranked[rank]
        lats = [origin[0]] + [dff.iloc[i]['latitude']  for i in route] + [origin[0]]
        lons = [origin[1]] + [dff.iloc[i]['longitude'] for i in route] + [origin[1]]
        ax.plot(lons, lats,
                color=route_colors[rank], alpha=route_alphas[rank],
                linewidth=route_widths[rank], zorder=route_zorders[rank],
                solid_capstyle='round',
                label=f"{'⭐ ' if rank==0 else ''}{label} | ₹{stats['total_profit']:,} | {stats['time_min']}min | {stats['distance_km']}km")

    best_route = routes_ranked[0][0]
    best_lats  = [origin[0]] + [dff.iloc[i]['latitude']  for i in best_route] + [origin[0]]
    best_lons  = [origin[1]] + [dff.iloc[i]['longitude'] for i in best_route] + [origin[1]]
    for k in range(len(best_lats)-1):
        mid_lon = (best_lons[k] + best_lons[k+1]) / 2
        mid_lat = (best_lats[k] + best_lats[k+1]) / 2
        dlon    = best_lons[k+1] - best_lons[k]
        dlat    = best_lats[k+1] - best_lats[k]
        ax.annotate("", xy=(mid_lon+dlon*0.001, mid_lat+dlat*0.001),
                    xytext=(mid_lon-dlon*0.001, mid_lat-dlat*0.001),
                    arrowprops=dict(arrowstyle='->', color='#22c55e',
                                   lw=1.5, mutation_scale=14), zorder=6)

    prio_colors = {'HIGH':'#f97316','MEDIUM':'#3b82f6','LOW':'#6b7280'}
    prio_sizes  = {'HIGH':180,      'MEDIUM':130,      'LOW':90}
    for _, row in dff.iterrows():
        pc = prio_colors.get(row['priority'], '#6b7280')
        ps = prio_sizes.get(row['priority'], 100)
        ax.scatter(row['longitude'], row['latitude'],
                   s=ps, color=pc, zorder=8, edgecolors='#0a0a1a', linewidths=1.5)
        ax.annotate(row['customer_name'].split()[0],
                    (row['longitude'], row['latitude']),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=6.5, color='#c4b5fd', fontfamily='monospace', zorder=9)

    ax.scatter(origin[1], origin[0], s=300, color='#ef4444',
               zorder=10, marker='*', edgecolors='#fca5a5', linewidths=1)
    ax.annotate('🏠 Origin', (origin[1], origin[0]),
                textcoords="offset points", xytext=(8, 5),
                fontsize=7.5, color='#fca5a5', fontfamily='monospace', zorder=11)

    for step, idx in enumerate(best_route):
        row = dff.iloc[idx]
        ax.annotate(str(step+1), (row['longitude'], row['latitude']),
                    fontsize=6, color='#fff', fontweight='bold',
                    ha='center', va='center', zorder=12)

    legend_patches = []
    for rank, (_, stats, label) in enumerate(routes_ranked[:5]):
        legend_patches.append(mpatches.Patch(
            color=route_colors[rank],
            label=f"{'⭐ ' if rank==0 else f'#{rank+1} '}{label}  ₹{stats['total_profit']:,}  {stats['time_min']}min  {stats['distance_km']}km"
        ))
    legend_patches += [
        mpatches.Patch(color='#f97316', label='HIGH priority'),
        mpatches.Patch(color='#3b82f6', label='MEDIUM priority'),
        mpatches.Patch(color='#6b7280', label='LOW priority'),
    ]
    ax.legend(handles=legend_patches, loc='lower left', fontsize=6.5,
              facecolor='#0d0d20', edgecolor='#2a2a5a', labelcolor='#c4b5fd',
              framealpha=0.92, prop={'family':'monospace','size':6.5})

    ax.set_xlabel("Longitude", color='#4040a0', fontsize=8, fontfamily='monospace')
    ax.set_ylabel("Latitude",  color='#4040a0', fontsize=8, fontfamily='monospace')
    ax.set_title("RouteXpert — All Routes (Green = Optimal)",
                 color='#c084fc', fontsize=12, fontweight='bold',
                 fontfamily='monospace', pad=12)
    ax.tick_params(colors='#3a3a6a', labelsize=7)
    ax.spines[:].set_color('#1a1a35')
    ax.grid(True, color='#1a1a35', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    return fig


def plot_folium_map(origin, dff, routes_ranked):
    clat = (origin[0] + dff['latitude'].mean()) / 2
    clon = (origin[1] + dff['longitude'].mean()) / 2
    m    = folium.Map(location=[clat, clon], zoom_start=11,
                      tiles='CartoDB dark_matter')
    folium.Marker(list(origin), popup="<b>🏠 Origin</b>",
                  icon=folium.Icon(color='red', icon='home', prefix='fa'),
                  tooltip="Your Origin").add_to(m)
    pc = {'HIGH':'orange','MEDIUM':'blue','LOW':'gray'}
    for _, row in dff.iterrows():
        folium.CircleMarker(
            [row['latitude'], row['longitude']], radius=9,
            color=pc.get(row['priority'],'blue'), fill=True, fill_opacity=0.85,
            popup=folium.Popup(
                f"<b>{row['customer_name']}</b><br>{row['address']}, {row['city']}<br>"
                f"💰 ₹{row['order_value']:,} | {row['priority']}<br>⏱ {row['service_time_min']} min",
                max_width=240),
            tooltip=f"{row['customer_name']} | ₹{row['order_value']:,}"
        ).add_to(m)
    colors   = ['#22c55e','#3b82f6','#f59e0b','#ec4899','#8b5cf6']
    weights  = [6, 2.5, 2.0, 1.5, 1.5]
    opacities= [0.95, 0.45, 0.30, 0.25, 0.20]
    for rank, (route, stats, label) in enumerate(routes_ranked[:5]):
        coords = [list(origin)]
        for idx in route:
            r = dff.iloc[idx]
            coords.append([r['latitude'], r['longitude']])
        coords.append(list(origin))
        folium.PolyLine(coords, color=colors[rank], weight=weights[rank],
                        opacity=opacities[rank],
                        tooltip=(f"{'⭐ BEST — ' if rank==0 else ''}"
                                 f"{label}: {stats['distance_km']}km | "
                                 f"₹{stats['total_profit']:,} | {stats['time_min']}min")
                        ).add_to(m)
    legend_html = """
    <div style="position:fixed;bottom:25px;left:25px;z-index:9999;
        background:rgba(6,6,16,0.93);border:1px solid #2a2a5a;
        border-radius:10px;padding:12px 16px;
        font-family:monospace;font-size:11px;color:#c084fc;">
        <b>Route Legend</b><br>
        <span style="color:#22c55e">━━━</span> Best Route<br>
        <span style="color:#3b82f6">━━━</span> 2nd Best<br>
        <span style="color:#f59e0b">━━━</span> 3rd<br>
        <span style="color:#ec4899">━━━</span> 4th<br><br>
        <span style="color:orange">●</span> HIGH &nbsp;
        <span style="color:#3b82f6">●</span> MED &nbsp;
        <span style="color:gray">●</span> LOW<br>
        <span style="color:red">🏠</span> Origin
    </div>"""
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


# ═══════════════════════════════════════════════════════════════
# SINGLE ROUTE MAP (per-algorithm, used inside expanders)
# ═══════════════════════════════════════════════════════════════
def plot_single_route_map(origin, dff, route, label, color, oname):
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor('#060610')
    ax.set_facecolor('#0a0a1a')

    lats = ([origin[0]]
            + [dff.iloc[i]['latitude']  for i in route]
            + [origin[0]])
    lons = ([origin[1]]
            + [dff.iloc[i]['longitude'] for i in route]
            + [origin[1]])

    ax.plot(lons, lats, color=color, linewidth=2.8,
            alpha=0.9, solid_capstyle='round', zorder=4)

    # Direction arrows
    for k in range(len(lats) - 1):
        mid_lon = (lons[k] + lons[k+1]) / 2
        mid_lat = (lats[k] + lats[k+1]) / 2
        dlon_   = lons[k+1] - lons[k]
        dlat_   = lats[k+1] - lats[k]
        if abs(dlon_) > 1e-9 or abs(dlat_) > 1e-9:
            ax.annotate("", xy=(mid_lon + dlon_*0.001, mid_lat + dlat_*0.001),
                        xytext=(mid_lon - dlon_*0.001, mid_lat - dlat_*0.001),
                        arrowprops=dict(arrowstyle='->', color=color,
                                        lw=1.4, mutation_scale=12), zorder=6)

    prio_colors = {'HIGH':'#f97316','MEDIUM':'#3b82f6','LOW':'#6b7280'}
    prio_sizes  = {'HIGH':160,      'MEDIUM':110,      'LOW':80}
    for _, row in dff.iterrows():
        pclr = prio_colors.get(row['priority'], '#6b7280')
        psz  = prio_sizes.get(row['priority'], 90)
        ax.scatter(row['longitude'], row['latitude'],
                   s=psz, color=pclr, zorder=8,
                   edgecolors='#0a0a1a', linewidths=1.5)
        ax.annotate(row['customer_name'].split()[0],
                    (row['longitude'], row['latitude']),
                    textcoords="offset points", xytext=(5, 3),
                    fontsize=6, color='#c4b5fd',
                    fontfamily='monospace', zorder=9)

    # Stop order numbers
    for step, idx in enumerate(route):
        row = dff.iloc[idx]
        ax.annotate(str(step + 1),
                    (row['longitude'], row['latitude']),
                    fontsize=6, color='#fff', fontweight='bold',
                    ha='center', va='center', zorder=12)

    ax.scatter(origin[1], origin[0], s=260, color='#ef4444',
               zorder=10, marker='*', edgecolors='#fca5a5', linewidths=1)
    ax.annotate('🏠 ' + oname.split()[0], (origin[1], origin[0]),
                textcoords="offset points", xytext=(7, 4),
                fontsize=6.5, color='#fca5a5', fontfamily='monospace', zorder=11)

    legend_patches = [
        mpatches.Patch(color='#f97316', label='HIGH'),
        mpatches.Patch(color='#3b82f6', label='MEDIUM'),
        mpatches.Patch(color='#6b7280', label='LOW'),
    ]
    ax.legend(handles=legend_patches, loc='lower left', fontsize=6,
              facecolor='#0d0d20', edgecolor='#2a2a5a',
              labelcolor='#c4b5fd', framealpha=0.9,
              prop={'family':'monospace','size':6})

    ax.set_title(f"{label} — Route Map", color=color, fontsize=10,
                 fontweight='bold', fontfamily='monospace', pad=8)
    ax.set_xlabel("Longitude", color='#4040a0', fontsize=7, fontfamily='monospace')
    ax.set_ylabel("Latitude",  color='#4040a0', fontsize=7, fontfamily='monospace')
    ax.tick_params(colors='#3a3a6a', labelsize=6)
    ax.spines[:].set_color('#1a1a35')
    ax.grid(True, color='#1a1a35', linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════
# ALGORITHM INSIGHT CHART (per-algorithm, used inside expanders)
# ═══════════════════════════════════════════════════════════════
def plot_algo_chart(label, route, dff, d_mat, origin, color, oname):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor('#060610')
    for ax in axes:
        ax.set_facecolor('#0d0d20')
        ax.spines[:].set_color('#1a1a35')
        ax.tick_params(colors='#4040a0', labelsize=7)

    names  = [dff.iloc[i]['customer_name'].split()[0] for i in route]
    values = [dff.iloc[i]['order_value']              for i in route]
    prios  = [dff.iloc[i]['priority']                 for i in route]
    svc    = [dff.iloc[i]['service_time_min']         for i in route]
    bcs    = ['#f97316' if p == 'HIGH' else '#3b82f6' if p == 'MEDIUM'
              else '#6b7280' for p in prios]
    coords = list(zip(dff['latitude'], dff['longitude']))

    # ── Left chart: algorithm-specific ─────────────────────────
    if "B&B" in label or "Exact" in label:
        cum = [0]
        prev_lat, prev_lon = origin
        for i in route:
            d = haversine(prev_lat, prev_lon, *coords[i])
            cum.append(cum[-1] + d)
            prev_lat, prev_lon = coords[i]
        cum.append(cum[-1] + haversine(prev_lat, prev_lon, *origin))
        x_labels = [oname.split()[0]] + names + ['↩Return']
        axes[0].plot(range(len(cum)), cum, color=color, linewidth=2.5,
                     marker='o', markersize=6,
                     markerfacecolor='#fff', markeredgecolor=color, zorder=5)
        axes[0].fill_between(range(len(cum)), cum, alpha=0.12, color=color)
        axes[0].set_xticks(range(len(x_labels)))
        axes[0].set_xticklabels(x_labels, rotation=30, ha='right',
                                color='#6060a0', fontsize=6.5,
                                fontfamily='monospace')
        axes[0].set_title("Cumulative Distance — B&B Optimal Tour",
                           color=color, fontsize=9, fontfamily='monospace')
        axes[0].set_ylabel("km", color='#4040a0', fontsize=8, fontfamily='monospace')

    elif "Merge" in label or "Sort" in label:
        sorted_pairs = sorted(zip(values, names), reverse=True)
        sv = [p[0] for p in sorted_pairs]
        sn = [p[1] for p in sorted_pairs]
        bars = axes[0].bar(range(len(sv)), sv,
                           color=[color] * len(sv),
                           edgecolor='#1a1a35', alpha=0.85)
        for b, v in zip(bars, sv):
            axes[0].text(b.get_x() + b.get_width() / 2,
                         b.get_height() + max(sv) * 0.02,
                         f"₹{v:,}", ha='center',
                         color='#c084fc', fontsize=6.5, fontfamily='monospace')
        axes[0].set_xticks(range(len(sn)))
        axes[0].set_xticklabels(sn, rotation=30, ha='right',
                                color='#6060a0', fontsize=6.5,
                                fontfamily='monospace')
        axes[0].set_title("Merge Sort — Deliveries by Profit ↓",
                           color=color, fontsize=9, fontfamily='monospace')
        axes[0].set_ylabel("Order Value (₹)", color='#4040a0', fontsize=8,
                            fontfamily='monospace')

    elif "BST" in label:
        sorted_pairs = sorted(zip(values, names))
        sv = [p[0] for p in sorted_pairs]
        sn = [p[1] for p in sorted_pairs]
        axes[0].step(range(len(sv)), sv, where='mid',
                     color=color, linewidth=2.5, zorder=5)
        axes[0].scatter(range(len(sv)), sv, color=color, s=60, zorder=6,
                        edgecolors='#fff', linewidths=1)
        for xi, yi, nm in zip(range(len(sv)), sv, sn):
            axes[0].annotate(nm, (xi, yi),
                             textcoords="offset points", xytext=(3, 5),
                             fontsize=6, color='#c4b5fd', fontfamily='monospace')
        axes[0].set_xticks(range(len(sn)))
        axes[0].set_xticklabels(sn, rotation=30, ha='right',
                                color='#6060a0', fontsize=6.5,
                                fontfamily='monospace')
        axes[0].set_title("BST Inorder Traversal (Ascending Value)",
                           color=color, fontsize=9, fontfamily='monospace')
        axes[0].set_ylabel("Order Value (₹)", color='#4040a0', fontsize=8,
                            fontfamily='monospace')

    elif "Kruskal" in label:
        nd    = len(dff)
        edges = [(d_mat[i][j], i, j)
                 for i in range(nd) for j in range(i + 1, nd)]
        mst_e = kruskal_mst(nd, edges)
        ew    = [round(e[0], 2) for e in mst_e]
        eu    = [dff.iloc[e[1]]['customer_name'].split()[0] for e in mst_e]
        ev    = [dff.iloc[e[2]]['customer_name'].split()[0] for e in mst_e]
        elabels = [f"{u}↔{v}" for u, v in zip(eu, ev)]
        axes[0].barh(range(len(ew)), ew, color=color,
                     edgecolor='#1a1a35', alpha=0.85)
        for yi, v in enumerate(ew):
            axes[0].text(v + max(ew) * 0.01, yi, f"{v} km",
                         va='center', color='#c084fc', fontsize=6,
                         fontfamily='monospace')
        axes[0].set_yticks(range(len(elabels)))
        axes[0].set_yticklabels(elabels, color='#6060a0',
                                fontsize=6, fontfamily='monospace')
        axes[0].set_title("Kruskal MST — Edge Weights (km)",
                           color=color, fontsize=9, fontfamily='monospace')
        axes[0].set_xlabel("km", color='#4040a0', fontsize=8,
                            fontfamily='monospace')

    elif "Prim" in label:
        nd     = len(dff)
        prim_e = prim_mst(nd, d_mat)
        key_vals = [0.0] * nd
        for w, u, v in prim_e:
            key_vals[v] = round(w, 2)
        pnames = [dff.iloc[i]['customer_name'].split()[0] for i in range(nd)]
        bars   = axes[0].bar(range(nd), key_vals,
                             color=[color] * nd,
                             edgecolor='#1a1a35', alpha=0.85)
        for b, v in zip(bars, key_vals):
            axes[0].text(b.get_x() + b.get_width() / 2,
                         b.get_height() + max(key_vals) * 0.02 if max(key_vals) > 0 else 0.1,
                         f"{v}", ha='center',
                         color='#c084fc', fontsize=5.5, fontfamily='monospace')
        axes[0].set_xticks(range(nd))
        axes[0].set_xticklabels(pnames, rotation=30, ha='right',
                                color='#6060a0', fontsize=6.5,
                                fontfamily='monospace')
        axes[0].set_title("Prim's MST — Min Edge to Each Node (km)",
                           color=color, fontsize=9, fontfamily='monospace')
        axes[0].set_ylabel("km", color='#4040a0', fontsize=8,
                            fontfamily='monospace')

    elif "Multistage" in label or "DP" in label:
        prio_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
        pnames_    = [dff.iloc[i]['customer_name'].split()[0] for i in route]
        seg_col    = ['#f97316', '#3b82f6', '#6b7280']
        bcs2       = [seg_col[min(prio_order.get(dff.iloc[i]['priority'], 2), 2)]
                      for i in route]
        axes[0].bar(range(len(pnames_)), values, color=bcs2,
                    edgecolor='#1a1a35', alpha=0.85)
        axes[0].set_xticks(range(len(pnames_)))
        axes[0].set_xticklabels(pnames_, rotation=30, ha='right',
                                color='#6060a0', fontsize=6.5,
                                fontfamily='monospace')
        axes[0].set_title("Multistage DP — Profit by Priority Stage",
                           color=color, fontsize=9, fontfamily='monospace')
        axes[0].set_ylabel("₹", color='#4040a0', fontsize=8,
                            fontfamily='monospace')
        axes[0].legend(handles=[
            mpatches.Patch(color='#f97316', label='HIGH'),
            mpatches.Patch(color='#3b82f6', label='MEDIUM'),
            mpatches.Patch(color='#6b7280', label='LOW'),
        ], fontsize=6.5, facecolor='#0d0d20', edgecolor='#2a2a5a',
           labelcolor='#c4b5fd', prop={'family': 'monospace', 'size': 6.5})

    else:
        # Generic fallback
        bars = axes[0].bar(range(len(names)), values, color=bcs,
                           edgecolor='#1a1a35', alpha=0.85)
        axes[0].set_xticks(range(len(names)))
        axes[0].set_xticklabels(names, rotation=30, ha='right',
                                color='#6060a0', fontsize=6.5,
                                fontfamily='monospace')
        axes[0].set_title("Profit per Stop",
                           color=color, fontsize=9, fontfamily='monospace')
        axes[0].set_ylabel("₹", color='#4040a0', fontsize=8,
                            fontfamily='monospace')

    # ── Right chart: segment distance vs service time (all algos) ──
    seg_dists = []
    prev_lat, prev_lon = origin
    for i in route:
        seg_dists.append(round(haversine(prev_lat, prev_lon, *coords[i]), 2))
        prev_lat, prev_lon = coords[i]

    axes[1].scatter(seg_dists, svc,
                    c=[color] * len(route),
                    s=90, edgecolors='#fff', linewidths=0.8,
                    zorder=5, alpha=0.9)
    for xi, yi, nm in zip(seg_dists, svc, names):
        axes[1].annotate(nm, (xi, yi),
                         textcoords="offset points", xytext=(5, 4),
                         fontsize=6, color='#c4b5fd',
                         fontfamily='monospace', zorder=6)
    # Trend line
    if len(seg_dists) > 1:
        z = np.polyfit(seg_dists, svc, 1)
        p = np.poly1d(z)
        xs = np.linspace(min(seg_dists), max(seg_dists), 50)
        axes[1].plot(xs, p(xs), color=color, linewidth=1,
                     linestyle='--', alpha=0.4, zorder=4)

    axes[1].set_xlabel("Segment Distance (km)", color='#4040a0',
                        fontsize=8, fontfamily='monospace')
    axes[1].set_ylabel("Service Time (min)", color='#4040a0',
                        fontsize=8, fontfamily='monospace')
    axes[1].set_title("Segment Distance vs Service Time",
                       color=color, fontsize=9, fontfamily='monospace')

    plt.suptitle(f"Algorithm Insights: {label}",
                 color='#c084fc', fontsize=11,
                 fontfamily='monospace', fontweight='bold', y=1.01)
    plt.tight_layout(pad=1.5)
    return fig


# ═══════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════
for k in ['df','df_filtered','origin','routes_ranked','d_mat',
          'bst','ht','ms_profit','ms_time','ms_prio']:
    if k not in st.session_state:
        st.session_state[k] = None


# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='padding:0.8rem 0 0.3rem;'>
    <div style='font-family:Syne,sans-serif;font-weight:900;font-size:1.4rem;
    background:linear-gradient(90deg,#c084fc,#60a5fa);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
    🚚 RouteXpert</div>
    <div style='font-family:Space Mono,monospace;font-size:0.62rem;
    color:#30306a;letter-spacing:0.15em;margin-top:2px;'>
    SMART DELIVERY OPTIMIZER</div></div>
    <hr style='border-color:#15153a;'>
    """, unsafe_allow_html=True)

    page = st.selectbox("Navigate", [
        "🏠 Upload & Configure",
        "🗺️ Route Map",
        "📊 Analytics",
        "🔬 Algorithm Details",
        "🧪 Data Structures Demo"
    ])

    if not FOLIUM_OK:
        st.warning("⚠️ Install streamlit-folium:\n`pip install streamlit-folium folium`")

    st.markdown("""<hr style='border-color:#15153a;'>
    <div style='font-family:Space Mono,monospace;font-size:0.62rem;
    color:#2a2a5a;line-height:1.9;'>
    ALGORITHMS ACTIVE<br>─────────────────<br>
    ✦ Haversine Distance<br>
    ✦ BST (Search by Value)<br>
    ✦ Hash Table Chaining<br>
    ✦ Merge Sort (D&amp;C)<br>
    ✦ Binary Search<br>
    ✦ Kruskal MST<br>
    ✦ Prim's MST<br>
    ✦ Branch &amp; Bound TSP<br>
    ✦ Multistage Graph DP<br>
    ✦ BFS on MST
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# HERO
# ═══════════════════════════════════════════════════════════════
st.markdown("""
<div class='hero'>
<div class='hero-title'>RouteXpert</div>
<div class='hero-sub'>ADSA Delivery Optimizer · BST · Hash Table · Merge Sort · Binary Search · Prim · Kruskal · B&amp;B TSP · Multistage DP · BFS on MST</div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 1 — UPLOAD & CONFIGURE
# ═══════════════════════════════════════════════════════════════
if "Upload" in page:

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("<div class='card'><div class='card-title'>📂 Upload Delivery Dataset</div>",
                    unsafe_allow_html=True)
        st.markdown("<div class='badge'>CSV FORMAT</div>", unsafe_allow_html=True)
        st.markdown("""
        <div style='font-family:Space Mono,monospace;font-size:0.7rem;
        color:#4040a0;margin-bottom:0.7rem;'>
        Required columns:<br>
        <b style='color:#c084fc;'>customer_name, latitude, longitude,<br>
        order_value, priority, service_time_min</b>
        </div>""", unsafe_allow_html=True)

        uploaded = st.file_uploader("Choose CSV file", type=['csv'])
        if uploaded:
            try:
                df = pd.read_csv(uploaded)
                req  = ['customer_name','latitude','longitude',
                        'order_value','priority','service_time_min']
                miss = [c for c in req if c not in df.columns]
                if miss:
                    st.error(f"❌ Missing columns: {miss}")
                else:
                    df['priority'] = df['priority'].str.upper().str.strip()
                    for col, default in [('address',''), ('city',''),
                                         ('weight_kg',1.0),('delivery_id',None)]:
                        if col not in df.columns:
                            df[col] = ([f"D{i:03d}" for i in range(len(df))]
                                       if col == 'delivery_id' else default)
                    st.session_state.df = df
                    st.success(f"✅ {len(df)} delivery records loaded!")
                    st.dataframe(df.head(6)[['delivery_id','customer_name','city',
                                             'order_value','priority']], width='stretch')
            except Exception as e:
                st.error(f"Error reading file: {e}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='card'><div class='card-title'>📍 Your Origin Location</div>",
                    unsafe_allow_html=True)
        st.markdown("<div class='badge'>GPS / CITY PRESET</div>", unsafe_allow_html=True)

        mode = st.radio("Location Mode", ["Manual Entry", "City Preset"], horizontal=True)
        city_presets = {
            "Coimbatore": (11.0168, 76.9558),
            "Chennai":    (13.0827, 80.2707),
            "Bangalore":  (12.9716, 77.5946),
            "Mumbai":     (19.0760, 72.8777),
            "Hyderabad":  (17.3850, 78.4867),
            "Delhi":      (28.6139, 77.2090),
            "Pune":       (18.5204, 73.8567),
            "Kochi":      (9.9312,  76.2673),
            "Sulur":      (11.0230, 77.1245),
        }
        if mode == "Manual Entry":
            lat = st.number_input("Latitude",  value=11.0168, format="%.6f")
            lon = st.number_input("Longitude", value=76.9558, format="%.6f")
            nm  = st.text_input("Location Label", "My Warehouse")
        else:
            city = st.selectbox("City", list(city_presets.keys()))
            lat, lon = city_presets[city]
            nm = city + " Hub"
            st.info(f"📍 {lat:.4f}, {lon:.4f}")

        if st.button("✅ Confirm Origin"):
            st.session_state.origin = (lat, lon, nm)
            st.success(f"Origin set: **{nm}** ({lat:.4f}, {lon:.4f})")
        st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.df is not None:
        st.markdown("---")
        st.markdown("### 🎛️ Filter & Configure Deliveries")
        df = st.session_state.df.copy()

        c1, c2, c3 = st.columns(3)
        with c1:
            prios = st.multiselect("Priority Filter", ['HIGH','MEDIUM','LOW'],
                                   default=['HIGH','MEDIUM','LOW'])
        with c2:
            max_s = st.slider("Max Stops per Route", 3, min(15, len(df)), min(8, len(df)))
        with c3:
            min_o = st.number_input("Min Order Value (₹)", value=0, step=100)

        dff = (df[df['priority'].isin(prios) & (df['order_value'] >= min_o)]
                 .head(max_s).reset_index(drop=True))
        st.markdown(f"**{len(dff)} deliveries selected:**")
        show = ['delivery_id','customer_name','city','order_value',
                'weight_kg','priority','service_time_min']
        st.dataframe(dff[[c for c in show if c in dff.columns]],
                     width='stretch', height=200)
        st.session_state.df_filtered = dff

        st.markdown("---")
        st.markdown("### 🚀 Run Route Optimization")

        if st.session_state.origin is None:
            st.warning("⚠️ Please confirm your origin location above first.")
        elif len(dff) < 2:
            st.warning("⚠️ Need at least 2 delivery stops.")
        elif st.button("🔍 Find Optimised Routes"):
            with st.spinner("⚙️ Running all ADSA algorithms…"):
                origin = (st.session_state.origin[0], st.session_state.origin[1])
                nd     = len(dff)
                coords = list(zip(dff['latitude'], dff['longitude']))

                # Distance matrix
                d_mat = [[haversine(*coords[i], *coords[j])
                          for j in range(nd)] for i in range(nd)]
                st.session_state.d_mat = d_mat

                o_dists = [haversine(origin[0], origin[1],
                                     coords[i][0], coords[i][1])
                           for i in range(nd)]

                # Build BST + Hash Table + Merge Sort
                bst = build_order_bst(dff)
                st.session_state.bst = bst

                ht = build_customer_hash(dff)
                st.session_state.ht = ht

                ms_profit, ms_time, ms_prio = merge_sort_deliveries(dff)
                st.session_state.ms_profit  = ms_profit
                st.session_state.ms_time    = ms_time
                st.session_state.ms_prio    = ms_prio

                routes_raw = []

                # ① Branch & Bound (≤8 stops)
                if nd <= 8:
                    _, bb_t, _ = bb_tsp(d_mat)
                    routes_raw.append(([x for x in bb_t[:-1]], "B&B Exact"))

                # ② Multistage DP
                ms_path = multistage_dp(dff, d_mat, o_dists)
                routes_raw.append((ms_path, "Multistage DP"))

                # ③ Merge-Sort Profit-First
                routes_raw.append((ms_profit[:], "MergeSort Profit"))

                # ④ Kruskal MST + BFS
                edges = [(d_mat[i][j], i, j)
                         for i in range(nd) for j in range(i+1, nd)]
                mst_e = kruskal_mst(nd, edges)
                adj_m = {i: [] for i in range(nd)}
                for w, u, v in mst_e:
                    adj_m[u].append(v); adj_m[v].append(u)
                bfs_o = bfs_on_mst(adj_m, nd)
                routes_raw.append((bfs_o, "Kruskal+BFS"))

                # ⑤ Prim MST + BFS
                prim_e = prim_mst(nd, d_mat)
                adj_p  = {i: [] for i in range(nd)}
                for w, u, v in prim_e:
                    adj_p[u].append(v); adj_p[v].append(u)
                prim_bfs = bfs_on_mst(adj_p, nd)
                routes_raw.append((prim_bfs, "Prim+BFS"))

                # ⑥ BST Inorder (sorted by order_value)
                bst_order_raw = bst.inorder()
                bst_route = merge_sort([idx for _, idx in bst_order_raw],
                                       key_fn=lambda i: -dff.iloc[i]['order_value'])
                routes_raw.append((bst_route, "BST Inorder"))

                # Score & rank
                scored = []
                for route, label in routes_raw:
                    if not route: continue
                    stats = score_route(route, d_mat, dff, origin)
                    if stats:
                        scored.append((route, stats, label))
                scored.sort(key=lambda x: x[1]['score'], reverse=True)

                st.session_state.routes_ranked = scored
                st.success("✅ Optimization complete! Go to **🗺️ Route Map**.")


# ═══════════════════════════════════════════════════════════════
# PAGE 2 — ROUTE MAP  (ENHANCED)
# ═══════════════════════════════════════════════════════════════
elif "Route Map" in page:
    if st.session_state.routes_ranked is None:
        st.warning("⚠️ Upload data and run optimization on the Home page first.")
    else:
        routes = st.session_state.routes_ranked
        dff    = st.session_state.df_filtered
        d_mat  = st.session_state.d_mat
        origin = (st.session_state.origin[0], st.session_state.origin[1])
        oname  = st.session_state.origin[2]
        best_r, best_s, best_l = routes[0]

        # ── Best-route hero card ─────────────────────────────────
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#071a07,#051520);
            border:2px solid #22c55e;border-radius:14px;padding:1.2rem 1.8rem;
            margin-bottom:1.2rem;box-shadow:0 0 30px rgba(34,197,94,0.12);'>
            <div style='font-family:Space Mono,monospace;font-size:0.63rem;
                color:#15803d;letter-spacing:0.15em;margin-bottom:0.5rem;'>
                ⭐ OPTIMAL ROUTE · ALGORITHM: {best_l}
            </div>
            <div style='display:flex;gap:1rem;flex-wrap:wrap;'>
                <div style='background:#0a1a0a;border:1px solid #166534;border-radius:8px;
                    padding:0.6rem 1.1rem;text-align:center;flex:1;min-width:80px;'>
                    <div style='font-family:Space Mono,monospace;font-size:1.2rem;
                        font-weight:700;color:#22c55e;'>₹{best_s["total_profit"]:,}</div>
                    <div style='font-size:0.6rem;color:#4040a0;text-transform:uppercase;'>Total Profit</div>
                </div>
                <div style='background:#0a1a0a;border:1px solid #166534;border-radius:8px;
                    padding:0.6rem 1.1rem;text-align:center;flex:1;min-width:80px;'>
                    <div style='font-family:Space Mono,monospace;font-size:1.2rem;
                        font-weight:700;color:#22c55e;'>{best_s["distance_km"]} km</div>
                    <div style='font-size:0.6rem;color:#4040a0;text-transform:uppercase;'>Distance</div>
                </div>
                <div style='background:#0a1a0a;border:1px solid #166534;border-radius:8px;
                    padding:0.6rem 1.1rem;text-align:center;flex:1;min-width:80px;'>
                    <div style='font-family:Space Mono,monospace;font-size:1.2rem;
                        font-weight:700;color:#22c55e;'>{best_s["time_min"]} min</div>
                    <div style='font-size:0.6rem;color:#4040a0;text-transform:uppercase;'>Total Time</div>
                </div>
                <div style='background:#0a1a0a;border:1px solid #166534;border-radius:8px;
                    padding:0.6rem 1.1rem;text-align:center;flex:1;min-width:80px;'>
                    <div style='font-family:Space Mono,monospace;font-size:1.2rem;
                        font-weight:700;color:#22c55e;'>{len(best_r)}</div>
                    <div style='font-size:0.6rem;color:#4040a0;text-transform:uppercase;'>Stops</div>
                </div>
                <div style='background:#0a1a0a;border:1px solid #166534;border-radius:8px;
                    padding:0.6rem 1.1rem;text-align:center;flex:1;min-width:80px;'>
                    <div style='font-family:Space Mono,monospace;font-size:1.2rem;
                        font-weight:700;color:#22c55e;'>{best_s["score"]}</div>
                    <div style='font-size:0.6rem;color:#4040a0;text-transform:uppercase;'>Opt. Score</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

        # ── Optimal delivery sequence pills ─────────────────────
        st.markdown("#### 🛣️ Optimal Delivery Sequence")
        pc = {'HIGH':'#f97316','MEDIUM':'#3b82f6','LOW':'#6b7280'}
        seq_html = (f"<span class='node-pill' "
                    f"style='border-color:#ef4444;color:#fca5a5;'>🏠 {oname}</span>")
        for idx in best_r:
            row = dff.iloc[idx]
            c   = pc.get(row['priority'], '#6d28d9')
            seq_html += (f" <span style='color:#4c1d95;'>→</span> "
                         f"<span class='node-pill' style='border-color:{c};color:{c};'>"
                         f"{row['customer_name']}</span>")
        seq_html += (" <span style='color:#4c1d95;'>→</span> "
                     "<span class='node-pill' "
                     "style='border-color:#ef4444;color:#fca5a5;'>🏠 Return</span>")
        st.markdown(f"<div style='background:#0d0d20;border:1px solid #1a1a35;"
                    f"border-radius:10px;padding:1rem;line-height:2.8;'>{seq_html}</div>",
                    unsafe_allow_html=True)

        # ── Overview map (all routes) ────────────────────────────
        st.markdown("---")
        st.markdown("#### 🗺️ All-Routes Overview Map")
        if FOLIUM_OK:
            tab1, tab2 = st.tabs(["🌍 Interactive (Folium)", "📐 Static (Matplotlib)"])
            with tab1:
                st.caption("Click any marker for delivery details · Green = optimal route")
                st_folium(plot_folium_map(origin, dff, routes), width=None, height=520)
            with tab2:
                fig = plot_route_map(origin, dff, routes)
                st.pyplot(fig); plt.close()
        else:
            fig = plot_route_map(origin, dff, routes)
            st.pyplot(fig); plt.close()

        # ── All routes ranked with per-route map + insight chart ─
        st.markdown("---")
        st.markdown("#### 📋 All Routes Ranked — Click to Explore Map & Insights")

        ROUTE_COLORS = ['#22c55e','#3b82f6','#f59e0b','#ec4899',
                        '#8b5cf6','#34d399','#60a5fa','#f97316','#a78bfa','#67e8f9']
        EMOJIS       = ["⭐ BEST","2nd","3rd","4th","5th",
                        "6th","7th","8th","9th","10th"]

        ALGO_BLURBS = {
            "B&B":         ("Branch & Bound TSP exhaustively explores all tour permutations, "
                            "pruning branches that exceed the current best. "
                            "Guarantees the globally shortest tour. "
                            "The left chart shows cumulative travel distance stop-by-stop."),
            "Merge":       ("Merge Sort (Divide & Conquer) recursively splits deliveries and merges "
                            "them in descending profit order. Highest-value stops are visited first. "
                            "The bar chart shows the profit-sorted visit order."),
            "BST":         ("Binary Search Tree stores deliveries keyed by order_value. "
                            "Inorder traversal yields ascending-value sequence. "
                            "The step chart shows the monotone BST traversal path."),
            "Kruskal":     ("Kruskal's MST builds a minimum spanning tree by greedily adding "
                            "the shortest edges via Union-Find (path compression + union by rank), "
                            "then BFS walks the tree to produce the delivery order. "
                            "The chart shows every MST edge weight."),
            "Prim":        ("Prim's Algorithm grows the MST by always attaching the nearest "
                            "unvisited node, then BFS traverses it for the delivery sequence. "
                            "The chart shows the minimum connecting edge for each node."),
            "Multistage":  ("Multistage Graph DP partitions stops into HIGH→MEDIUM→LOW priority "
                            "stages and finds the minimum-cost inter-stage path via DP. "
                            "The chart groups profit by priority stage."),
            "DP":          ("Multistage Graph DP partitions stops into HIGH→MEDIUM→LOW priority "
                            "stages and finds the minimum-cost inter-stage path via DP. "
                            "The chart groups profit by priority stage."),
        }

        for i, (route, stats, label) in enumerate(routes[:10]):
            tag   = EMOJIS[i] if i < len(EMOJIS) else f"#{i+1}"
            color = ROUTE_COLORS[i % len(ROUTE_COLORS)]

            with st.expander(
                f"{tag}  ·  {label}  ·  ₹{stats['total_profit']:,}"
                f"  ·  {stats['time_min']} min  ·  {stats['distance_km']} km"
            ):
                # Metrics row
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Profit",   f"₹{stats['total_profit']:,}")
                c2.metric("Time",     f"{stats['time_min']} min")
                c3.metric("Distance", f"{stats['distance_km']} km")
                c4.metric("Score",    stats['score'])

                # Delivery sequence text
                names_seq = " → ".join(
                    [dff.iloc[idx]['customer_name'] for idx in route]
                )
                st.markdown(
                    f"<div class='result-info'>"
                    f"🏠 {oname} → {names_seq} → 🏠 Return"
                    f"</div>",
                    unsafe_allow_html=True
                )

                st.markdown(f"""
                <div style='font-family:Space Mono,monospace;font-size:0.65rem;
                    color:{color};letter-spacing:0.12em;margin:0.7rem 0 0.4rem;'>
                    ↓ ROUTE MAP &amp; ALGORITHM INSIGHTS
                </div>""", unsafe_allow_html=True)

                # Side-by-side: map | insight chart
                map_col, chart_col = st.columns([1, 1])

                with map_col:
                    st.markdown(f"**🗺️ Route Map — {label}**")
                    try:
                        fig_map = plot_single_route_map(
                            origin, dff, route, label, color, oname
                        )
                        st.pyplot(fig_map)
                        plt.close(fig_map)
                    except Exception as e:
                        st.error(f"Map error: {e}")

                with chart_col:
                    st.markdown(f"**📊 Algorithm Insights — {label}**")
                    try:
                        fig_chart = plot_algo_chart(
                            label, route, dff, d_mat, origin, color, oname
                        )
                        st.pyplot(fig_chart)
                        plt.close(fig_chart)
                    except Exception as e:
                        st.error(f"Chart error: {e}")

                # Algorithm explanation blurb
                blurb = next(
                    (v for k, v in ALGO_BLURBS.items() if k in label),
                    f"**{label}** — see the Algorithm Details page for a full explanation."
                )
                st.markdown(
                    f"<div style='background:#0d0d20;border-left:3px solid {color};"
                    f"border-radius:6px;padding:0.7rem 1rem;"
                    f"font-size:0.8rem;color:#8080b0;margin-top:0.6rem;'>"
                    f"ℹ️ {blurb}</div>",
                    unsafe_allow_html=True
                )


# ═══════════════════════════════════════════════════════════════
# PAGE 3 — ANALYTICS
# ═══════════════════════════════════════════════════════════════
elif "Analytics" in page:
    if st.session_state.routes_ranked is None:
        st.warning("⚠️ Run optimization first.")
    else:
        routes = st.session_state.routes_ranked
        dff    = st.session_state.df_filtered

        st.markdown("### 📊 Route Comparison Analytics")
        top    = routes[:min(8, len(routes))]
        labels = [r[2] for r in top]
        profits= [r[1]['total_profit'] for r in top]
        times  = [r[1]['time_min']     for r in top]
        dists  = [r[1]['distance_km']  for r in top]
        scores = [r[1]['score']        for r in top]

        bar_colors = ['#22c55e','#3b82f6','#f59e0b','#ec4899',
                      '#8b5cf6','#34d399','#60a5fa','#f97316'][:len(labels)]

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.patch.set_facecolor('#060610')
        for ax, data, ylabel, title in [
            (axes[0], profits, '₹',   'Total Profit (₹)'),
            (axes[1], times,   'min', 'Total Time (min)'),
            (axes[2], dists,   'km',  'Distance (km)'),
        ]:
            ax.set_facecolor('#0d0d20')
            bars = ax.bar(range(len(labels)), data, color=bar_colors,
                          edgecolor='#1a1a35', alpha=0.9)
            bars[0].set_edgecolor('#22c55e'); bars[0].set_linewidth(2.5)
            for b, v in zip(bars, data):
                ax.text(b.get_x() + b.get_width()/2, b.get_height() + max(data)*0.01,
                        f"{v:,.0f}", ha='center', color='#c084fc',
                        fontsize=7.5, fontfamily='monospace')
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=25, ha='right',
                               color='#6060a0', fontsize=7, fontfamily='monospace')
            ax.set_ylabel(ylabel, color='#4040a0', fontsize=8, fontfamily='monospace')
            ax.set_title(title, color='#c084fc', fontsize=9.5,
                         fontfamily='monospace', pad=8)
            ax.tick_params(colors='#4040a0')
            ax.spines[:].set_color('#1a1a35')
        plt.tight_layout(pad=1.5)
        st.pyplot(fig); plt.close()

        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Priority Distribution")
            prio_c = dff['priority'].value_counts()
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            fig2.patch.set_facecolor('#060610')
            ax2.set_facecolor('#0d0d20')
            ax2.pie(prio_c.values, labels=prio_c.index, autopct='%1.0f%%',
                    colors=['#f97316','#3b82f6','#6b7280'],
                    textprops={'color':'#c084fc','fontfamily':'monospace','fontsize':9},
                    wedgeprops={'edgecolor':'#0d0d20','linewidth':2})
            ax2.set_title("Priority Mix", color='#c084fc',
                          fontfamily='monospace', fontsize=11)
            st.pyplot(fig2); plt.close()

        with col_b:
            st.markdown("#### Profit per Stop — Optimal Route")
            best_r = routes[0][0]
            names  = [dff.iloc[i]['customer_name'].split()[0] for i in best_r]
            profs  = [dff.iloc[i]['order_value'] for i in best_r]
            bcs    = ['#22c55e' if dff.iloc[i]['priority']=='HIGH'
                      else '#3b82f6' if dff.iloc[i]['priority']=='MEDIUM'
                      else '#6b7280' for i in best_r]
            fig3, ax3 = plt.subplots(figsize=(5, 4))
            fig3.patch.set_facecolor('#060610')
            ax3.set_facecolor('#0d0d20')
            ax3.bar(range(len(names)), profs, color=bcs, edgecolor='#1a1a35')
            ax3.set_xticks(range(len(names)))
            ax3.set_xticklabels(names, rotation=30, ha='right',
                                color='#6060a0', fontsize=8, fontfamily='monospace')
            ax3.set_title("Profit per Stop", color='#c084fc',
                          fontfamily='monospace', fontsize=10)
            ax3.tick_params(colors='#4040a0')
            ax3.spines[:].set_color('#1a1a35')
            ax3.set_ylabel("₹", color='#4040a0', fontsize=9, fontfamily='monospace')
            st.pyplot(fig3); plt.close()

        if st.session_state.ms_profit:
            st.markdown("---")
            st.markdown("#### 🔃 Deliveries Sorted by Merge Sort (Profit ↓)")
            ms_df = dff.iloc[st.session_state.ms_profit][
                [c for c in ['customer_name','city','order_value','priority','service_time_min']
                 if c in dff.columns]].copy()
            ms_df.index = range(1, len(ms_df)+1)
            st.dataframe(ms_df, width='stretch')

        st.markdown("---")
        st.markdown("#### Ordered Delivery Table — Optimal Route")
        show = ['customer_name','city','address','order_value',
                'priority','weight_kg','service_time_min']
        odf = dff.iloc[routes[0][0]][[c for c in show if c in dff.columns]].copy()
        odf.index = range(1, len(odf)+1)
        st.dataframe(odf, width='stretch')


# ═══════════════════════════════════════════════════════════════
# PAGE 4 — ALGORITHM DETAILS
# ═══════════════════════════════════════════════════════════════
elif "Algorithm" in page:
    st.markdown("### 🔬 All ADSA Algorithms Explained")

    algos = [
        ("① Haversine Distance",         "GEOMETRY",              "#c084fc",
         "Computes real geographic distance between two GPS coordinates using the spherical Earth formula. Builds the full N×N distance matrix for all delivery nodes.",
         "O(1) per pair · O(N²) full matrix"),
        ("② Binary Search Tree (BST)",   "TREE / DATA STRUCTURE", "#34d399",
         "Each delivery is inserted by order_value. Enables O(log N) lookup to find deliveries above a profit threshold and inorder traversal for sorted route generation.",
         "Insert O(log N) · Search O(log N) · Inorder O(N)"),
        ("③ Hash Table (Sep. Chaining)", "HASH / DATA STRUCTURE", "#60a5fa",
         "Customer-name keyed hash map with separate chaining for collision handling. Enables O(1) average delivery lookup by name during route display.",
         "Insert/Lookup O(1) avg · O(N) worst"),
        ("④ Merge Sort (Divide & Conquer)","SORTING",             "#f59e0b",
         "Custom divide-and-conquer merge sort used to sort deliveries by profit, service time, and priority — replacing Python's built-in sorted().",
         "O(N log N) time · O(N) space"),
        ("⑤ Binary Search",              "SEARCH",                "#f97316",
         "Applied on the merge-sorted profit list to locate deliveries nearest to any target order value in O(log N) steps.",
         "O(log N)"),
        ("⑥ Kruskal's MST",              "GREEDY / UNION-FIND",   "#ec4899",
         "Builds Minimum Spanning Tree using Union-Find with path compression and union by rank on merge-sort ordered edges.",
         "O(E log E)"),
        ("⑦ Prim's Algorithm",           "GREEDY / MST",          "#a78bfa",
         "Alternative MST construction starting from node 0, greedily adding the nearest unvisited node each step. Produces a different spanning tree used in Prim+BFS route.",
         "O(V²)"),
        ("⑧ Branch & Bound TSP",         "EXACT / PRUNING",       "#fb923c",
         "Explores the full solution tree, pruning branches that exceed current best cost. Guarantees global optimum. Used when stops ≤ 8.",
         "O(N!) worst · O(2^N) practical"),
        ("⑨ Multistage Graph DP",        "DYNAMIC PROGRAMMING",   "#e879f9",
         "Deliveries are partitioned into stages (HIGH→MEDIUM→LOW priority). DP computes min-cost transitions between stages and reconstructs the optimal inter-stage path.",
         "O(V² · S) where S = number of stages"),
        ("⑩ BFS on MST",                 "GRAPH TRAVERSAL",       "#67e8f9",
         "Breadth-First Search over the Kruskal/Prim MST produces a delivery order that minimises backtracking and leverages the minimum spanning structure.",
         "O(V+E)"),
    ]

    for title, badge, color, desc, complexity in algos:
        st.markdown(f"""
        <div style='background:#0d0d20;border:1px solid #1a1a35;
            border-left:3px solid {color};border-radius:12px;
            padding:1rem 1.4rem;margin-bottom:0.8rem;'>
            <div style='display:flex;justify-content:space-between;
                align-items:center;margin-bottom:0.3rem;'>
                <span style='font-weight:700;font-size:0.95rem;color:{color};'>{title}</span>
                <span style='font-family:Space Mono,monospace;font-size:0.58rem;
                    color:#4040a0;background:#12122a;border:1px solid #222250;
                    border-radius:4px;padding:2px 8px;letter-spacing:0.1em;'>{badge}</span>
            </div>
            <div style='font-size:0.82rem;color:#8080b0;margin-bottom:0.4rem;'>{desc}</div>
            <div style='font-family:Space Mono,monospace;font-size:0.68rem;color:#4040a0;'>
                Complexity: <span style='color:{color};'>{complexity}</span>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='background:#0d0d20;border:1px solid #2a1560;
        border-radius:12px;padding:1.2rem 1.6rem;'>
        <div style='font-family:Space Mono,monospace;font-weight:700;
            font-size:0.95rem;color:#c084fc;margin-bottom:0.6rem;'>
            🎯 Composite Optimization Score
        </div>
        <div style='font-family:Space Mono,monospace;color:#86efac;
            font-size:1rem;margin-bottom:0.8rem;'>
            Score = (Total_Profit + Priority_Bonus) ÷ Total_Time_Minutes
        </div>
        <div style='font-family:Space Mono,monospace;font-size:0.72rem;
            color:#5050a0;line-height:1.9;'>
            Priority Bonus: HIGH = +₹300 · MEDIUM = +₹100 · LOW = +₹0<br>
            Total Time = Travel Time (dist ÷ 40 km/h × 60) + Σ Service Times<br>
            Higher score = more rupees earned per minute → balances speed AND profit
        </div>
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 5 — DATA STRUCTURES DEMO
# ═══════════════════════════════════════════════════════════════
elif "Data Structures" in page:
    st.markdown("### 🧪 Data Structures Live Demo")

    if st.session_state.df_filtered is None:
        st.warning("⚠️ Upload data and run optimization first to populate data structures.")
    else:
        dff   = st.session_state.df_filtered
        bst   = st.session_state.bst
        ht    = st.session_state.ht
        ms_p  = st.session_state.ms_profit
        ms_t  = st.session_state.ms_time
        ms_pr = st.session_state.ms_prio

        if bst is None:
            st.info("Run optimization first to build all data structures.")
        else:
            # ── BST ──────────────────────────────────────────────
            st.markdown("---")
            st.markdown("#### 🌲 Binary Search Tree — Search by Order Value")
            c1, c2 = st.columns([1, 2])
            with c1:
                search_val = st.number_input("Search order value (₹)",
                                             min_value=0,
                                             max_value=int(dff['order_value'].max())+1,
                                             value=int(dff['order_value'].median()))
                if st.button("🔍 BST Search"):
                    node = bst.search(search_val)
                    if node:
                        row = dff.iloc[node.data]
                        st.markdown(f"""<div class='result-ok'>
                        ✅ Found: <b>{row['customer_name']}</b><br>
                        Order: ₹{row['order_value']:,} · {row['priority']}</div>""",
                        unsafe_allow_html=True)
                    else:
                        st.markdown("<div class='result-info'>❌ Exact value not found. Showing closest:</div>",
                                    unsafe_allow_html=True)

                lo_val = st.number_input("Range Search — Min (₹)", value=500,  step=100)
                hi_val = st.number_input("Range Search — Max (₹)", value=2000, step=100)
                if st.button("🔎 BST Range Search"):
                    results = bst.range_search(lo_val, hi_val)
                    if results:
                        rows = [dff.iloc[idx] for _, idx in results]
                        df_r = pd.DataFrame([{'Name': r['customer_name'],
                                              'Value': r['order_value'],
                                              'Priority': r['priority']} for r in rows])
                        st.dataframe(df_r, width='stretch')
                    else:
                        st.info("No deliveries in that range.")

            with c2:
                st.markdown("**BST Inorder (Ascending by order_value):**")
                inorder_data = bst.inorder()
                if inorder_data:
                    io_df = pd.DataFrame([
                        {'Order Value (₹)': k,
                         'Customer': dff.iloc[v]['customer_name'],
                         'Priority': dff.iloc[v]['priority']}
                        for k, v in inorder_data
                    ])
                    st.dataframe(io_df, height=200, width='stretch')

            # ── Hash Table ───────────────────────────────────────
            st.markdown("---")
            st.markdown("#### 🗄️ Hash Table with Separate Chaining — O(1) Customer Lookup")
            c3, c4 = st.columns([1, 2])
            with c3:
                lookup_name = st.text_input("Customer Name Lookup", placeholder="Type name…")
                if st.button("🔍 Hash Lookup"):
                    rec = ht.get(lookup_name)
                    if rec:
                        st.markdown(f"""<div class='result-ok'>
                        ✅ <b>{lookup_name}</b><br>
                        Order Value: ₹{rec['order_value']:,}<br>
                        Priority: {rec['priority']}<br>
                        Coords: ({rec['lat']:.4f}, {rec['lon']:.4f})</div>""",
                        unsafe_allow_html=True)
                    else:
                        st.markdown("<div class='result-info'>❌ Customer not found in hash table.</div>",
                                    unsafe_allow_html=True)
                st.markdown(f"""
                <div style='font-family:Space Mono,monospace;font-size:0.72rem;
                    color:#4040a0;margin-top:0.8rem;'>
                    Table Size: {ht.size}<br>
                    Entries: {ht.count}<br>
                    Load Factor: {ht.load_factor():.2f}
                </div>""", unsafe_allow_html=True)

            with c4:
                st.markdown("**Chain Length Distribution:**")
                cl = ht.chain_lengths()
                non_empty = [(i, l) for i, l in enumerate(cl) if l > 0]
                if non_empty:
                    fig_ht, ax_ht = plt.subplots(figsize=(6, 2.5))
                    fig_ht.patch.set_facecolor('#060610')
                    ax_ht.set_facecolor('#0d0d20')
                    ax_ht.bar([x[0] for x in non_empty], [x[1] for x in non_empty],
                              color='#60a5fa', edgecolor='#1a1a35', width=0.6)
                    ax_ht.set_title("Non-empty Bucket Chain Lengths",
                                    color='#c084fc', fontfamily='monospace', fontsize=9)
                    ax_ht.set_xlabel("Bucket Index", color='#4040a0',
                                     fontsize=8, fontfamily='monospace')
                    ax_ht.set_ylabel("Chain Length", color='#4040a0',
                                     fontsize=8, fontfamily='monospace')
                    ax_ht.tick_params(colors='#4040a0')
                    ax_ht.spines[:].set_color('#1a1a35')
                    plt.tight_layout()
                    st.pyplot(fig_ht); plt.close()

            # ── Merge Sort + Binary Search ───────────────────────
            st.markdown("---")
            st.markdown("#### 🔃 Merge Sort Results (Divide & Conquer)")
            t1, t2, t3 = st.tabs(["By Profit ↓", "By Service Time ↑", "By Priority"])
            with t1:
                if ms_p:
                    msp_df = dff.iloc[ms_p][['customer_name','order_value','priority']].copy()
                    msp_df.index = range(1, len(msp_df)+1)
                    st.dataframe(msp_df, width='stretch', height=200)
            with t2:
                if ms_t:
                    mst_df = dff.iloc[ms_t][['customer_name','service_time_min','priority']].copy()
                    mst_df.index = range(1, len(mst_df)+1)
                    st.dataframe(mst_df, width='stretch', height=200)
            with t3:
                if ms_pr:
                    mspr_df = dff.iloc[ms_pr][['customer_name','priority','order_value']].copy()
                    mspr_df.index = range(1, len(mspr_df)+1)
                    st.dataframe(mspr_df, width='stretch', height=200)

            st.markdown("---")
            st.markdown("#### 🔎 Binary Search on Profit-Sorted List")
            bs_target = st.number_input("Target order value (₹) to binary-search",
                                        min_value=0,
                                        max_value=int(dff['order_value'].max())+1,
                                        value=int(dff['order_value'].mean()))
            if st.button("Run Binary Search") and ms_p:
                idx_found, steps = binary_search_profit(ms_p, dff, bs_target)
                st.markdown(f"**Found closest match at position {idx_found+1}: "
                            f"{dff.iloc[ms_p[idx_found]]['customer_name']} "
                            f"(₹{dff.iloc[ms_p[idx_found]]['order_value']:,})**")
                steps_df = pd.DataFrame(steps)
                st.dataframe(steps_df, width='stretch')