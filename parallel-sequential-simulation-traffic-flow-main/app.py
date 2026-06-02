"""
app.py – Streamlit web interface for the traffic flow simulation.

Run with:
    streamlit run app.py
"""

import os
import platform
import importlib
import multiprocessing as mp
from contextlib import contextmanager
from pathlib import Path

# Windows multiprocessing fix – must run before any GUI/worker code
if platform.system() == "Windows":
    mp.freeze_support()

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Traffic Flow Simulation",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Genel arka plan ── */
.stApp { background-color: #FFFFFF; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #0A2342;
}
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stNumberInput label,
[data-testid="stSidebar"] .stToggle label {
    color: #FFFFFF !important;
}

/* ── Sidebar bölücü çizgi ── */
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.25);
}

/* ── Birincil buton ── */
.stButton > button[kind="primary"] {
    background-color: #FFFFFF;
    color: #0A2342;
    border: 2px solid #FFFFFF;
    font-weight: 700;
    letter-spacing: 0.04em;
}
.stButton > button[kind="primary"]:hover {
    background-color: #C9D9EE;
    color: #0A2342;
    border-color: #C9D9EE;
}

/* ── Metrik kartlar ── */
[data-testid="stMetric"] {
    background-color: #EEF2F7;
    border-left: 4px solid #0A2342;
    padding: 12px 16px;
    border-radius: 6px;
}
[data-testid="stMetricLabel"]  { color: #0A2342 !important; font-weight: 600; }
[data-testid="stMetricValue"]  { color: #0A2342 !important; }
[data-testid="stMetricDelta"]  { color: #2E6DA4 !important; }

/* ── Tab başlıkları ── */
.stTabs [data-baseweb="tab"] {
    color: #0A2342;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    border-bottom: 3px solid #0A2342 !important;
}

/* ── Başlık ── */
h1, h2, h3, h4 { color: #0A2342; }

/* ── Info / Success kutuları ── */
[data-testid="stAlert"] { border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

_CONFIG_PATH = Path(__file__).parent / "config.py"


@contextmanager
def _patched_config(**overrides):
    """
    Temporarily overrides config.py on disk *and* in memory so that both
    the main process and any spawn-mode subprocesses (Windows mp) see the
    updated values.  Reloads src.sequential / src.parallel so their
    module-level constants pick up the new values too.
    """
    import config as _cfg

    original_attrs = {k: getattr(_cfg, k) for k in overrides}
    original_text  = _CONFIG_PATH.read_text(encoding="utf-8")

    # Patch in-memory
    for k, v in overrides.items():
        setattr(_cfg, k, v)

    # Patch file (subprocess re-imports read the file directly)
    new_lines = []
    for line in original_text.splitlines():
        matched = False
        if not line.strip().startswith("#"):
            for k, v in overrides.items():
                lhs = line.split("=")[0].strip()
                if lhs == k:
                    new_lines.append(f"{k} = {repr(v)}")
                    matched = True
                    break
        if not matched:
            new_lines.append(line)
    _CONFIG_PATH.write_text("\n".join(new_lines), encoding="utf-8")

    # Reload modules with module-level config reads
    import src.sequential as _seq
    import src.parallel   as _par
    importlib.reload(_seq)
    importlib.reload(_par)

    try:
        yield _cfg
    finally:
        _CONFIG_PATH.write_text(original_text, encoding="utf-8")
        for k, v in original_attrs.items():
            setattr(_cfg, k, v)
        importlib.reload(_seq)
        importlib.reload(_par)


def _load_plot(filename: str):
    path = Path("output/plots") / filename
    return Image.open(path) if path.exists() else None


def _show_plots(has_parallel: bool) -> None:
    """Render all simulation result plots as tabs."""
    tab_names = ["Heat Maps", "Congestion Timeline"]
    if has_parallel:
        tab_names += [
            "Sector Workload",
            "Wait Distribution",
            "Partition Analysis",
            "Summary Table",
        ]
    else:
        tab_names.append("Partition Analysis")

    tabs = st.tabs(tab_names)

    with tabs[0]:
        col_s, col_p = st.columns(2)
        img_s = _load_plot("heatmap_sequential.png")
        img_p = _load_plot("heatmap_parallel.png")
        if img_s:
            col_s.image(img_s, caption="Sequential – Traffic Density",
                        use_container_width=True)
        if img_p:
            col_p.image(img_p, caption="Parallel – Traffic Density",
                        use_container_width=True)
        elif not has_parallel:
            col_p.info("Parallel simulation was not run.")

    with tabs[1]:
        img = _load_plot("congestion_timeline.png")
        if img:
            st.image(img, use_container_width=True)

    if has_parallel:
        with tabs[2]:
            img = _load_plot("sector_workload.png")
            if img:
                st.image(img, use_container_width=True)
        with tabs[3]:
            img = _load_plot("wait_time_distribution.png")
            if img:
                st.image(img, use_container_width=True)
        with tabs[4]:
            img = _load_plot("partition_analysis.png")
            if img:
                st.image(img, use_container_width=True)
        with tabs[5]:
            img = _load_plot("summary_table.png")
            if img:
                st.image(img, use_container_width=True)
    else:
        with tabs[2]:
            img = _load_plot("partition_analysis.png")
            if img:
                st.image(img, use_container_width=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Parameters")

    num_vehicles = st.slider("Number of Vehicles", 100, 2000, 1000, step=50)
    run_parallel = st.toggle("Parallel Simulation", value=True)

    st.divider()

    with st.expander("Advanced Settings", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            grid_size = st.number_input("Grid (NxN)", 10, 50, 35, step=5)
            sectors_x = st.selectbox("Sector X", [1, 2, 3], index=1)
        with col_b:
            sim_dur   = st.number_input("Duration (min)", 60, 240, 120, step=10)
            sectors_y = st.selectbox("Sector Y", [1, 2, 3], index=1)

        rush_start  = st.slider("Rush Hour Start (min)", 0, 90, 40)
        rush_end    = st.slider("Rush Hour End (min)",   30, 120, 80)
        rush_frac   = st.slider("Rush Hour Vehicle Ratio", 0.3, 0.9, 0.70, step=0.05)
        sync_int    = st.slider("Synchronization (min)", 5, 30, 10)
        reroute_int = st.slider("Rerouting Interval (hops)", 1, 10, 4)

    st.divider()
    run_btn = st.button("Start Simulation", type="primary",
                        use_container_width=True)

# ── Page header ───────────────────────────────────────────────────────────────

st.title("Parallel Traffic Flow Simulation")

info_col, stat_col = st.columns([3, 1])
with info_col:
    st.markdown("""
This application models the city road network as a **directed graph** and simulates vehicle
movement with **SimPy**, comparing **Sequential** and **Parallel** execution strategies.

- **BPR congestion model** – dynamic travel times that increase with traffic density
- **Rush hour** – 70% of vehicles depart within a Gaussian-distributed peak window
- **2×2 sector partitioning** – true parallelism across 4 OS processes, no GIL
- **Barrier synchronization** – sectors meet via `mp.Barrier` every `SYNC_INTERVAL` minutes
    """)
with stat_col:
    st.info(
        "**Default network**\n\n"
        "35×35 grid\n\n"
        "~4,760 directed edges\n\n"
        "1,225 intersections\n\n"
        "4 sectors (~3% crossings)"
    )

st.divider()

# ── Simulation run ────────────────────────────────────────────────────────────

if run_btn:
    overrides = dict(
        NUM_VEHICLES       = int(num_vehicles),
        GRID_SIZE          = int(grid_size),
        SIM_DURATION       = int(sim_dur),
        RUSH_HOUR_START    = int(rush_start),
        RUSH_HOUR_END      = int(rush_end),
        RUSH_HOUR_FRACTION = float(rush_frac),
        NUM_SECTORS_X      = int(sectors_x),
        NUM_SECTORS_Y      = int(sectors_y),
        SYNC_INTERVAL      = int(sync_int),
        REROUTE_INTERVAL   = int(reroute_int),
    )

    status_box = st.empty()

    with _patched_config(**overrides) as cfg:
        # Re-import visualization module so it picks up new config values
        import src.network       as _net_mod
        import src.sector        as _sec_mod
        import src.visualizations as _viz_mod
        importlib.reload(_net_mod)
        importlib.reload(_sec_mod)
        importlib.reload(_viz_mod)

        from src.network        import CityNetwork
        from src.sector         import SectorPartitioner
        from src.sequential     import SequentialSimulation
        from src.parallel       import ParallelSimulation
        from src.visualizations import (
            plot_heatmap, plot_congestion_timeline,
            plot_sector_workload, plot_wait_distribution,
            plot_summary_table, plot_partition_analysis,
        )

        os.makedirs(cfg.PLOTS_DIR, exist_ok=True)
        os.makedirs(cfg.DATA_DIR,  exist_ok=True)

        # 1. Network
        with status_box.status("Building road network…", expanded=True) as s:
            net = CityNetwork(grid_size=cfg.GRID_SIZE, seed=cfg.SEED)
            partitioner = SectorPartitioner(
                net, num_x=cfg.NUM_SECTORS_X, num_y=cfg.NUM_SECTORS_Y
            )
            report = partitioner.partition_report()

            pconfigs = []
            for nx_s, ny_s in [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3)]:
                if nx_s == 1 and ny_s == 1:
                    cross, label = 0, "No split\n(sequential)"
                else:
                    p = SectorPartitioner(net, num_x=nx_s, num_y=ny_s)
                    cross = p.cross_sector_edges()
                    chosen = nx_s == cfg.NUM_SECTORS_X and ny_s == cfg.NUM_SECTORS_Y
                    label = f"{nx_s}×{ny_s} Grid" + ("\n(chosen)" if chosen else "")
                pconfigs.append((label, nx_s, ny_s, cross))
            plot_partition_analysis(pconfigs)
            s.update(label=f"Network ready — {net.num_nodes} nodes, {net.num_edges} edges")

        # 2. Sequential
        with status_box.status("Running sequential simulation…", expanded=True) as s:
            seq_sim = SequentialSimulation(net, num_vehicles=int(num_vehicles))
            seq_m   = seq_sim.run()
            plot_heatmap(
                seq_m["node_visits"], cfg.GRID_SIZE,
                title="Traffic Density – Sequential",
                filename="heatmap_sequential.png",
                sector_partitioner=partitioner,
            )
            s.update(label=f"Sequential completed — {seq_m['wall_time']:.3f} s")

        # 3. Parallel
        par_m = None
        if run_parallel:
            with status_box.status("Running parallel simulation…", expanded=True) as s:
                par_sim = ParallelSimulation(
                    net, partitioner,
                    seq_m["vehicle_specs"],
                    seq_m["light_offsets"],
                )
                par_m = par_sim.run()
                plot_heatmap(
                    par_m["node_visits"], cfg.GRID_SIZE,
                    title="Traffic Density – Parallel",
                    filename="heatmap_parallel.png",
                    sector_partitioner=partitioner,
                )
                sp = seq_m["wall_time"] / par_m["wall_time"]
                s.update(
                    label=f"Parallel completed — {par_m['wall_time']:.3f} s"
                          f"  ({sp:.2f}× speedup)"
                )

        # 4. Comparison plots
        with status_box.status("Generating comparison plots…") as s:
            plot_congestion_timeline(
                par_m["queue_snapshots"] if par_m else [],
                seq_snapshots=seq_m["queue_snapshots"],
            )
            if par_m:
                plot_sector_workload(
                    par_m["vehicles_per_sector"],
                    report["nodes_per_sector"],
                )
                plot_wait_distribution(seq_m["wait_times"], par_m["wait_times"])
                plot_summary_table(seq_m, par_m)
            s.update(label="All plots ready")

    status_box.empty()

    # ── Metric cards ──────────────────────────────────────────────────────────

    st.success("Simulation completed successfully.")

    if par_m:
        speedup      = seq_m["wall_time"] / par_m["wall_time"]
        avg_wait_seq = float(np.mean(seq_m["wait_times"])) if seq_m["wait_times"] else 0.0
        avg_wait_par = float(np.mean(par_m["wait_times"])) if par_m["wait_times"] else 0.0
        avg_trvl_seq = float(np.mean(seq_m["travel_times"])) if seq_m["travel_times"] else 0.0
        avg_trvl_par = float(np.mean(par_m["travel_times"])) if par_m["travel_times"] else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sequential Time",      f"{seq_m['wall_time']:.3f} s")
        c2.metric("Parallel Time",        f"{par_m['wall_time']:.3f} s",
                  f"−{seq_m['wall_time'] - par_m['wall_time']:.3f} s")
        c3.metric("Speedup",              f"{speedup:.2f}×")
        c4.metric("Completed Vehicles",   str(par_m["completed"]))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Avg. Wait (Sequential)",  f"{avg_wait_seq:.2f} min")
        c6.metric("Avg. Wait (Parallel)",    f"{avg_wait_par:.2f} min")
        c7.metric("Avg. Travel (Sequential)", f"{avg_trvl_seq:.2f} min")
        c8.metric("Avg. Travel (Parallel)",   f"{avg_trvl_par:.2f} min")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Sequential Time",    f"{seq_m['wall_time']:.3f} s")
        c2.metric("Completed Vehicles", str(seq_m["completed"]))
        c3.metric("Avg. Wait",
                  f"{np.mean(seq_m['wait_times']):.2f} min"
                  if seq_m["wait_times"] else "—")

    st.divider()
    _show_plots(par_m is not None)

# ── No run yet: show existing plots ──────────────────────────────────────────

else:
    has_seq = (Path("output/plots") / "heatmap_sequential.png").exists()
    has_par = (Path("output/plots") / "heatmap_parallel.png").exists()

    if has_seq:
        st.markdown("### Last Simulation Results")
        st.caption("You can re-run with new parameters from the left panel.")
        _show_plots(has_par)
    else:
        st.info(
            "No simulation has been run yet.  \n"
            "Set your parameters in the left panel and press **Start Simulation**."
        )
