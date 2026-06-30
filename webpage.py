
import streamlit as st
import numpy as np
import joblib
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    layout="wide",
    page_title="OrbitAI — 3-Body Predictor",
    page_icon="🪐",
    initial_sidebar_state="expanded",
)

# =============================================================================
# LOAD MODELS
# =============================================================================
@st.cache_resource
def load_model():
    try:
        model    = joblib.load("model.pkl")
        accuracy = joblib.load("accuracy.pkl")
        return model, accuracy
    except Exception:
        return None, None

model, accuracy = load_model()

# =============================================================================
# LIGHT THEME DESIGN SYSTEM
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: #f4f6fb !important;
    color: #1a1f2e !important;
    font-family: 'Inter', sans-serif !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e2e8f0 !important;
}
section[data-testid="stSidebar"] * {
    color: #374151 !important;
    font-family: 'Inter', sans-serif !important;
}
section[data-testid="stSidebar"] .stNumberInput input {
    background: #f8fafc !important;
    border: 1.5px solid #e2e8f0 !important;
    color: #1a1f2e !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
}
section[data-testid="stSidebar"] .stNumberInput input:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important;
}

/* Main area */
.block-container { padding: 1.5rem 2.5rem 4rem 2.5rem !important; max-width: 1400px !important; }

/* ── Hero ─────────────────────────────────────────────────────────── */
.hero-wrap {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #1e40af 100%);
    border-radius: 18px;
    padding: 2.8rem 3.2rem 2.4rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}
.hero-wrap::after {
    content: '⬤';
    position: absolute;
    right: 3rem; top: 50%;
    transform: translateY(-50%);
    font-size: 180px;
    color: rgba(255,255,255,0.04);
    line-height: 1;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 3px;
    color: #a5b4fc;
    text-transform: uppercase;
    margin-bottom: 10px;
}
.hero-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.1;
    margin-bottom: 10px;
    letter-spacing: -1.5px;
}
.hero-title em { color: #818cf8; font-style: normal; }
.hero-sub {
    font-size: 15px;
    color: #c7d2fe;
    max-width: 580px;
    line-height: 1.6;
}

/* ── Metric strip ─────────────────────────────────────────────────── */
.mstrip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 22px;
}
.mcard {
    background: #ffffff;
    border: 1.5px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px 20px 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.mlabel {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 8px;
}
.mval {
    font-size: 28px;
    font-weight: 700;
    line-height: 1;
    color: #1e293b;
}
.mval.stable    { color: #16a34a; }
.mval.escape    { color: #ea580c; }
.mval.collision { color: #dc2626; }
.mval.agree     { color: #16a34a; }
.mval.disagree  { color: #dc2626; }
.msub {
    font-size: 12px;
    color: #94a3b8;
    margin-top: 5px;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Outcome banner ───────────────────────────────────────────────── */
.outcome-banner {
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    display: flex;
    align-items: flex-start;
    gap: 16px;
}
.outcome-banner.stable    { background: #f0fdf4; border: 2px solid #86efac; }
.outcome-banner.escape    { background: #fff7ed; border: 2px solid #fdba74; }
.outcome-banner.collision { background: #fef2f2; border: 2px solid #fca5a5; }
.outcome-icon { font-size: 32px; line-height: 1; }
.outcome-title {
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 4px;
}
.stable    .outcome-title { color: #15803d; }
.escape    .outcome-title { color: #c2410c; }
.collision .outcome-title { color: #b91c1c; }
.outcome-desc { font-size: 14px; color: #475569; line-height: 1.6; }

/* ── Info cards ───────────────────────────────────────────────────── */
.icard {
    background: #ffffff;
    border: 1.5px solid #e2e8f0;
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.icard h3 {
    font-size: 15px;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.icard p, .icard li {
    font-size: 14px;
    color: #475569;
    line-height: 1.7;
    margin-bottom: 4px;
}
.icard strong { color: #1e293b; }

/* ── Probability bars ─────────────────────────────────────────────── */
.probrow {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 8px 0;
}
.problabel { width: 90px; font-size: 13px; font-weight: 600; color: #374151; }
.probtrack { flex: 1; height: 10px; background: #f1f5f9; border-radius: 99px; overflow: hidden; }
.probfill  { height: 100%; border-radius: 99px; }
.probval   { width: 50px; text-align: right; font-size: 13px; font-weight: 600;
             font-family: 'JetBrains Mono', monospace; color: #374151; }

/* ── Tabs ─────────────────────────────────────────────────────────── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 2px solid #e2e8f0 !important;
    gap: 0;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent !important;
    color: #64748b !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    border: none !important;
    padding: 10px 22px !important;
    border-radius: 0 !important;
}
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
    color: #6366f1 !important;
    border-bottom: 2px solid #6366f1 !important;
    font-weight: 700 !important;
}
[data-testid="stTabs"] [data-baseweb="tab-panel"] {
    background: transparent !important;
    padding: 20px 0 0 !important;
}

/* ── Run button ───────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #4f46e5) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    padding: 0.65rem 1.5rem !important;
    width: 100% !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.35) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #818cf8, #6366f1) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.45) !important;
}

hr { border-color: #e2e8f0 !important; margin: 20px 0 !important; }

/* Sidebar section headers */
.sb-section {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #6366f1 !important;
    margin: 18px 0 8px;
}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# HERO
# =============================================================================
st.markdown("""
<div class="hero-wrap">
    <div class="hero-eyebrow">NUST AI Nexus Accelerator · Physics × Machine Learning</div>
    <div class="hero-title">OrbitAI — <em>Predicting</em><br>Gravitational Chaos</div>
    <div class="hero-sub">
        Three massive bodies. Mutual gravity. No closed-form solution exists.
        We built an ML model that predicts the outcome <strong style="color:#fff">300× faster</strong> than running the physics.
    </div>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("## 🪐 OrbitAI")
    st.markdown('<p style="font-size:13px;color:#94a3b8;margin-bottom:4px;">Configure your gravitational system</p>', unsafe_allow_html=True)

    st.markdown('<div class="sb-section">Body Masses</div>', unsafe_allow_html=True)
    m1 = st.number_input("Mass 1", 500, 5000, 1000, step=100)
    m2 = st.number_input("Mass 2", 500, 5000, 1200, step=100)
    m3 = st.number_input("Mass 3", 500, 5000, 1500, step=100)

    st.markdown('<div class="sb-section">Initial Positions</div>', unsafe_allow_html=True)
    c1s, c2s, c3s = st.columns(3)
    with c1s:
        st.caption("Body 1")
        x1 = st.number_input("x₁", -100, 100, -50, key="x1")
        y1 = st.number_input("y₁", -100, 100, 0,   key="y1")
    with c2s:
        st.caption("Body 2")
        x2 = st.number_input("x₂", -100, 100, 50,  key="x2")
        y2 = st.number_input("y₂", -100, 100, 30,  key="y2")
    with c3s:
        st.caption("Body 3")
        x3 = st.number_input("x₃", -100, 100, 0,   key="x3")
        y3 = st.number_input("y₃", -100, 100, -40, key="y3")

    st.markdown('<div class="sb-section">Initial Velocities</div>', unsafe_allow_html=True)
    c1v, c2v, c3v = st.columns(3)
    with c1v:
        st.caption("Body 1")
        vx1 = st.number_input("vx₁", -20, 20, 2,  key="vx1")
        vy1 = st.number_input("vy₁", -20, 20, 1,  key="vy1")
    with c2v:
        st.caption("Body 2")
        vx2 = st.number_input("vx₂", -20, 20, -2, key="vx2")
        vy2 = st.number_input("vy₂", -20, 20, 3,  key="vy2")
    with c3v:
        st.caption("Body 3")
        vx3 = st.number_input("vx₃", -20, 20, 1,  key="vx3")
        vy3 = st.number_input("vy₃", -20, 20, -2, key="vy3")

    st.markdown("---")
    dt    = st.slider("Time step (dt)", 0.01, 0.10, 0.03, 0.005)
    steps = st.slider("Simulation steps", 500, 5000, 2500, 250)
    st.markdown("")
    run = st.button("▶  Run Simulation")


# =============================================================================
# HELPERS
# =============================================================================
def build_features():
    p1 = np.array([x1, y1]); p2 = np.array([x2, y2]); p3 = np.array([x3, y3])
    v1 = np.array([vx1, vy1]); v2 = np.array([vx2, vy2]); v3 = np.array([vx3, vy3])
    d12 = np.linalg.norm(p2 - p1)
    d13 = np.linalg.norm(p3 - p1)
    d23 = np.linalg.norm(p3 - p2)
    ke  = 0.5*(m1*np.dot(v1,v1) + m2*np.dot(v2,v2) + m3*np.dot(v3,v3))
    return np.array([m1,m2,m3,x1,y1,x2,y2,x3,y3,
                     vx1,vy1,vx2,vy2,vx3,vy3,d12,d13,d23,ke]).reshape(1,-1)


def run_physics(masses, positions, velocities, dt=0.03, steps=2500):
    G = 1.0
    m1_, m2_, m3_ = masses
    p1, p2, p3 = [np.array(p, float) for p in positions]
    v1, v2, v3 = [np.array(vel, float) for vel in velocities]
    traj1, traj2, traj3 = [], [], []
    start = time.time()
    for _ in range(steps):
        r12=p2-p1; r13=p3-p1; r23=p3-p2
        d12=np.linalg.norm(r12)+1e-6
        d13=np.linalg.norm(r13)+1e-6
        d23=np.linalg.norm(r23)+1e-6
        if d12<2 or d13<2 or d23<2:
            return "collision", np.array(traj1), np.array(traj2), np.array(traj3), time.time()-start
        a1=G*(m2_*r12/d12**3 + m3_*r13/d13**3)
        a2=G*(m1_*(-r12)/d12**3 + m3_*r23/d23**3)
        a3=G*(m1_*(-r13)/d13**3 + m2_*(-r23)/d23**3)
        v1+=a1*dt; v2+=a2*dt; v3+=a3*dt
        p1+=v1*dt; p2+=v2*dt; p3+=v3*dt
        traj1.append(p1.copy()); traj2.append(p2.copy()); traj3.append(p3.copy())
        if np.linalg.norm(p1)>500 or np.linalg.norm(p2)>500 or np.linalg.norm(p3)>500:
            return "escape", np.array(traj1), np.array(traj2), np.array(traj3), time.time()-start
    return "stable", np.array(traj1), np.array(traj2), np.array(traj3), time.time()-start


def make_trajectory_plot(t1, t2, t3):
    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#ffffff")
    ax.set_facecolor("#f8faff")

    COLORS = ["#6366f1", "#f97316", "#10b981"]
    LABELS = ["Body 1", "Body 2", "Body 3"]
    trajs  = [t1, t2, t3]

    for traj, col, lbl in zip(trajs, COLORS, LABELS):
        n = len(traj)
        if n < 2:
            continue
        # Fade-in trail
        for i in range(0, n-1, max(1, n//400)):
            alpha = 0.08 + 0.92 * (i / n)
            ax.plot(traj[i:i+2, 0], traj[i:i+2, 1],
                    color=col, alpha=alpha, linewidth=1.6)
        # Start marker
        ax.scatter(traj[0,0], traj[0,1], color=col, s=80,
                   marker="D", zorder=6, edgecolors="white", linewidths=1.0)
        # End marker with glow
        ax.scatter(traj[-1,0], traj[-1,1], color=col, s=300,
                   alpha=0.18, zorder=4)
        ax.scatter(traj[-1,0], traj[-1,1], color=col, s=100,
                   zorder=5, edgecolors="white", linewidths=1.2, label=lbl)

    patches = [mpatches.Patch(color=c, label=l) for c,l in zip(COLORS, LABELS)]
    leg = ax.legend(handles=patches, loc="upper right", frameon=True,
                    facecolor="white", edgecolor="#e2e8f0",
                    labelcolor="#1e293b", fontsize=12, framealpha=1)

    ax.set_xlabel("x position", color="#64748b", fontsize=12, labelpad=8)
    ax.set_ylabel("y position", color="#64748b", fontsize=12, labelpad=8)
    ax.tick_params(colors="#94a3b8", labelsize=10)
    for spine in ax.spines.values():
        spine.set_edgecolor("#e2e8f0")
    ax.grid(True, color="#e2e8f0", linewidth=0.8, alpha=0.9)
    ax.set_title("Gravitational Trajectory", color="#1e293b",
                 fontsize=16, pad=14, fontweight="700")

    # Annotate start/end
    ax.annotate("▸ start", xy=(t1[0,0], t1[0,1]), fontsize=8,
                color="#6366f1", xytext=(8, 4), textcoords="offset points")

    fig.tight_layout(pad=1.5)
    return fig


def make_speed_plot(t1, t2, t3, dt_val):
    fig, ax = plt.subplots(figsize=(12, 4), facecolor="#ffffff")
    ax.set_facecolor("#f8faff")
    COLORS = ["#6366f1", "#f97316", "#10b981"]
    for traj, col, lbl in zip([t1,t2,t3], COLORS, ["Body 1","Body 2","Body 3"]):
        if len(traj) < 2:
            continue
        speeds = np.linalg.norm(np.diff(traj, axis=0), axis=1) / dt_val
        ax.plot(speeds, color=col, linewidth=1.8, alpha=0.9, label=lbl)
    ax.set_xlabel("Simulation step", color="#64748b", fontsize=11, labelpad=6)
    ax.set_ylabel("Speed", color="#64748b", fontsize=11, labelpad=6)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    for spine in ax.spines.values(): spine.set_edgecolor("#e2e8f0")
    ax.grid(True, color="#e2e8f0", linewidth=0.7)
    ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0",
              labelcolor="#1e293b", fontsize=10)
    ax.set_title("Speed of Each Body Over Time", color="#1e293b",
                 fontsize=13, pad=10, fontweight="600")
    fig.tight_layout(pad=1.2)
    return fig


# =============================================================================
# DEFAULT STATE (before Run)
# =============================================================================
if not run:
    st.markdown("""
    <div style="text-align:center; padding:80px 20px 40px;">
        <div style="font-size:48px; margin-bottom:16px;">🪐</div>
        <div style="font-size:20px; font-weight:700; color:#1e293b; margin-bottom:10px;">
            Configure your system, then hit Run
        </div>
        <div style="font-size:14px; color:#94a3b8; max-width:440px; margin:0 auto; line-height:1.7;">
            Set masses, positions and velocities in the sidebar.
            The physics engine will simulate the trajectories, and the ML model
            will predict the outcome — instantly.
        </div>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# RUN RESULTS
# =============================================================================
if run:
    with st.spinner("Simulating gravitational dynamics…"):
        X = build_features()
        phys_state, t1_, t2_, t3_, t_phys = run_physics(
            [m1,m2,m3], [(x1,y1),(x2,y2),(x3,y3)], [(vx1,vy1),(vx2,vy2),(vx3,vy3)], dt, steps
        )

    if model is not None:
        t_ml_start = time.time()
        ml_pred  = model.predict(X)[0]
        ml_time  = time.time() - t_ml_start
        conf     = float(np.max(model.predict_proba(X))) if hasattr(model,"predict_proba") else None
        probas   = model.predict_proba(X)[0] if hasattr(model,"predict_proba") else None
        classes  = model.classes_ if hasattr(model,"classes_") else ["stable","escape","collision"]
        acc_pct  = f"{accuracy*100:.1f}%" if accuracy else "N/A"
    else:
        ml_pred="N/A"; ml_time=0; conf=None; probas=None
        classes=["stable","escape","collision"]; acc_pct="N/A"

    agree   = (str(ml_pred) == phys_state)
    sc      = phys_state.lower()
    speedup = int(t_phys / max(ml_time, 1e-9))

    # ── Metric strip ────────────────────────────────────────────────
    st.markdown(f"""
    <div class="mstrip">
        <div class="mcard">
            <div class="mlabel">Physics Outcome</div>
            <div class="mval {sc}">{phys_state.upper()}</div>
            <div class="msub">ground truth</div>
        </div>
        <div class="mcard">
            <div class="mlabel">ML Prediction</div>
            <div class="mval {sc}">{str(ml_pred).upper()}</div>
            <div class="msub">confidence: {f"{conf:.0%}" if conf else "N/A"}</div>
        </div>
        <div class="mcard">
            <div class="mlabel">Agreement</div>
            <div class="mval {'agree' if agree else 'disagree'}">{"✓ Match" if agree else "✗ Differ"}</div>
            <div class="msub">model acc: {acc_pct}</div>
        </div>
        <div class="mcard">
            <div class="mlabel">Speed Advantage</div>
            <div class="mval">{speedup:,}×</div>
            <div class="msub">ML vs physics sim</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tabs ─────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "🪐  Trajectory",
        "📊  Results & Analysis",
        "🤖  ML Breakdown",
    ])

    # ── TAB 1: Trajectory ────────────────────────────────────────────
    with tab1:
        # Outcome banner above the big graph
        icons     = {"stable":"🟢", "escape":"🟡", "collision":"🔴"}
        headlines = {
            "stable":    "Stable System — all three bodies remain gravitationally bound.",
            "escape":    "Escape — a body gained enough energy to break free of the system.",
            "collision": "Collision — two bodies came within the collision threshold.",
        }
        details = {
            "stable":    "The bodies exchange energy in chaotic, looping orbits but none escapes. This is the rarest outcome — a delicate balance of gravitational forces.",
            "escape":    "One body slingshots away when it gains kinetic energy exceeding the gravitational binding energy of the remaining pair.",
            "collision": "The numerical distance between two bodies dropped below 2 AU, consistent with a physical impact.",
        }
        st.markdown(f"""
        <div class="outcome-banner {sc}">
            <div class="outcome-icon">{icons[sc]}</div>
            <div>
                <div class="outcome-title">{headlines[sc]}</div>
                <div class="outcome-desc">{details[sc]}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Full-width big trajectory plot
        st.pyplot(make_trajectory_plot(t1_, t2_, t3_), use_container_width=True)

        # Small initial conditions summary beneath
        st.markdown(f"""
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:14px;">
            <div class="icard" style="padding:14px 16px;">
                <h3 style="margin-bottom:6px;">🔵 Body 1</h3>
                <p>Position: ({x1}, {y1})</p>
                <p>Velocity: ({vx1}, {vy1})</p>
                <p>Mass: {m1}</p>
            </div>
            <div class="icard" style="padding:14px 16px;">
                <h3 style="margin-bottom:6px;">🟠 Body 2</h3>
                <p>Position: ({x2}, {y2})</p>
                <p>Velocity: ({vx2}, {vy2})</p>
                <p>Mass: {m2}</p>
            </div>
            <div class="icard" style="padding:14px 16px;">
                <h3 style="margin-bottom:6px;">🟢 Body 3</h3>
                <p>Position: ({x3}, {y3})</p>
                <p>Velocity: ({vx3}, {vy3})</p>
                <p>Mass: {m3}</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── TAB 2: Results & Analysis ────────────────────────────────────
    with tab2:
        col_a, col_b = st.columns([1, 1], gap="large")

        with col_a:
            st.pyplot(make_speed_plot(t1_, t2_, t3_, dt), use_container_width=True)

            st.markdown(f"""
            <div class="icard" style="margin-top:14px;">
                <h3>⚡ What the Speed Graph Tells You</h3>
                <p>Each spike in speed indicates a <strong>close gravitational encounter</strong>
                — when two bodies pass near each other, they exchange angular momentum and
                one accelerates sharply while the other slows down.</p>
                <p>In <strong>escape</strong> scenarios, you'll see one body's speed climb
                steadily and never return — it has broken free. In <strong>stable</strong>
                orbits, speeds oscillate rhythmically. <strong>Collisions</strong> show
                a sudden spike right before the simulation terminates.</p>
            </div>
            """, unsafe_allow_html=True)

        with col_b:
            # Physics timing
            st.markdown(f"""
            <div class="icard">
                <h3>🕐 Simulation Performance</h3>
                <p><strong>Physics runtime:</strong> {t_phys:.4f} seconds ({steps:,} steps)</p>
                <p><strong>ML inference:</strong> {ml_time*1000:.2f} ms</p>
                <p><strong>Speedup:</strong> {speedup:,}× faster</p>
                <p style="margin-top:10px;padding-top:10px;border-top:1px solid #e2e8f0;">
                This is why ML matters at scale. Screening a million star systems
                with physics alone would take <strong>~{int(1e6 * t_phys / 86400)} days</strong>.
                With OrbitAI: <strong>under 30 minutes</strong>.
                </p>
            </div>

            <div class="icard">
                <h3>🔍 Why This Outcome?</h3>
                {'<p>The system is <strong>gravitationally bound</strong>. Total kinetic energy is less than the binding potential energy — the bodies cannot escape each other and settle into chaotic but contained orbits.</p>' if phys_state=="stable" else ''}
                {'<p>The system is <strong>energetically unbound</strong>. One body absorbed enough kinetic energy from a close encounter to overcome the gravitational pull of the remaining pair and escaped to infinity.</p>' if phys_state=="escape" else ''}
                {'<p>Two bodies came within the <strong>collision threshold (2 AU)</strong>. In a real system this represents a merger or impact event. The simulation terminates because the physics changes fundamentally at that point.</p>' if phys_state=="collision" else ''}
                <p style="margin-top:8px;">
                The outcome is determined by the <strong>competition between kinetic energy and gravitational potential energy</strong>.
                Initial KE of this system: <code style="background:#f1f5f9;padding:2px 6px;border-radius:4px;">{build_features()[0,18]:.0f}</code>
                </p>
            </div>
            """, unsafe_allow_html=True)

    # ── TAB 3: ML Breakdown ──────────────────────────────────────────
    with tab3:
        col_c, col_d = st.columns([1, 1], gap="large")

        with col_c:
            agree_badge = (
                '<span style="background:#f0fdf4;color:#16a34a;border:1.5px solid #86efac;'
                'padding:3px 12px;border-radius:99px;font-size:13px;font-weight:700;">✓ Correct</span>'
            ) if agree else (
                '<span style="background:#fef2f2;color:#dc2626;border:1.5px solid #fca5a5;'
                'padding:3px 12px;border-radius:99px;font-size:13px;font-weight:700;">✗ Incorrect</span>'
            )

            st.markdown(f"""
            <div class="icard">
                <h3>🤖 Model Verdict &nbsp; {agree_badge}</h3>
                <p><strong>Physics said:</strong> {phys_state.upper()}</p>
                <p><strong>ML predicted:</strong> {str(ml_pred).upper()}</p>
                <p><strong>Confidence:</strong> {f"{conf:.1%}" if conf else "N/A"}</p>
                <p><strong>Model accuracy (test set):</strong> {acc_pct}</p>
                <p style="margin-top:10px;padding-top:10px;border-top:1px solid #e2e8f0;">
                {"The model correctly identified this system. The physics-informed features gave it enough signal to distinguish the outcome without running a full simulation." if agree else
                "The model disagreed with physics. This usually happens near chaotic boundaries — where two nearly identical configurations produce opposite outcomes. Notice the confidence score: low confidence is the model's own warning that it's uncertain."}
                </p>
            </div>
            """, unsafe_allow_html=True)

            if probas is not None:
                bar_colors = {"stable":"#16a34a","escape":"#ea580c","collision":"#dc2626"}
                st.markdown('<div class="icard"><h3>📊 Confidence per Outcome</h3>', unsafe_allow_html=True)
                for cls_name, prob in zip(classes, probas):
                    pct = prob * 100
                    col_hex = bar_colors.get(str(cls_name), "#6366f1")
                    st.markdown(f"""
                    <div class="probrow">
                        <div class="problabel">{str(cls_name).capitalize()}</div>
                        <div class="probtrack">
                            <div class="probfill" style="width:{pct:.1f}%;background:{col_hex};"></div>
                        </div>
                        <div class="probval">{pct:.1f}%</div>
                    </div>""", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

        with col_d:
            st.markdown("""
            <div class="icard">
                <h3>🧠 What the Model Learned</h3>
                <p>Trained on <strong>5,000 simulations</strong>, the model learned to read
                19 physics-derived features as signals:</p>
                <p>• <strong>Pairwise distances</strong> — bodies that start close are collision risks</p>
                <p>• <strong>Kinetic energy</strong> — high KE → likely escape</p>
                <p>• <strong>Mass ratios</strong> — a dominant mass stabilises the system</p>
                <p>• <strong>Velocity directions</strong> — opposing velocities increase collision risk</p>
                <p style="margin-top:10px;padding-top:10px;border-top:1px solid #e2e8f0;">
                These aren't arbitrary numbers — they encode the <em>physics intuition</em>
                of what makes a system stable, escapable, or colliding.
                </p>
            </div>

            <div class="icard">
                <h3>⚠️ When to Trust the Model</h3>
                <p>High confidence (>80%) → trust the prediction.<br>
                Low confidence (below 60%) → the system is near a chaotic boundary.
                Run the physics simulation to be sure.</p>
                <p style="margin-top:8px;">
                OrbitAI is a <strong>screening tool</strong>, not a replacement for physics.
                Use it to quickly filter large sets of configurations — then apply full
                simulation only to the uncertain cases.
                </p>
            </div>
            """, unsafe_allow_html=True)

# =============================================================================
# FOOTER
# =============================================================================
st.markdown("---")
st.markdown("""
<div style="display:flex;justify-content:space-between;align-items:center;
            padding:6px 0;font-size:12px;color:#94a3b8;font-family:'JetBrains Mono',monospace;">
    <span>OrbitAI · NUST AI Nexus Accelerator</span>
    <span>5,000 simulations · 19 features · 3-class classification</span>
</div>
""", unsafe_allow_html=True)
