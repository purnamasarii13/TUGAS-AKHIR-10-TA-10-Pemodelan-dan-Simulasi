import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =============================
# Model: Van der Pol (stiff)
# =============================
def vanderpol(t, y, mu: float):
    y1, y2 = y
    dy1 = y2
    dy2 = mu * (1.0 - y1**2) * y2 - y1
    return np.array([dy1, dy2], dtype=float)

def jac_vdp(y, mu: float):
    y1, y2 = y
    return np.array([
        [0.0, 1.0],
        [-2.0 * mu * y1 * y2 - 1.0, mu * (1.0 - y1**2)]
    ], dtype=float)

# =============================
# Metode eksplisit manual
# =============================
def euler_explicit(f, t0, t1, y0, h, args=()):
    n_steps = int(np.ceil((t1 - t0) / h))
    t = float(t0)
    y = np.array(y0, dtype=float)

    ts = [t]
    ys = [y.copy()]
    status = "Berhasil"

    for _ in range(n_steps):
        y = y + h * f(t, y, *args)
        t = t + h
        ts.append(t)
        ys.append(y.copy())

        if np.any(~np.isfinite(y)):
            status = "Gagal (NaN/Inf)"
            break
        if np.linalg.norm(y) > 1e6:
            status = "Gagal (Divergen/Meledak)"
            break

    return np.array(ts), np.array(ys), status

def rk4_manual(f, t0, t1, y0, h, args=()):
    n_steps = int(np.ceil((t1 - t0) / h))
    t = float(t0)
    y = np.array(y0, dtype=float)

    ts = [t]
    ys = [y.copy()]
    status = "Berhasil"

    for _ in range(n_steps):
        k1 = f(t, y, *args)
        k2 = f(t + 0.5*h, y + 0.5*h*k1, *args)
        k3 = f(t + 0.5*h, y + 0.5*h*k2, *args)
        k4 = f(t + h,     y + h*k3,     *args)
        y = y + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        t = t + h

        ts.append(t)
        ys.append(y.copy())

        if np.any(~np.isfinite(y)):
            status = "Gagal (NaN/Inf)"
            break
        if np.linalg.norm(y) > 1e6:
            status = "Gagal (Divergen/Meledak)"
            break

    return np.array(ts), np.array(ys), status

# =============================
# solve_ivp wrapper (toleransi + t_eval + batas RK45)
# =============================
def run_ivp(mu, y0, t0, t1, method, rtol=1e-6, atol=1e-9, t_eval=None):
    kwargs = dict(args=(mu,), method=method, rtol=rtol, atol=atol)
    if t_eval is not None:
        kwargs["t_eval"] = t_eval

    # RK45 pada stiff cenderung lambat -> batasi max_step agar tidak terasa "hang"
    if method == "RK45":
        # batas wajar (lebih kecil = lebih stabil tapi bisa makin lama)
        kwargs["max_step"] = max((t1 - t0) / 300.0, 1e-3)

    start = time.time()
    sol = solve_ivp(vanderpol, (t0, t1), y0, **kwargs)
    elapsed = time.time() - start
    return sol, elapsed

# =============================
# Cache ringan agar responsif
# =============================
@st.cache_data(show_spinner=False)
def cached_explicit(mu, y0_tuple, t0, t_short, h):
    y0 = np.array(y0_tuple, dtype=float)
    ts_eu, ys_eu, st_eu = euler_explicit(vanderpol, t0, t_short, y0, h, args=(mu,))
    ts_rk, ys_rk, st_rk = rk4_manual(vanderpol, t0, t_short, y0, h, args=(mu,))
    return ts_eu, ys_eu, st_eu, ts_rk, ys_rk, st_rk

@st.cache_data(show_spinner=False)
def cached_solvers(mu, y0_tuple, t0, t1, methods, rtol, atol, n_plot):
    y0 = np.array(y0_tuple, dtype=float)
    t_eval = np.linspace(t0, t1, int(n_plot))

    sols = {}
    rows = []
    for m in methods:
        sol, elapsed = run_ivp(mu, y0, t0, t1, m, rtol=rtol, atol=atol, t_eval=t_eval)
        sols[m] = sol
        rows.append({
            "Metode": m,
            "Waktu (detik)": elapsed,
            "nfev": sol.nfev,
            "Berhasil": bool(sol.success),
            "Status (Berhasil/Gagal)": "Berhasil" if sol.success else "Gagal",
            "Status message": sol.message,
            "Titik output": len(sol.t) if sol.t is not None else 0,
        })

    perf = pd.DataFrame(rows).sort_values(["Berhasil", "Waktu (detik)"], ascending=[False, True])
    return sols, perf

# =============================
# Streamlit UI
# =============================
st.set_page_config(page_title="TA-10 Stiff ODE Solver Demo", layout="wide")
st.title("Simulasi Sistem Kaku (Stiff ODEs) & Analisis Kestabilan Numerik")
st.caption("Van der Pol (μ besar → stiff). Fokus: eksplisit (Euler/RK4) vs solver stiff (Radau/BDF/LSODA), bandingkan nfev & waktu.")

with st.sidebar:
    st.header("Mode")
    mode = st.radio("Pilih mode", ["Cepat (Deploy)", "Laporan (lebih lama)"], index=0)

    st.header("Parameter Sistem")
    mu = st.number_input("μ (stiff jika besar)", min_value=1.0, value=1000.0, step=1.0)
    y1_0 = st.number_input("Kondisi awal y1", value=2.0)
    y2_0 = st.number_input("Kondisi awal y2", value=0.0)
    y0 = np.array([float(y1_0), float(y2_0)], dtype=float)

    st.header("Waktu Simulasi")
    t0 = st.number_input("t0", value=0.0)

    if mode == "Cepat (Deploy)":
        t1_default = 500.0
    else:
        t1_default = 3000.0

    t1 = st.number_input("t1 (durasi solve_ivp)", min_value=1.0, value=float(t1_default), step=10.0)
    t_short = st.number_input("t_end demo eksplisit (pendek)", min_value=1.0, value=50.0, step=1.0)

    st.header("Step size eksplisit (demo)")
    h_demo = st.select_slider("h (Euler/RK4 manual)", options=[0.1, 0.05, 0.01, 0.005], value=0.01)
    st.caption("TA menyarankan h=0.01. Untuk melihat gagal, coba 0.05 atau 0.1.")

    st.header("Solver SciPy")
    use_rk45 = st.checkbox("RK45 (eksplisit adaptif)", value=(mode == "Cepat (Deploy)" and mu < 200))
    use_radau = st.checkbox("Radau (stiff solver)", value=True)
    use_bdf = st.checkbox("BDF (stiff solver)", value=True)
    use_lsoda = st.checkbox("LSODA (opsional)", value=True)

    st.header("Plot output")
    n_plot = st.slider("Jumlah titik plot (t_eval)", 300, 6000, 1500, step=100)

    st.header("Toleransi (fair comparison)")
    rtol = st.number_input("rtol", value=1e-6, format="%.1e")
    atol = st.number_input("atol", value=1e-9, format="%.1e")

run = st.button("▶️ Jalankan Simulasi")

# ---- Jacobian info (indikasi stiffness)
st.subheader("Indikasi Kekakuan (Jacobian & Eigenvalue di kondisi awal)")
J0 = jac_vdp(y0, float(mu))
eig = np.linalg.eigvals(J0)
re = np.abs(np.real(eig))
ratio = (np.max(re) / (np.min(re) + 1e-12)) if len(re) > 1 else np.nan

colA, colB = st.columns(2)
with colA:
    st.write("Jacobian J(y0):")
    st.dataframe(pd.DataFrame(J0))
with colB:
    st.write("Eigenvalue(J0):")
    st.code(str(eig))
    st.write(f"Rasio skala waktu (heuristik): **{ratio:.4g}**")

if mu >= 200 and use_rk45:
    st.warning("RK45 bisa sangat lambat untuk μ besar (stiff). Jika lama, matikan RK45 atau kecilkan t1 (Mode Cepat).")

if not run:
    st.info("Atur parameter di sidebar, lalu klik **Jalankan Simulasi**.")
    st.stop()

# =============================
# 1) Demo eksplisit: Euler & RK4 manual
# =============================
st.subheader("1) Eksperimen Metode Eksplisit (Euler & RK4 Manual)")
ts_eu, ys_eu, st_eu, ts_rk, ys_rk, st_rk = cached_explicit(
    float(mu),
    (float(y0[0]), float(y0[1])),
    float(t0),
    float(t_short),
    float(h_demo),
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(f"**Euler Eksplisit** — status: `{st_eu}` (h={h_demo})")
    fig, ax = plt.subplots()
    ax.plot(ts_eu, ys_eu[:, 0], label="y1 (Euler)")
    ax.set_xlabel("t")
    ax.set_ylabel("y1")
    ax.legend()
    st.pyplot(fig, clear_figure=True)

with c2:
    st.markdown(f"**RK4 Manual** — status: `{st_rk}` (h={h_demo})")
    fig, ax = plt.subplots()
    ax.plot(ts_rk, ys_rk[:, 0], label="y1 (RK4)")
    ax.set_xlabel("t")
    ax.set_ylabel("y1")
    ax.legend()
    st.pyplot(fig, clear_figure=True)

st.caption("Jika belum tampak gagal pada h=0.01, coba h=0.05 atau 0.1 untuk melihat instabilitas numerik pada sistem stiff.")

# =============================
# 2) solve_ivp: RK45 vs Radau/BDF/LSODA
# =============================
st.subheader("2) Solusi dengan `solve_ivp` (RK45 vs Radau/BDF/LSODA)")

methods = []
if use_rk45:  methods.append("RK45")
if use_radau: methods.append("Radau")
if use_bdf:   methods.append("BDF")
if use_lsoda: methods.append("LSODA")

if not methods:
    st.warning("Pilih minimal 1 solver di sidebar.")
    st.stop()

with st.spinner("Menjalankan solver SciPy..."):
    sols, perf = cached_solvers(
        float(mu),
        (float(y0[0]), float(y0[1])),
        float(t0),
        float(t1),
        tuple(methods),
        float(rtol),
        float(atol),
        int(n_plot),
    )

st.markdown("### Tabel Kinerja Solver")
st.dataframe(perf, use_container_width=True)

# Plot time-domain y1 (hanya solver sukses)
st.markdown("### Plot Time Domain (y1)")
fig, ax = plt.subplots()

plotted = False
for name, sol in sols.items():
    if sol.success and sol.t is not None and len(sol.t) > 1:
        ax.plot(sol.t, sol.y[0], label=name)
        plotted = True
    else:
        st.warning(f"{name} tidak sukses / output kurang: {sol.message}")

if plotted:
    ax.set_xlabel("t")
    ax.set_ylabel("y1")
    ax.legend()
    st.pyplot(fig, clear_figure=True)
else:
    st.error("Tidak ada solver yang sukses menghasilkan output untuk diplot. Coba kecilkan t1 atau naikkan toleransi (rtol/atol).")
    st.stop()

# Phase plane: pilih solver stiff yang sukses
preferred_order = ["Radau", "BDF", "LSODA", "RK45"]
preferred = next((m for m in preferred_order if m in sols and sols[m].success), None)

if preferred is None:
    preferred = next(iter(sols.keys()))

solp = sols[preferred]
st.markdown(f"### Phase Plane (y1 vs y2) — {preferred}")
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(solp.y[0], solp.y[1])
ax.set_xlabel("y1")
ax.set_ylabel("y2")
st.pyplot(fig, clear_figure=True)

# Download perf
csv_bytes = perf.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download tabel kinerja (CSV)",
    data=csv_bytes,
    file_name="perf_solver_ta10.csv",
    mime="text/csv"
)

st.success("Selesai. Ambil screenshot plot Euler/RK4 yang gagal + tabel kinerja untuk laporan TA-10.")
