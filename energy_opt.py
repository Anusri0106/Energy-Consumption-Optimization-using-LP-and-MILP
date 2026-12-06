import pulp
print(pulp.__version__)   # must print 2.9.0
"""Energy Consumption Optimization: LP / MILP with Solar, Wind, Grid, Battery (24 h)."""
import pulp, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = list(range(1, 25))                      # hours t = 1..24

# ---------------- Sample data ----------------
D = [55,50,48,47,50,60,75,90,95,90,85,82,80,78,80,85,95,110,115,108,95,80,68,60]       # demand D_t (kWh)
S_av = [0,0,0,0,0,2,10,25,40,52,60,65,65,60,50,38,22,8,1,0,0,0,0,0]                    # solar availability (kWh)
W_av = [30,34,38,40,36,30,25,20,15,12,10,10,12,15,18,22,26,30,34,38,40,38,35,32]       # wind availability (kWh)
price = [0.08]*6 + [0.14]*11 + [0.25]*4 + [0.14]*1 + [0.08]*2                          # grid price p_t ($/kWh)

BASE = dict(G_max=120, E_max=200, E_min=20, E_0=100, Pc_max=50, Pd_max=50,
            eta_c=0.95, eta_d=0.95, c_cyc=0.02)

def var_dict(name, idx, lo=None, hi=None, cat="Continuous"):
    """Create {index: LpVariable} (works across PuLP versions)."""
    return {i: pulp.LpVariable(f"{name}_{i}", lowBound=lo, upBound=hi, cat=cat) for i in idx}

def solve(D=D, S_av=S_av, W_av=W_av, price=price, integer=True, **kw):
    P = {**BASE, **kw}
    m = pulp.LpProblem("EnergyCost", pulp.LpMinimize)
    s = var_dict("s", T, 0)                      # solar used (kWh)
    w = var_dict("w", T, 0)                      # wind used (kWh)
    g = var_dict("g", T, 0, P["G_max"])          # grid import (kWh)
    c = var_dict("c", T, 0, P["Pc_max"])         # battery charge (kWh)
    d = var_dict("d", T, 0, P["Pd_max"])         # battery discharge (kWh)
    E = var_dict("E", range(0, 25), P["E_min"], P["E_max"])  # SOC (kWh), E[0] = start
    u = var_dict("u", T, 0, 1, "Integer" if integer else "Continuous")

    # Objective: grid cost + battery cycling cost
    m += pulp.lpSum(price[t-1]*g[t] + P["c_cyc"]*(c[t] + d[t]) for t in T)

    m += E[0] == P["E_0"]
    m += E[24] >= P["E_0"]                                    # terminal SOC
    for t in T:
        m += s[t] + w[t] + g[t] + d[t] - c[t] == D[t-1], f"balance_{t}"
        m += s[t] <= S_av[t-1], f"solar_{t}"
        m += w[t] <= W_av[t-1], f"wind_{t}"
        m += E[t] == E[t-1] + P["eta_c"]*c[t] - (1/P["eta_d"])*d[t], f"soc_{t}"
        m += c[t] <= P["Pc_max"]*u[t], f"chmode_{t}"          # u=1 -> may charge
        m += d[t] <= P["Pd_max"]*(1-u[t]), f"dismode_{t}"     # u=0 -> may discharge
    m.solve(pulp.PULP_CBC_CMD(msg=0))
    val = lambda v: pulp.value(v)
    df = pd.DataFrame({"hour": T, "demand": D, "price": price,
        "solar": [val(s[t]) for t in T], "wind": [val(w[t]) for t in T],
        "grid": [val(g[t]) for t in T], "charge": [val(c[t]) for t in T],
        "discharge": [val(d[t]) for t in T], "SOC": [val(E[t]) for t in T],
        "u": [val(u[t]) for t in T]}).round(2)
    df["grid_cost"] = (df.grid*df.price).round(2)
    return m, df, pulp.value(m.objective), P

def baseline_no_battery(D=D, S_av=S_av, W_av=W_av, price=price, G_max=120, **_):
    """Rule-based: use all renewables first, buy rest from grid, no battery."""
    g = [max(0, D[i]-S_av[i]-W_av[i]) for i in range(24)]
    return sum(price[i]*g[i] for i in range(24)), g

if __name__ == "__main__":
    m, df, obj, P = solve()
    print(pulp.LpStatus[m.status], "MILP cost = $%.2f" % obj)
    print(df.to_string(index=False))
    cb, gb = baseline_no_battery()
    print("No-battery baseline = $%.2f ; saving = $%.2f (%.1f%%)" % (cb, cb-obj, 100*(cb-obj)/cb))
    mr, dfr, objr, _ = solve(integer=False)
    print("LP relaxation cost = $%.2f ; simultaneous c&d hours:" % objr,
          int(((dfr.charge > 1e-6) & (dfr.discharge > 1e-6)).sum()))
    # Binding constraints: fix u, re-solve as LP, read duals / slacks
    # Charts
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax[0].bar(df.hour, df.solar, label="Solar"); ax[0].bar(df.hour, df.wind, bottom=df.solar, label="Wind")
    ax[0].bar(df.hour, df.grid, bottom=df.solar+df.wind, label="Grid")
    ax[0].bar(df.hour, df.discharge, bottom=df.solar+df.wind+df.grid, label="Battery discharge")
    ax[0].plot(df.hour, df.demand + df.charge, "k--", label="Demand + charging"); ax[0].set_ylabel("kWh"); ax[0].legend(ncol=3, fontsize=8)
    ax[0].set_title("Optimal hourly supply mix")
    ax[1].plot(df.hour, df.SOC, "g-o", label="SOC (kWh)"); ax[1].set_ylabel("SOC (kWh)")
    a2 = ax[1].twinx(); a2.step(df.hour, df.price, "r", where="mid", label="Price"); a2.set_ylabel("$/kWh")
    ax[1].set_xlabel("Hour"); ax[1].set_title("Battery SOC vs grid price")
    plt.tight_layout()
plt.savefig("optimal_schedule.png", dpi=130)   # saves in Colab's file panel
plt.show()                                      # also displays the chart in the notebook
