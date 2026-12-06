"""
Figuras del entregable 3 (las siete visualizaciones mínimas), hechas con los CSV de `results/`.

  exp_f1_convergencia.png        convergencia del recocido (T = 3, R>V>VS, 30 semillas)
  exp_f2_boxplot_corridas.png    distribución de las 30 corridas del recocido por WPI objetivo
  exp_f3_wpi_vs_objetivo.png     WPI objetivo vs indicadores de la solución (exacto, recocido, genético)
  exp_f4_tamano_vs_tiempo.png    tamaño del problema vs tiempo (MILP y recocido)
  exp_f5_exacto_vs_recocido.png  brecha del recocido y del genético frente al exacto
  exp_f6_montecarlo.png          histogramas de las 1,000 simulaciones de Monte Carlo
  exp_f7_portafolio.png          portafolio recomendado por grupo (precio e ingreso vs la base)

Estilo: una paleta fija (azul = recocido, naranja = exacto, aqua = genético), sin ejes
duales, con marcas finas y cuadrícula tenue.

Ejecución: python src/figuras_experimentos.py [f1 f2 ...]   (sin argumentos, hace todas las que puede)
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import RAIZ

R = RAIZ / "results"
SALIDA = RAIZ / "docs" / "figuras"

AZUL, NARANJA, AQUA, GRIS, TINTA, TENUE = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#e3e3e3"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.edgecolor": GRIS,
    "axes.labelcolor": TINTA, "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": TENUE, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "normal",
    "axes.titlelocation": "left",
})


def guardar(fig, nombre):
    SALIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SALIDA / nombre, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Figura guardada:", nombre)


def f1():
    c = pd.read_csv(R / "exp_sa_convergencia.csv")
    c = c[(c["T_pp"] == 3) & (c["orden"] == "R>V>VS")]
    nombres = {1: "Etapa 1: Revenue (R/R₀)", 2: "Etapa 2: Volume (V/V₀)", 3: "Etapa 3: Value Share (VS/VS₀)"}
    # Referencia exacta de cada etapa: la fila R>V>VS con T = 3 de la cascada exacta. La etapa 3
    # se optimiza como VS/VS0 (ver `objetivo` en sa.py), así que el valor exacto se divide entre el VS0 de la base.
    ex = pd.read_csv(R / "exp_exacto_cascada.csv")
    ex = ex[(ex["orden"] == "R>V>VS") & np.isclose(ex["T_pp"], 3)].iloc[0]
    vs0 = float(pd.read_csv(R / "exp_instancias.csv").set_index("instancia").loc["I1", "VS0"])
    referencia = {1: float(ex["R_sobre_R0"]), 2: float(ex["V_sobre_V0"]), 3: float(ex["VS"]) / vs0}
    fig, ejes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for et, ax in zip([1, 2, 3], ejes):
        s = c[c["etapa"] == et]
        piv = s.pivot(index="iteracion", columns="semilla", values="f_mejor_factible")
        piv_a = s.pivot(index="iteracion", columns="semilla", values="f_actual")
        x = piv.index.to_numpy()
        med = piv.median(axis=1)
        ax.fill_between(x, piv.quantile(0.1, axis=1), piv.quantile(0.9, axis=1), color=AZUL, alpha=0.18, linewidth=0)
        ax.plot(x, piv_a.median(axis=1), color=GRIS, linewidth=1, label="valor actual (mediana)")
        ax.plot(x, med, color=AZUL, linewidth=2, label="mejor factible (mediana)")
        ax.axhline(referencia[et], color=NARANJA, linewidth=1.4, linestyle="--", label="exacto (MILP), misma etapa")
        ax.set_title(nombres[et])
        ax.set_xlabel("iteración")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v / 1000)} mil"))
        lo = float(np.nanpercentile(piv.to_numpy(), 1))
        ax.set_ylim(max(lo - 0.0005, np.nanmin(piv.median(axis=1)) - 0.002), None)
    ejes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Convergencia del recocido simulado (WPI objetivo 3 %, 30 semillas; banda = percentiles 10 a 90).\n"
                 "Línea naranja: exacto (MILP) de la misma etapa. En las etapas 2 y 3 el recocido parte de lo que dejó la "
                 "etapa anterior, así que la línea es de referencia, no una cota.",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    guardar(fig, "exp_f1_convergencia.png")


def f2():
    c = pd.read_csv(R / "exp_sa_corridas.csv")
    c = c[(c["orden"] == "R>V>VS") & c["cumple"]]
    e = pd.read_csv(R / "exp_exacto_cascada.csv")
    e = e[(e["orden"] == "R>V>VS") & (e["cumple"] == True)]
    Ts = [t for t in [0, 1, 2, 3, 4, 5, 6, 6.5, 7] if t in set(c["T_pp"])]
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, col, tit in zip(ejes, ["R_sobre_R0", "V_sobre_V0"], ["Revenue (R/R₀)", "Volume (V/V₀)"]):
        datos = [c[np.isclose(c["T_pp"], t)][col].to_numpy() for t in Ts]
        ax.boxplot(datos, positions=range(len(Ts)), widths=0.55, patch_artist=True, showfliers=True,
                   boxprops=dict(facecolor="#cce3fd", edgecolor=AZUL), medianprops=dict(color=AZUL, linewidth=1.6),
                   whiskerprops=dict(color=AZUL), capprops=dict(color=AZUL),
                   flierprops=dict(marker="o", markersize=3, markeredgecolor=AZUL, markerfacecolor="none"))
        ex = [float(e[np.isclose(e["T_pp"], t)][col].iloc[0]) for t in Ts]
        ax.plot(range(len(Ts)), ex, "D", color=NARANJA, markersize=5, label="solución exacta (MILP)")
        ax.set_xticks(range(len(Ts)))
        ax.set_xticklabels([f"{t:g}" for t in Ts])
        ax.set_xlabel("WPI objetivo T (pp; ventana [T, T+1])")
        ax.set_title(tit)
    ejes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Dispersión de las 30 corridas independientes del recocido (solo corridas factibles)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    guardar(fig, "exp_f2_boxplot_corridas.png")


def f3():
    ex = pd.read_csv(R / "exp_curva_exacta.csv")
    ex = ex[ex["orden"] == "R>V>VS"].sort_values("T_pp")
    sa = pd.read_csv(R / "exp_curva_sa.csv")
    ga = pd.read_csv(R / "exp_ga_corridas.csv")
    ga = ga[ga["cumple"]].groupby("T_pp")[["R_sobre_R0", "V_sobre_V0"]].mean().reset_index()
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, col, tit in zip(ejes, ["R_sobre_R0", "V_sobre_V0"], ["Revenue (R/R₀)", "Volume (V/V₀)"]):
        ax.plot(ex["T_pp"], ex[col], color=NARANJA, linewidth=2, label="exacto (MILP), cascada R>V>VS")
        ax.errorbar(sa["T_pp"], sa[col.replace("sobre_", "sobre_") + "_media"], yerr=sa[col + "_desv"], fmt="o",
                    color=AZUL, markersize=4, capsize=2, linewidth=1, label="recocido (media ± desv. de 30)")
        ax.plot(ga["T_pp"], ga[col], "s", color=AQUA, markersize=4, label="genético (media de corridas factibles)")
        ax.axhline(1.0, color=GRIS, linewidth=0.8, linestyle=":")
        ax.axvline(7.236251, color=GRIS, linewidth=0.8, linestyle="--")
        ax.set_xlabel("WPI objetivo T (pp)")
        ax.set_title(tit)
    ejes[0].text(7.2, ejes[0].get_ylim()[0] + 0.0015, "máximo alcanzable\n7.236 %", ha="right", fontsize=7.5, color="#666666")
    fila_72 = sa[np.isclose(sa["T_pp"], 7.2)].iloc[0]
    n_fact = int(round(float(fila_72["tasa_factible"]) * int(fila_72["corridas"])))
    ejes[0].annotate(f"recocido en T = 7.2: {n_fact} de {int(fila_72['corridas'])} corridas factibles",
                     xy=(7.2, 0.3), xycoords=("data", "axes fraction"), xytext=(-8, 0), textcoords="offset points",
                     ha="right", va="center", fontsize=7.5, color="#666666")
    ejes[0].legend(loc="lower left", fontsize=7.5)
    fig.suptitle("Indicadores de la solución frente al WPI objetivo (ventana factible [T, T+1]; línea punteada horizontal: "
                 "situación base)\nEl genético solo maximiza Revenue, por eso su Revenue es mayor y su Volume menor que los de la cascada",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    guardar(fig, "exp_f3_wpi_vs_objetivo.png")


def f4():
    t = pd.read_csv(R / "exp_escalabilidad.csv").sort_values("escenarios")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(t["escenarios"], t["SA_tiempo_medio_s"], "o", color=AZUL, markersize=5,
            label="recocido, cascada completa (media de 30)")
    modo = t["MILP_modo"].astype(str)
    hecho = modo.str.startswith("cascada completa")
    ax.plot(t.loc[hecho, "escenarios"], t.loc[hecho, "MILP_tiempo_total_s"], "D", color=NARANJA,
            markersize=5, label="MILP, cascada completa")
    nv = t[modo.str.startswith("solo nivel 1")]
    if len(nv):
        estados = set(nv["MILP_estado"].dropna())
        limites = nv["MILP_limite_s"].dropna()
        sufijo = f"límite fijado: {limites.iloc[0]:.0f} s" if len(limites) else ""
        if "límite de tiempo" in estados:
            etiqueta = "MILP, solo nivel 1 (llegó al límite de tiempo)"
        else:
            etiqueta = f"MILP, solo nivel 1 (óptimo; {sufijo})" if sufijo else "MILP, solo nivel 1 (óptimo)"
        ax.plot(nv["escenarios"], nv["MILP_tiempo_total_s"], "D", color=NARANJA, markerfacecolor="white",
                markersize=7, label=etiqueta)
    for _, r in t.iterrows():
        if str(r["instancia"]).startswith("I") and not pd.isna(r["SA_tiempo_medio_s"]):
            ax.annotate(r["instancia"], (r["escenarios"], r["SA_tiempo_medio_s"]), textcoords="offset points",
                        xytext=(4, -11), fontsize=8, color="#666666")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("escenarios (variables de decisión)")
    ax.set_ylabel("tiempo (s, escala log)")
    ax.set_title("Tamaño del problema vs tiempo (I2 e I3: réplicas sintéticas; las demás son datos reales)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    guardar(fig, "exp_f4_tamano_vs_tiempo.png")


def f5():
    t = pd.read_csv(R / "exp_comparacion_exacto_vs_sa.csv")
    t = t[(t["instancia"] == "I1") & t["metodo"].isin(["Recocido", "Algoritmo genético (solución base)"])]
    t = t[(t["orden"].isin(["R>V>VS", "R (sin cascada)"]))]
    Ts = [0, 1, 2, 3, 4, 5]
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ancho = 0.38
    for ax, col, tit in zip(ejes, ["gap_R_abs_medio_pct", "gap_V_abs_medio_pct"],
                            ["Brecha en Revenue frente al exacto (%)", "Brecha en Volume frente al exacto (%)"]):
        for k, (m, color, lab) in enumerate([("Recocido", AZUL, "recocido (media de 30)"),
                                             ("Algoritmo genético (solución base)", AQUA, "genético (media de factibles)")]):
            vals = []
            for T in Ts:
                f = t[(t["metodo"] == m) & np.isclose(t["T_pp"], T)]
                vals.append(float(f[col].iloc[0]) if len(f) and col in f and not pd.isna(f[col].iloc[0]) else np.nan)
            ax.bar(np.arange(len(Ts)) + (k - 0.5) * ancho, vals, ancho, color=color, label=lab)
        ax.set_xticks(range(len(Ts)))
        ax.set_xticklabels([str(T) for T in Ts])
        ax.set_xlabel("WPI objetivo T (pp)")
        ax.set_title(tit)
    ejes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Distancia de cada método al óptimo exacto (la brecha es absoluta; el genético solo maximiza Revenue)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    guardar(fig, "exp_f5_exacto_vs_recocido.png")


def f6():
    s = pd.read_csv(R / "exp_mc1000_simulaciones_final.csv")
    s = s[(s["sigma_pct"] == 10) & (s["rho"] == 0.5)]
    nombres = {"recocido, con margen de seguridad": (AZUL, "recocido con margen de seguridad"),
               "exacto (MILP), ventana nominal": (NARANJA, "exacto (MILP), ventana nominal")}
    fig, ejes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for nom, (color, lab) in nombres.items():
        x = s[s["solucion"] == nom]
        if x.empty:
            continue
        ejes[0].hist(x["WPI_pp"], bins=40, color=color, alpha=0.55, label=lab)
        ejes[1].hist(x["R_sobre_R0"], bins=40, color=color, alpha=0.55, label=lab)
    ejes[0].axvline(3, color=TINTA, linewidth=1, linestyle="--")
    ejes[0].axvline(4, color=TINTA, linewidth=1, linestyle="--")
    ejes[0].set_title("WPI simulado (líneas: ventana [3, 4])")
    ejes[0].set_xlabel("WPI (pp)")
    ejes[1].axvline(1, color=GRIS, linewidth=1, linestyle=":")
    ejes[1].set_title("Revenue simulado (R/R₀; línea: situación base)")
    ejes[1].set_xlabel("R/R₀")
    ejes[0].set_ylabel("simulaciones")
    ejes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Monte Carlo: 1,000 simulaciones, WPI objetivo 3 %, ruido normal en el volumen "
                 "(σ = 10 %, ρ = 0.5; supuestos del equipo)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    guardar(fig, "exp_f6_montecarlo.png")


def f7():
    g = pd.read_csv(R / "exp_solucion_final_grupos.csv")
    g = g[g["solucion"] == "recocido con margen de seguridad"].copy()
    g["grupo"] = g["territorio"].str.replace("TERR_", "T") + " · " + g["categoria"].str.replace("CAT_", "C")
    g = g.sort_values("ingreso_base", ascending=True)
    fig, ejes = plt.subplots(1, 3, figsize=(11.5, 5.4), sharey=True)
    for ax, col, tit, color in zip(ejes, ["ingreso_base", "cambio_precio_pct", "cambio_ingreso_pct"],
                                   ["Ingreso base (MXN)", "Cambio de precio (%)", "Cambio de ingreso estimado (%)"],
                                   [GRIS, AZUL, AQUA]):
        ax.barh(g["grupo"], g[col], color=color, height=0.65)
        ax.set_title(tit)
        ax.grid(axis="y", visible=False)
    ejes[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.0f} M"))
    fig.suptitle("Portafolio recomendado (WPI objetivo 3 %): un escenario por territorio y categoría, ordenado por ingreso base; "
                 "sin barra = sin cambio de precio", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    guardar(fig, "exp_f7_portafolio.png")


FIGURAS = {"f1": f1, "f2": f2, "f3": f3, "f4": f4, "f5": f5, "f6": f6, "f7": f7}


def main():
    pedidas = sys.argv[1:] or list(FIGURAS)
    for k in pedidas:
        try:
            FIGURAS[k]()
        except FileNotFoundError as e:
            print(f"{k}: falta un insumo ({e.filename}); se omite.")


if __name__ == "__main__":
    main()
