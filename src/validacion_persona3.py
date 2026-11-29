"""Validación complementaria: recocido y muestreo de portafolios."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from evaluate import Evaluador
from sa import Contexto, cascada_sa
from muestreo import muestrear, mascara, intervalo_wilson

raiz = Path(__file__).resolve().parent.parent
resultados = raiz / 'results'
figuras = raiz / 'docs' / 'figuras'
figuras.mkdir(parents=True, exist_ok=True)
ev = Evaluador(pd.read_csv(raiz / 'data/processed/escenarios_agregados.csv'))
ctx = Contexto(ev)
lam = float(pd.read_csv(resultados / 'sa_calibracion_lambda.csv').query('multiplicador == 2')['lam'].iloc[0])
original = pd.read_csv(resultados / 'sa_corridas.csv')
# Repetir tres casos de la corrida original.
filas = []
for t in [0, 2, 5]:
    r = cascada_sa(ctx, t, ('R', 'V', 'VS'), 0.10, lam, 0)
    ref = original.query('T_pp == @t and theta_pct == 10 and semilla == 0 and orden == "R>V>VS"').iloc[0]
    filas.append({'T': t, 'WPI': r['WPI_pp'], 'Revenue_pct': 100*r['R_sobre_R0'],
                  'Volume_pct': 100*r['V_sobre_V0'], 'Value_Share_pct': 100*r['VS'],
                  'factible': r['cumple'], 'mismos_escenarios': r['escenarios_ids'] == ref['escenarios_ids']})
pruebas = pd.DataFrame(filas)
pruebas.to_csv(resultados / 'persona3_validacion_sa.csv', index=False)
print(pruebas.to_string(index=False))
# Muestra independiente con una semilla distinta de la original.
n = 1_000_000
m = muestrear(ev, n=n, semilla=20261128)
ref_mc = pd.read_csv(resultados / 'montecarlo_factibilidad.csv').set_index('T_pp')
filas = []
for t in range(6):
    k = int(mascara(m, t).sum())
    lo, hi = intervalo_wilson(k, n)
    filas.append({'T': t, 'N': n, 'factibles': k, 'infactibles': n-k,
                  'prob_pct': 100*k/n, 'IC95_inf_pct': 100*lo, 'IC95_sup_pct': 100*hi,
                  'prob_original_pct': 100*ref_mc.loc[t, 'proporcion']})
tabla = pd.DataFrame(filas)
tabla.to_csv(resultados / 'persona3_validacion_factibilidad.csv', index=False)
print(tabla.to_string(index=False))
# Comparación visual en escala logarítmica para distinguir probabilidades pequeñas.
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(tabla['T'], tabla['prob_original_pct'], 'o-', label='Muestra original (10 millones)')
ax.plot(tabla['T'], tabla['prob_pct'].where(tabla['prob_pct'] > 0), 's--', label='Validación (1 millón)')
ax.set_yscale('log')
ax.set_xticks(range(6))
ax.set_xlabel('WPI objetivo (%)')
ax.set_ylabel('Portafolios factibles (%)')
ax.set_title('Comparación de probabilidades de factibilidad')
ax.grid(True, which='both', alpha=.25)
ax.legend()
fig.tight_layout()
fig.savefig(figuras / 'persona3_factibilidad.png', dpi=200)
plt.close(fig)