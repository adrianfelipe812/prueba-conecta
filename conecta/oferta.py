"""De la lista de llamadas a la oferta: ¿sirven la edad y la ciudad para adaptar la retención?

Todo lo que devuelve este módulo son agregados (conteos, porcentajes y pruebas); ninguna
función expone filas de clientes, porque el repositorio es público. La edad se usa solo en
rangos (experimento_edad.rango_edad).

Tres preguntas:
  1. perfil_lista()   ¿la lista de llamadas se parece a la base o algún grupo está sobrerrepresentado?
  2. motivos()        ¿los motivos de baja cambian por edad, por ciudad o por momento? (chi-cuadrado)
  3. palancas()       ¿qué palanca de oferta corresponde a cada cliente de la lista, según su señal?

Uso:  python -m conecta.oferta
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from . import config, io, negocio
from .experimento_edad import RANGOS_EDAD, SIN_DATO, rango_edad

LANZAMIENTO_540 = pd.Timestamp("2025-08-01")
MIN_BAJAS_GRUPO = 30          # grupos con menos bajas se muestran pero no entran a la prueba

PALANCAS = [
    "1 · App con fallos: arreglo + compensación",
    "2 · Cobros: corregir la factura",
    "3 · Precio: plan más económico",
    "4 · Poco uso: acompañamiento",
    "5 · Sin señal concreta: oferta general",
]


def lista(lake_dir=None, ruta_predicciones=None) -> pd.DataFrame:
    """Clientes puntuados con su decisión (predicciones.csv) y su perfil al 31-dic (gold)."""
    lake_dir = lake_dir or config.LAKE_DIR
    F = io.read(lake_dir, "gold", "features")
    pred = pd.read_csv(ruta_predicciones or config.RAIZ / "predicciones.csv")
    sc = F[F.conjunto == "puntuar"].merge(pred, on="cliente_id", validate="one_to_one")
    sc["rango_edad"] = rango_edad(sc["edad"])
    sc["valor_esperado_contacto"] = negocio.valor_esperado(sc["probabilidad"], sc["precio_plan"])
    return sc


def perfil_lista(sc: pd.DataFrame, col: str) -> pd.DataFrame:
    """Participación de cada grupo en la base y en la lista de llamadas."""
    t = sc.groupby(col).agg(clientes=("cliente_id", "size"), a_llamar=("contactar", "sum"))
    n_lista = sc["contactar"].sum()
    t["pct_base"] = t.clientes / len(sc) * 100
    t["pct_lista"] = t.a_llamar / n_lista * 100
    t["pct_del_grupo_llamado"] = t.a_llamar / t.clientes * 100
    t["razon_lista_base"] = t.pct_lista / t.pct_base          # > 1: sobrerrepresentado en la lista
    if col == "rango_edad":
        t = t.reindex([r for r in RANGOS_EDAD + [SIN_DATO] if r in t.index])
    else:
        t = t.sort_values("clientes", ascending=False)
    return t


def bajas_2025(lake_dir=None) -> pd.DataFrame:
    """Bajas de 2025 (fin de la última suscripción) con motivo, rango de edad, ciudad y periodo."""
    lake_dir = lake_dir or config.LAKE_DIR
    su, cl = io.read(lake_dir, "silver", "suscripciones"), io.read(lake_dir, "silver", "clientes")
    b = su[su.fin_es_churn & (su.fecha_fin >= "2025-01-01")].merge(
        cl[["cliente_id", "edad", "ciudad"]], on="cliente_id", validate="many_to_one")
    b["rango_edad"] = rango_edad(b["edad"])
    b["periodo"] = np.where(b.fecha_fin >= LANZAMIENTO_540, "ago-dic (con 5.4.0)", "ene-jul")
    return b.drop(columns="edad")


def motivos(b: pd.DataFrame, col: str):
    """Mezcla de motivos por grupo (% por fila) y prueba chi-cuadrado de independencia.

    La prueba se hace solo con grupos de al menos MIN_BAJAS_GRUPO bajas para no violar el
    supuesto de frecuencias esperadas mínimas. Devuelve (tabla, dict con chi2, gl, p y V de Cramér).
    """
    t = pd.crosstab(b[col], b["motivo_cancelacion"])
    tp = t[t.sum(axis=1) >= MIN_BAJAS_GRUPO]
    chi2, p, gl, _ = chi2_contingency(tp)
    v = np.sqrt(chi2 / (tp.values.sum() * (min(tp.shape) - 1)))
    tabla = t.div(t.sum(axis=1), axis=0) * 100
    tabla["bajas"] = t.sum(axis=1)
    if col == "rango_edad":
        tabla = tabla.reindex([r for r in RANGOS_EDAD + [SIN_DATO] if r in tabla.index])
    return tabla, {"variable": col, "grupos_en_prueba": len(tp), "chi2": chi2, "gl": gl, "p": p, "v_cramer": v}


def palanca(fila) -> str:
    """Palanca de oferta según la señal más concreta del cliente, en orden de prioridad.

    El orden va de lo más accionable y verificable (un fallo técnico conocido) a lo más genérico.
    """
    if fila.usa_version_540 == 1 or fila.crash_30d > 0:
        return PALANCAS[0]
    if fila.tickets_cobro_90d > 0 or fila.facturas_impagas_3m > 0:
        return PALANCAS[1]
    if fila.tickets_precio_90d > 0 or fila.afectado_aumento_basico == 1 or fila.tickets_bajar_plan_90d > 0:
        return PALANCAS[2]
    if fila.logins_30d <= 1:
        return PALANCAS[3]
    return PALANCAS[4]


def palancas(sc: pd.DataFrame) -> pd.DataFrame:
    """Clientes a llamar y valor esperado por palanca (agregado)."""
    ll = sc[sc.contactar == 1].assign(palanca=lambda d: d.apply(palanca, axis=1))
    t = ll.groupby("palanca").agg(clientes=("cliente_id", "size"),
                                  valor_esperado_M=("valor_esperado_contacto", lambda s: s.sum() / 1e6))
    t["pct_lista"] = t.clientes / len(ll) * 100
    return t.reindex(PALANCAS).fillna(0)


def palancas_por(sc: pd.DataFrame, col: str) -> pd.DataFrame:
    """Cruce palanca × grupo, en % de la lista de cada grupo (cada columna suma 100)."""
    ll = sc[sc.contactar == 1].assign(palanca=lambda d: d.apply(palanca, axis=1))
    t = pd.crosstab(ll["palanca"], ll[col], normalize="columns") * 100
    if col == "rango_edad":
        t = t[[r for r in RANGOS_EDAD + [SIN_DATO] if r in t.columns]]
    return t.reindex(PALANCAS).fillna(0)


def churn_por(lake_dir, filas: str, columnas: str) -> pd.DataFrame:
    """Tasa de churn a 90 días (%) en entrenamiento, cruzando dos variables de perfil."""
    F = io.read(lake_dir or config.LAKE_DIR, "gold", "features")
    tr = F[F.conjunto == "entrenamiento"].assign(rango_edad=lambda d: rango_edad(d["edad"]))
    t = tr.groupby([filas, columnas])["churn_90d"].mean().unstack() * 100
    t["clientes"] = tr.groupby(filas).size()
    return t.reindex([r for r in RANGOS_EDAD + [SIN_DATO] if r in t.index]) if filas == "rango_edad" else t


def prueba_churn(lake_dir=None, columnas=("ciudad", "rango_edad", "plataforma_principal")) -> pd.DataFrame:
    """¿La tasa de churn a 90 días cambia por grupo? Chi-cuadrado de independencia grupo × churn.

    Se hace con los tres cortes y solo con septiembre. Con los tres cortes un mismo cliente aparece
    varias veces (observaciones no independientes), así que ese p es aproximado; septiembre tiene
    una fila por cliente y sirve de control.
    """
    F = io.read(lake_dir or config.LAKE_DIR, "gold", "features")
    tr = F[F.conjunto == "entrenamiento"].assign(rango_edad=lambda d: rango_edad(d["edad"]))
    tr["fecha_corte"] = pd.to_datetime(tr["fecha_corte"])
    filas = []
    for nombre, d in [("3 cortes", tr), ("solo septiembre", tr[tr.fecha_corte == "2025-09-30"])]:
        for col in columnas:
            tasas = d.groupby(col)["churn_90d"].mean() * 100
            p = chi2_contingency(pd.crosstab(d[col], d["churn_90d"]))[1]
            filas.append({"datos": nombre, "variable": col, "p": p, "tasa_min_%": tasas.min(),
                          "tasa_max_%": tasas.max(), "grupo_mas_alto": tasas.idxmax()})
    return pd.DataFrame(filas).set_index(["datos", "variable"])


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    sc = lista()
    for c in ("rango_edad", "ciudad", "plataforma_principal"):
        print(perfil_lista(sc, c).round(2), "\n")
    b = bajas_2025()
    for c in ("rango_edad", "ciudad", "periodo"):
        print(motivos(b, c)[1])
    print(palancas(sc).round(2))
    print(prueba_churn().round(3))
