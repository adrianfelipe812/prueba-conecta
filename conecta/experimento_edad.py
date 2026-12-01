"""Experimento: ¿cuánta edad necesita el modelo? Edad exacta vs. rangos vs. sin edad.

Motivación. La edad es un dato personal y el modelo debería usar solo lo necesario
(principio de minimización; en Colombia, Ley 1581 de 2012). Si pasar la edad a rangos,
o quitarla, no le cuesta valor a la decisión, conviene hacerlo.

Variantes (todo lo demás queda igual):
  A · edad_exacta   la edad en años, como en el modelo entregado (+ flag_edad_invalida)
  B · rango_edad    18-24, 25-34, 35-44, 45-54, 55-64, 65+ o "sin dato", como categórica
  C · sin_edad      ni edad ni flag_edad_invalida

Protocolo: el mismo de la selección del modelo. Ensamble 50/50 de logística L1 y Random Forest
con los mismos hiperparámetros, calibración sigmoide fuera de pliegue (GroupKFold por cliente),
pliegues temporales mar → jun y mar+jun → sep, y criterio = % del valor máximo de la decisión.
La variante A debe reproducir el resultado oficial; se verifica en run().

Además mide el riesgo de reidentificación con k-anonimato sobre los atributos de perfil que
alguien podría conocer de un cliente (edad, ciudad, segmento, plan): cuántos clientes quedan
en un grupo de menos de k personas con la misma combinación.

Uso:  python -m conecta.experimento_edad
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config, gold, io, modelado as m

warnings.filterwarnings("ignore")

RANGOS_EDAD = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
_LIMITES = [17, 24, 34, 44, 54, 64, 200]      # (17, 24] = 18-24 ... ; la edad válida ya viene en [18, 90]
SIN_DATO = "sin dato"


def rango_edad(edad: pd.Series) -> pd.Series:
    """Generaliza la edad a rangos de 10 años (18-24 al inicio por mayoría de edad); NaN -> 'sin dato'."""
    r = pd.cut(edad, _LIMITES, labels=RANGOS_EDAD)
    return r.cat.add_categories(SIN_DATO).fillna(SIN_DATO).astype(str)


def variantes() -> dict:
    """Columnas numéricas y categóricas de cada variante."""
    sin_edad = [c for c in gold.NUM if c not in ("edad", "flag_edad_invalida")]
    return {
        "A_edad_exacta": (gold.NUM, gold.CAT),
        "B_rango_edad": (sin_edad, gold.CAT + ["rango_edad"]),
        "C_sin_edad": (sin_edad, gold.CAT),
    }


def _pre(num, cat, escalar=True):
    pasos = [SimpleImputer(strategy="median", add_indicator=True)] + ([StandardScaler()] if escalar else [])
    return ColumnTransformer([("num", make_pipeline(*pasos), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat)],
                             sparse_threshold=0)


def _componentes(num, cat):
    """Los dos modelos del ensamble elegido, con los hiperparámetros de modelado.candidatos()."""
    return {
        "02_logistica_l1": make_pipeline(_pre(num, cat), LogisticRegression(
            C=0.2, penalty="l1", solver="liblinear", random_state=m.SEED)),
        "04_random_forest": make_pipeline(_pre(num, cat, escalar=False), RandomForestClassifier(
            n_estimators=500, min_samples_leaf=10, max_features="sqrt", n_jobs=-1, random_state=m.SEED)),
    }


def _ensamble(tr, va, num, cat):
    cols = num + cat
    y = tr["churn_90d"].astype(int)
    p = 0.0
    for nombre, base in _componentes(num, cat).items():
        mod = m.ajustar(nombre, base, tr[cols], y, tr["cliente_id"])
        p = p + m.ELEGIDOS[nombre] * mod.predict_proba(va[cols])[:, 1]
    return p


def datos(lake_dir=None) -> pd.DataFrame:
    F = io.read(lake_dir or config.LAKE_DIR, "gold", "features")
    F["fecha_corte"] = pd.to_datetime(F["fecha_corte"])
    F["rango_edad"] = rango_edad(F["edad"])
    return F


def comparar(F: pd.DataFrame):
    """Métricas por variante y pliegue, y las probabilidades de validación (para el bootstrap)."""
    filas, preds = [], {}
    for var, (num, cat) in variantes().items():
        for cortes, cva in m.PLIEGUES:
            tr = F[F.fecha_corte.isin(pd.to_datetime(cortes))].reset_index(drop=True)
            va = F[F.fecha_corte == pd.Timestamp(cva)].reset_index(drop=True)
            p = _ensamble(tr, va, num, cat)
            preds[(cva, var)] = p
            met = m.metricas(va.churn_90d.astype(int), p, va.precio_plan)
            filas.append({"variante": var, "valida": cva, "n_variables": len(num) + len(cat),
                          **{k: met[k] for k in ("pct_del_maximo", "valor_neto", "roc_auc", "pr_auc", "brier",
                                                  "contactados")}})
    return pd.DataFrame(filas), preds


def resumen(res: pd.DataFrame) -> pd.DataFrame:
    g = res.groupby("variante")
    out = g.agg(n_variables=("n_variables", "first"), pct_max_prom=("pct_del_maximo", "mean"),
                pct_max_min=("pct_del_maximo", "min"), valor_neto_prom=("valor_neto", "mean"),
                roc_auc_prom=("roc_auc", "mean"), pr_auc_prom=("pr_auc", "mean"), brier_prom=("brier", "mean"))
    for cva in res.valida.unique():
        out[f"pct_max_{cva}"] = res[res.valida == cva].set_index("variante")["pct_del_maximo"]
    return out


def bootstrap(F: pd.DataFrame, preds: dict, ref="A_edad_exacta") -> pd.DataFrame:
    """Diferencia de valor neto frente a la edad exacta en cada pliegue, con IC 95 % (1.000 remuestreos)."""
    tablas = []
    for _, cva in m.PLIEGUES:
        va = F[F.fecha_corte == pd.Timestamp(cva)].reset_index(drop=True)
        p = {var: preds[(cva, var)] for var in variantes()}
        tablas.append(m.bootstrap_valor(va.churn_90d.astype(int), va.precio_plan, p, ref).assign(valida=cva))
    return pd.concat(tablas, ignore_index=True)


def k_anonimato(F: pd.DataFrame, ks=(1, 5, 10)) -> pd.DataFrame:
    """Riesgo de reidentificación: % de clientes cuya combinación de perfil la comparten menos de k personas.

    Se mide sobre la base de clientes al último corte (una fila por cliente), con los atributos
    que un tercero podría conocer: edad (exacta o rango), ciudad, segmento y plan.
    """
    base = F[F.conjunto == "puntuar"].copy()
    base["edad_exacta"] = base["edad"].fillna(-1).astype(int).astype(str)
    filas = []
    for nombre, edad_col in [("edad exacta", "edad_exacta"), ("rango de edad", "rango_edad"), ("sin edad", None)]:
        attrs = [c for c in (edad_col, "ciudad", "segmento", "plan") if c]
        tam = base.groupby(attrs)["cliente_id"].transform("size")
        fila = {"atributos": " + ".join(attrs).replace("edad_exacta", "edad").replace("rango_edad", "rango"),
                "grupos_distintos": int(base.groupby(attrs).ngroups), "tamano_mediano": float(tam.median())}
        for k in ks:
            etiqueta = "unicos_%" if k == 1 else f"en_grupos_<{k}_%"
            fila[etiqueta] = round(float((tam <= k).mean() * 100) if k == 1 else float((tam < k).mean() * 100), 1)
        filas.append(fila)
    return pd.DataFrame(filas).set_index("atributos")


def run(lake_dir=None):
    F = datos(lake_dir)
    res, preds = comparar(F)
    tabla = resumen(res)
    # control: la variante A es el modelo entregado, debe dar lo mismo que modelado.entrenar()
    va = F[F.fecha_corte == pd.Timestamp(m.CORTE_VALID)].reset_index(drop=True)
    tr = F[F.fecha_corte.isin(pd.to_datetime(m.CORTES_TRAIN))].reset_index(drop=True)
    p_oficial = m.entrenar(tr).predict_proba(va[m.X_COLS])[:, 1]
    assert np.allclose(p_oficial, preds[(m.CORTE_VALID, "A_edad_exacta")]), "A no reproduce el modelo entregado"
    return tabla, bootstrap(F, preds), k_anonimato(F)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    tabla, boot, kanon = run()
    print(tabla.round(4).to_string(), "\n")
    print(boot.round(3).to_string(index=False), "\n")
    print(kanon.to_string())
