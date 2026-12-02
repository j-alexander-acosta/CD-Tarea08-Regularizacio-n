#!/usr/bin/env python3
"""Corre el estudio experimental completo.

Uso:

    python experimentos.py            # corrida definitiva
    python experimentos.py --rapido   # versión corta para depurar

`--rapido` corre con muy pocas épocas: sirve para ver que el código anda, pero
sus números NO son los del estudio (con tan pocas épocas el modelo todavía no
sobreajusta y varias lecturas salen al revés). La clave `epocas` de la tabla
deja constancia de con cuántas épocas se generó cada fila y el autograder la
revisa, así que la tabla que entregues tiene que venir de la corrida
definitiva.

Al terminar imprime la tabla comparativa ya escrita como código Python, para
copiarla y pegarla en la Parte A de `submission.py`. Deja además, en
`resultados/`:

    tabla_comparativa.txt      la misma tabla, por si copiar de la consola
                               resulta incómodo
    curvas_base.png            curvas de exactitud del modelo sin regularizar
    brecha_vs_lambda.png       barrido de lambda: exactitudes y brecha
    curvas_batchnorm.png       base contra normalización por lotes
    curvas_planificadores.png  trayectoria de la tasa de aprendizaje

La carpeta `resultados/` NO se entrega: los gráficos son material de trabajo
para leer el estudio y decidir las respuestas. Lo único que se entrega es
`submission.py`, con las cinco funciones y con la Parte A completa.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Sin __pycache__: la carpeta que se entrega queda limpia.
sys.dont_write_bytecode = True

import util  # noqa: E402
from submission import (  # noqa: E402
    brecha,
    construir_modelo,
    crear_optimizador,
    crear_planificador,
    mejor_configuracion,
)

AQUI = Path(__file__).resolve().parent
RESULTADOS = AQUI / "resultados"

def correr_experimento(
    nombre: str,
    datos: util.Datos,
    epocas: int,
    lambda_l2: float = 0.0,
    p_dropout: float = 0.0,
    usar_batchnorm: bool = False,
    planificador: str = "constante",
) -> tuple[dict, dict]:
    """Entrena una configuración y devuelve (fila de la tabla, historia)."""
    util.fijar_semilla(util.SEMILLA)
    modelo = construir_modelo(
        datos.dim, datos.n_clases, util.OCULTO, p_dropout, usar_batchnorm
    )
    optimizador = crear_optimizador(modelo, util.TASA_APRENDIZAJE, lambda_l2)
    plan = crear_planificador(optimizador, planificador, epocas)
    historia = util.entrenar(modelo, optimizador, plan, datos, epocas=epocas)

    fila = {
        "experimento": nombre,
        "lambda_l2": round(lambda_l2, 5),
        "p_dropout": round(p_dropout, 2),
        "batchnorm": "si" if usar_batchnorm else "no",
        "planificador": planificador,
        "epocas": epocas,
        "acc_ent": round(historia["acc_ent"][-1], 4),
        "acc_val": round(historia["acc_val"][-1], 4),
        "brecha": round(brecha(historia), 4),
    }
    print(
        f"  {nombre:<26s} ent={fila['acc_ent']:.4f}  val={fila['acc_val']:.4f}  "
        f"brecha={fila['brecha']:+.4f}"
    )
    return fila, historia


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--rapido", action="store_true", help="menos épocas: solo para depurar"
    )
    args = ap.parse_args()

    epocas = 25 if args.rapido else util.EPOCAS
    RESULTADOS.mkdir(parents=True, exist_ok=True)

    if args.rapido:
        print(
            f"AVISO: modo --rapido ({epocas} épocas). Los números que salgan NO son "
            f"los del estudio:\n"
            f"       con tan pocas épocas el modelo alcanza a sobreajustar mucho menos "
            f"y varias\n"
            f"       lecturas salen al revés. Antes de entregar hay que correr "
            f"«python experimentos.py»\n"
            f"       sin esta opción ({util.EPOCAS} épocas); el autograder revisa la "
            f"clave «epocas» de la tabla.\n"
        )

    print("Generando el conjunto sintético (sin descargas)...")
    datos = util.generar_datos()
    print(
        f"  entrenamiento: {tuple(datos.X_ent.shape)}  "
        f"validación: {tuple(datos.X_val.shape)}  clases: {datos.n_clases}"
    )

    filas: list[dict] = []

    # ---------------------------------------------------------------- etapa 1
    print("\n[1] Sobreajuste de referencia (sin regularización)")
    fila_base, hist_base = correr_experimento("base", datos, epocas)
    filas.append(fila_base)
    util.graficar_curvas(
        {"sin regularizar": hist_base},
        RESULTADOS / "curvas_base.png",
        "Sobreajuste de referencia",
    )

    # ---------------------------------------------------------------- etapa 2
    print("\n[2] Barrido de regularización L2")
    lambdas = [1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 2e-1]
    filas_l2 = [fila_base]
    for lam in lambdas:
        fila, _ = correr_experimento(f"l2_{lam:.0e}", datos, epocas, lambda_l2=lam)
        filas.append(fila)
        filas_l2.append(fila)

    lam_todos = [0.0] + lambdas
    util.graficar_barrido(
        lam_todos,
        [float(f["acc_ent"]) for f in filas_l2],
        [float(f["acc_val"]) for f in filas_l2],
        [float(f["brecha"]) for f in filas_l2],
        RESULTADOS / "brecha_vs_lambda.png",
    )

    # `mejor_configuracion` recibe diccionarios con valores numéricos.
    numericas_l2 = [
        {"experimento": f["experimento"], "lambda": lam,
         "acc_val": float(f["acc_val"]), "brecha": float(f["brecha"])}
        for f, lam in zip(filas_l2, lam_todos)
    ]
    lambda_mejor = float(mejor_configuracion(numericas_l2)["lambda"])
    print(f"  -> mejor lambda del barrido: {lambda_mejor:g}")

    # ---------------------------------------------------------------- etapa 3
    print("\n[3] Dropout")
    for p in (0.2, 0.5):
        fila, _ = correr_experimento(f"dropout_{p:g}", datos, epocas, p_dropout=p)
        filas.append(fila)

    # ---------------------------------------------------------------- etapa 4
    print("\n[4] Normalización por lotes")
    fila, hist_bn = correr_experimento("batchnorm", datos, epocas, usar_batchnorm=True)
    filas.append(fila)
    fila, _ = correr_experimento(
        "batchnorm_dropout_0.5", datos, epocas, p_dropout=0.5, usar_batchnorm=True
    )
    filas.append(fila)
    util.graficar_curvas(
        {"sin regularizar": hist_base, "batchnorm": hist_bn},
        RESULTADOS / "curvas_batchnorm.png",
        "Efecto de la normalización por lotes",
    )

    # ---------------------------------------------------------------- etapa 5
    print("\n[5] Planificadores de tasa de aprendizaje (sobre el mejor lambda)")
    historias_plan = {}
    filas_plan = []
    for tipo in ("escalonado", "coseno"):
        fila, hist = correr_experimento(
            f"l2mejor_{tipo}", datos, epocas, lambda_l2=lambda_mejor, planificador=tipo
        )
        filas.append(fila)
        filas_plan.append(fila)
        historias_plan[tipo] = hist
    util.graficar_tasas(historias_plan, RESULTADOS / "curvas_planificadores.png")
    plan_mejor = max(filas_plan, key=lambda f: float(f["acc_val"]))["planificador"]
    print(f"  -> mejor planificador: {plan_mejor}")

    # ---------------------------------------------------------------- etapa 6
    print("\n[6] Combinación de todo")
    fila, _ = correr_experimento(
        "combinacion",
        datos,
        epocas,
        lambda_l2=lambda_mejor,
        p_dropout=0.3,
        usar_batchnorm=True,
        planificador=plan_mejor,
    )
    filas.append(fila)

    # --------------------------------------------------------------- reporte
    numericas = [
        {"experimento": f["experimento"], "acc_val": float(f["acc_val"]),
         "brecha": float(f["brecha"])}
        for f in filas
    ]
    ganadora = mejor_configuracion(numericas)
    print(
        f"\nConfiguración ganadora: {ganadora['experimento']} "
        f"(acc_val={ganadora['acc_val']:.4f}, brecha={ganadora['brecha']:+.4f})"
    )

    tabla = util.tabla_como_python(filas)
    ruta_txt = util.guardar_texto(tabla, RESULTADOS / "tabla_comparativa.txt")

    print("\n" + "=" * 72)
    print("Copia esta tabla y pégala en la Parte A de submission.py:")
    print("=" * 72)
    print(tabla)
    print("=" * 72)
    print(f"(la misma tabla quedó en {ruta_txt})")
    print(
        "\nDespués mira los gráficos de resultados/ y completa las nueve lecturas\n"
        "que vienen abajo de la tabla en submission.py. La carpeta resultados/ no\n"
        "se entrega: el único archivo que se sube es submission.py."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
