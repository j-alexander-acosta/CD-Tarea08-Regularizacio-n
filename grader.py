#!/usr/bin/env python3
"""Autograder de la tarea de regularización.

Corre sin conexión a internet y sin claves. Desde la carpeta de la tarea:

    python grader.py

Revisa las cinco funciones de ``submission.py`` y la tabla comparativa que se
anota en su Parte A. Imprime el puntaje por parte y el subtotal visible, que
suma 60 de los 100 puntos de la tarea: los 40 restantes los agrega el corrector
del curso al momento de poner la nota, con pruebas adicionales sobre lo mismo.
Llegar a 60/60 acá es condición necesaria, y no suficiente, para tener la tarea
lista.

Los 40 restantes los pone el corrector del curso, que no viaja en esta
carpeta: agrega las pruebas ocultas y la revisión de las nueve lecturas de la
Parte A. Todo el puntaje es automático.
"""
from __future__ import annotations

import math
import signal
import sys
import traceback
from pathlib import Path

# Sin __pycache__: la carpeta que se entrega queda limpia.
sys.dont_write_bytecode = True

import torch  # noqa: E402
import torch.nn as nn

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import submission  # noqa: E402
import util  # noqa: E402

TOLERANCIA = 1e-6
PUNTAJE_TAREA = 100  # lo que declara el enunciado, todo automático
ETIQUETA_TOTAL = "SUBTOTAL VISIBLE"
_fallas: list[str] = []


# --------------------------------------------------------------------------
# Andamiaje mínimo de pruebas
# --------------------------------------------------------------------------
# El temporizador se apoya en SIGALRM, que existe en Linux y macOS pero no en
# Windows. Donde no está, las pruebas corren sin tope.
HAY_TEMPORIZADOR = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")

TOPE_SEGUNDOS = 300


class TiempoAgotado(Exception):
    """Se levanta cuando una prueba supera el tope de tiempo."""


def _sono_la_alarma(_numero, _marco):
    raise TiempoAgotado


class Parte:
    """Acumula el puntaje de una parte de la tarea."""

    def __init__(self, titulo: str) -> None:
        self.titulo = titulo
        self.obtenido = 0.0
        self.total = 0.0
        print(f"\n{titulo}")

    def caso(self, nombre: str, puntos: float, funcion) -> None:
        self.total += puntos
        anterior = None
        if HAY_TEMPORIZADOR:
            anterior = signal.signal(signal.SIGALRM, _sono_la_alarma)
            signal.setitimer(signal.ITIMER_REAL, TOPE_SEGUNDOS)
        try:
            funcion()
        except TiempoAgotado:
            detalle = f"la prueba superó los {TOPE_SEGUNDOS} s"
            print(f"    [  0/{puntos:>4.1f}] {nombre}\n              {detalle}")
            _fallas.append(f"{self.titulo} / {nombre}: {detalle}")
            return
        except Exception as error:  # noqa: BLE001 — el grader nunca debe caerse
            detalle = f"{type(error).__name__}: {error}"
            print(f"    [  0/{puntos:>4.1f}] {nombre}\n              {detalle}")
            _fallas.append(f"{self.titulo} / {nombre}: {detalle}")
            if "--traza" in sys.argv:
                traceback.print_exc()
            return
        finally:
            if HAY_TEMPORIZADOR:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, anterior)
        self.obtenido += puntos
        print(f"    [{puntos:>3.1f}/{puntos:>4.1f}] {nombre}")


def afirmar(condicion: bool, mensaje: str) -> None:
    if not condicion:
        raise AssertionError(mensaje)


def cerca(a: float, b: float, tol: float = TOLERANCIA) -> bool:
    return abs(float(a) - float(b)) <= tol


def tipos(modelo: nn.Module) -> list[str]:
    return [type(capa).__name__ for capa in modelo]


# --------------------------------------------------------------------------
# Parte 1 — construcción de la red
# --------------------------------------------------------------------------
def p1_sin_regularizacion() -> None:
    modelo = submission.construir_modelo(7, 3, oculto=11)
    afirmar(isinstance(modelo, nn.Sequential), "debe devolver un nn.Sequential")
    afirmar(
        tipos(modelo) == ["Linear", "ReLU", "Linear", "ReLU", "Linear"],
        f"capas inesperadas: {tipos(modelo)}",
    )
    lineales = [c for c in modelo if isinstance(c, nn.Linear)]
    formas = [(c.in_features, c.out_features) for c in lineales]
    afirmar(formas == [(7, 11), (11, 11), (11, 3)], f"dimensiones malas: {formas}")


def p1_con_dropout() -> None:
    modelo = submission.construir_modelo(6, 4, oculto=8, p_dropout=0.3)
    esperado = ["Linear", "ReLU", "Dropout", "Linear", "ReLU", "Dropout", "Linear"]
    afirmar(tipos(modelo) == esperado, f"capas inesperadas: {tipos(modelo)}")
    for capa in modelo:
        if isinstance(capa, nn.Dropout):
            afirmar(cerca(capa.p, 0.3), f"p del Dropout es {capa.p}, se pidió 0.3")


def p1_con_batchnorm() -> None:
    modelo = submission.construir_modelo(6, 4, oculto=8, usar_batchnorm=True)
    esperado = [
        "Linear", "BatchNorm1d", "ReLU", "Linear", "BatchNorm1d", "ReLU", "Linear",
    ]
    afirmar(tipos(modelo) == esperado, f"capas inesperadas: {tipos(modelo)}")
    for capa in modelo:
        if isinstance(capa, nn.BatchNorm1d):
            afirmar(
                capa.num_features == 8,
                f"BatchNorm1d con {capa.num_features} canales, se esperaban 8",
            )


CASOS_PARTE1 = [
    ("red simple: capas y dimensiones", 4, p1_sin_regularizacion),
    ("dropout en la posición correcta", 4, p1_con_dropout),
    ("batchnorm en la posición correcta", 4, p1_con_batchnorm),
]


# --------------------------------------------------------------------------
# Parte 2 — optimizador con L2
# --------------------------------------------------------------------------
def p2_hiperparametros() -> None:
    modelo = nn.Linear(4, 3)
    opt = submission.crear_optimizador(modelo, tasa_aprendizaje=0.07, lambda_l2=0.02)
    afirmar(isinstance(opt, torch.optim.SGD), f"se esperaba SGD, llegó {type(opt)}")
    grupo = opt.param_groups[0]
    afirmar(cerca(grupo["lr"], 0.07), f"lr = {grupo['lr']}")
    afirmar(cerca(grupo["momentum"], 0.9), f"momentum = {grupo['momentum']}")
    afirmar(cerca(grupo["weight_decay"], 0.02), f"weight_decay = {grupo['weight_decay']}")


def p2_cubre_parametros() -> None:
    modelo = submission.construir_modelo(6, 3, oculto=8, usar_batchnorm=True)
    opt = submission.crear_optimizador(modelo, 0.01, 0.0)
    registrados = sum(len(g["params"]) for g in opt.param_groups)
    esperados = len(list(modelo.parameters()))
    afirmar(
        registrados == esperados,
        f"el optimizador ve {registrados} tensores y el modelo tiene {esperados}",
    )


CASOS_PARTE2 = [
    ("hiperparámetros del SGD", 5, p2_hiperparametros),
    ("el optimizador recibe todos los parámetros", 5, p2_cubre_parametros),
]


# --------------------------------------------------------------------------
# Parte 3 — planificadores
# --------------------------------------------------------------------------
def trayectoria(tipo: str, lr0: float, epocas: int) -> list[float]:
    modelo = nn.Linear(3, 2)
    opt = torch.optim.SGD(modelo.parameters(), lr=lr0, momentum=0.9)
    plan = submission.crear_planificador(opt, tipo, epocas)
    tasas = []
    for _ in range(epocas):
        tasas.append(float(opt.param_groups[0]["lr"]))
        # Un paso real del optimizador (con gradiente nulo) para respetar el
        # orden optimizador.step() -> planificador.step() que espera PyTorch.
        for parametro in modelo.parameters():
            parametro.grad = torch.zeros_like(parametro)
        opt.step()
        if plan is not None:
            plan.step()
    return tasas


def revisar_escalonado(lr0: float, epocas: int) -> None:
    """Compara la trayectoria contra lr0 * gamma^(e // max(1, epocas//3))."""
    paso = max(1, epocas // 3)
    tasas = trayectoria("escalonado", lr0, epocas)
    for e, tasa in enumerate(tasas):
        esperado = lr0 * (0.1 ** (e // paso))
        afirmar(
            cerca(tasa, esperado, 1e-9),
            f"con epocas={epocas} (step_size={paso}), época {e}: "
            f"lr = {tasa:.8f}, se esperaba {esperado:.8f}",
        )


def revisar_coseno(lr0: float, epocas: int) -> None:
    """Compara la trayectoria contra la fórmula con T_max = epocas."""
    tasas = trayectoria("coseno", lr0, epocas)
    for e, tasa in enumerate(tasas):
        esperado = lr0 * (1 + math.cos(math.pi * e / epocas)) / 2
        afirmar(
            cerca(tasa, esperado, 1e-6),
            f"con epocas={epocas} (T_max={epocas}), época {e}: "
            f"lr = {tasa:.8f}, se esperaba {esperado:.8f}",
        )


def p3_constante() -> None:
    modelo = nn.Linear(3, 2)
    opt = torch.optim.SGD(modelo.parameters(), lr=0.1)
    afirmar(
        submission.crear_planificador(opt, "constante", 10) is None,
        "«constante» debe devolver None",
    )


def p3_escalonado_30() -> None:
    revisar_escalonado(0.1, 30)  # step_size = 10, gamma = 0.1


def p3_coseno_20() -> None:
    revisar_coseno(0.2, 20)


CASOS_PARTE3 = [
    ("tasa constante", 4, p3_constante),
    ("planificador escalonado (30 épocas)", 3, p3_escalonado_30),
    ("planificador coseno (20 épocas)", 3, p3_coseno_20),
]


# --------------------------------------------------------------------------
# Parte 4 — medición de la brecha
# --------------------------------------------------------------------------
def p4_caso_basico() -> None:
    historia = {
        "acc_ent": [0.5, 0.7, 0.9, 1.0, 1.0, 1.0, 1.0],
        "acc_val": [0.5, 0.6, 0.7, 0.7, 0.6, 0.6, 0.6],
    }
    # últimas 5: (0.9-0.7)+(1-0.7)+(1-0.6)+(1-0.6)+(1-0.6) = 1.7 -> 0.34
    obtenido = submission.brecha(historia)
    afirmar(cerca(obtenido, 0.34, 1e-9), f"brecha = {obtenido}, se esperaba 0.34")


def p4_historia_corta() -> None:
    historia = {"acc_ent": [0.8, 0.9], "acc_val": [0.6, 0.5]}
    obtenido = submission.brecha(historia)
    afirmar(cerca(obtenido, 0.30, 1e-9), f"brecha = {obtenido}, se esperaba 0.30")


CASOS_PARTE4 = [
    ("promedio de las últimas cinco épocas", 5, p4_caso_basico),
    ("historia más corta que la ventana", 5, p4_historia_corta),
]


# --------------------------------------------------------------------------
# Parte 5 — elección de la mejor configuración
# --------------------------------------------------------------------------
def p5_maximo_claro() -> None:
    filas = [
        {"experimento": "a", "acc_val": 0.70, "brecha": 0.01},
        {"experimento": "b", "acc_val": 0.85, "brecha": 0.30},
        {"experimento": "c", "acc_val": 0.60, "brecha": 0.00},
    ]
    ganadora = submission.mejor_configuracion(filas)
    afirmar(ganadora["experimento"] == "b", f"ganó «{ganadora['experimento']}»")


def p5_empate_por_tolerancia() -> None:
    filas = [
        {"experimento": "a", "acc_val": 0.850, "brecha": 0.30},
        {"experimento": "b", "acc_val": 0.848, "brecha": 0.02},
        {"experimento": "c", "acc_val": 0.700, "brecha": 0.00},
    ]
    ganadora = submission.mejor_configuracion(filas)
    afirmar(
        ganadora["experimento"] == "b",
        f"dentro de la tolerancia debe ganar la de menor brecha, ganó "
        f"«{ganadora['experimento']}»",
    )


CASOS_PARTE5 = [
    ("máximo sin empates", 4, p5_maximo_claro),
    ("empate dentro de la tolerancia", 4, p5_empate_por_tolerancia),
]


# --------------------------------------------------------------------------
# Parte 6 — el estudio experimental
# --------------------------------------------------------------------------
def leer_tabla() -> list[dict]:
    """Devuelve `submission.TABLA_COMPARATIVA` como lista de filas."""
    afirmar(
        hasattr(submission, "TABLA_COMPARATIVA"),
        "falta la constante TABLA_COMPARATIVA en submission.py",
    )
    tabla = submission.TABLA_COMPARATIVA
    afirmar(
        isinstance(tabla, (list, tuple)),
        f"TABLA_COMPARATIVA debe ser una lista de diccionarios y es {type(tabla)}",
    )
    afirmar(
        len(tabla) > 0,
        "TABLA_COMPARATIVA está vacía: corre «python experimentos.py» y pega "
        "en submission.py la tabla que imprime",
    )
    for i, fila in enumerate(tabla, 1):
        afirmar(
            isinstance(fila, dict),
            f"la fila {i} de TABLA_COMPARATIVA no es un diccionario: {fila!r}",
        )
        faltan = [c for c in util.COLUMNAS if c not in fila]
        afirmar(
            not faltan,
            f"a la fila {i} de TABLA_COMPARATIVA le faltan las claves {faltan}",
        )
    return list(tabla)


def numero(fila: dict, columna: str) -> float:
    return float(fila[columna])


def texto(fila: dict, columna: str) -> str:
    return str(fila[columna]).strip().lower()


def fila_base(filas: list[dict]) -> dict:
    for fila in filas:
        if texto(fila, "experimento") == "base":
            return fila
    raise AssertionError("falta la corrida de referencia llamada «base»")


def p6_tabla_presente() -> None:
    filas = leer_tabla()
    afirmar(
        len(filas) >= 12,
        f"la tabla tiene {len(filas)} configuraciones; se esperaban al menos 12",
    )
    for i, fila in enumerate(filas, 1):
        for col in ("lambda_l2", "p_dropout", "acc_ent", "acc_val", "brecha"):
            try:
                float(fila[col])
            except (TypeError, ValueError):
                raise AssertionError(
                    f"en la fila {i} la clave «{col}» no es un número: "
                    f"{fila[col]!r}"
                ) from None
    afirmar(
        all(int(fila["epocas"]) == util.EPOCAS for fila in filas),
        f"la tabla se generó con --rapido (la clave «epocas» no vale "
        f"{util.EPOCAS} en todas las filas): vuelve a correr "
        "«python experimentos.py» sin esa opción y pega la tabla nueva",
    )


def p6_cobertura() -> None:
    filas = leer_tabla()
    nombres = [texto(f, "experimento") for f in filas]
    afirmar("base" in nombres, "falta la corrida de referencia llamada «base»")
    con_l2 = [f for f in filas if numero(f, "lambda_l2") > 0]
    afirmar(len(con_l2) >= 3, f"solo hay {len(con_l2)} corridas con lambda > 0")
    con_drop = [f for f in filas if numero(f, "p_dropout") > 0]
    afirmar(len(con_drop) >= 1, "no hay ninguna corrida con dropout")
    con_bn = [f for f in filas if texto(f, "batchnorm") == "si"]
    afirmar(len(con_bn) >= 1, "no hay ninguna corrida con normalización por lotes")
    planes = {texto(f, "planificador") for f in filas}
    afirmar(
        {"escalonado", "coseno"} <= planes,
        f"faltan planificadores: se vieron {sorted(planes)}",
    )


def p6_consistencia() -> None:
    filas = leer_tabla()
    for fila in filas:
        esperado = numero(fila, "acc_ent") - numero(fila, "acc_val")
        obtenido = numero(fila, "brecha")
        afirmar(
            abs(esperado - obtenido) <= 0.06,
            f"en «{fila['experimento']}» la brecha ({obtenido:.3f}) no calza con "
            f"acc_ent - acc_val ({esperado:.3f})",
        )
    base = fila_base(filas)
    afirmar(
        numero(base, "brecha") > 0.15,
        f"la corrida «base» debería sobreajustar (brecha {base['brecha']} <= 0.15); "
        "revisa que corriste el modelo sin regularización",
    )


CASOS_PARTE6 = [
    ("tabla comparativa presente y bien formada", 4, p6_tabla_presente),
    ("la tabla cubre las cinco familias de experimentos", 4, p6_cobertura),
    ("la brecha reportada calza con las exactitudes", 2, p6_consistencia),
]


# La pone en alto el corrector del curso al importar este archivo.
ES_CORRECCION_DEL_CURSO = False


# --------------------------------------------------------------------------
def partes() -> list[tuple[str, list]]:
    """Los seis bloques de la tarea, en orden, con sus casos.

    Se arma en cada llamada para que refleje el contenido actual de las listas
    ``CASOS_PARTEn``.
    """
    return [
        ("Parte 1 — construcción de la red", CASOS_PARTE1),
        ("Parte 2 — optimizador con regularización L2", CASOS_PARTE2),
        ("Parte 3 — planificadores de tasa de aprendizaje", CASOS_PARTE3),
        ("Parte 4 — medición de la brecha", CASOS_PARTE4),
        ("Parte 5 — elección de la mejor configuración", CASOS_PARTE5),
        ("Parte 6 — el estudio experimental", CASOS_PARTE6),
    ]


def ejecutar() -> int:
    print("=" * 72)
    print("Tarea: Regularización — autograder")
    print("=" * 72)

    obtenido_total = 0.0
    total_total = 0.0
    resumen = []
    for titulo, casos in partes():
        parte = Parte(titulo)
        for nombre, puntos, funcion in casos:
            parte.caso(nombre, puntos, funcion)
        obtenido_total += parte.obtenido
        total_total += parte.total
        resumen.append((parte.titulo, parte.obtenido, parte.total))

    print("\n" + "-" * 72)
    print("Resumen")
    for titulo, obtenido, total in resumen:
        print(f"  {titulo:<48s} {obtenido:>5.1f} / {total:>5.1f}")
    print("-" * 72)
    print(f"  {ETIQUETA_TOTAL:<48s} {obtenido_total:>5.1f} / {total_total:>5.1f}")

    if not ES_CORRECCION_DEL_CURSO:
        print(
            f"  La tarea vale {PUNTAJE_TAREA} puntos: los "
            f"{PUNTAJE_TAREA - total_total:.0f} restantes salen de las pruebas "
            "adicionales\n"
            "  que el corrector del curso ejecuta sobre tu entrega y de las nueve "
            "lecturas\n"
            "  de la Parte A. Todo el puntaje es automático."
        )

    if _fallas:
        print(f"\n{len(_fallas)} caso(s) sin aprobar. Revisa los mensajes de arriba.")
        return 1
    print("\nTodos los casos aprobados.")
    return 0


if __name__ == "__main__":
    raise SystemExit(ejecutar())
