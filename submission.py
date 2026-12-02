"""Tarea: Regularización — el único archivo que se entrega.

Tiene dos partes bien distintas:

  * **Parte A — Lo que muestra tu estudio.** Las constantes con la tabla
    comparativa que imprime `experimentos.py` y las lecturas que se hacen de
    ella. Son datos que anotas, no código que completar.
  * **Parte B — Las cinco funciones.** Cada una tiene una especificación exacta
    en su docstring y el autograder `grader.py` la revisa al pie de la letra.

Completa solo los bloques marcados con `# BEGIN_TU_CODIGO` /
`# END_TU_CODIGO` y no cambies las firmas ni los nombres de las constantes.
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ##########################################################################
# ##########################################################################
# ##                                                                      ##
# ##   PARTE A — LO QUE MUESTRA TU ESTUDIO                                ##
# ##                                                                      ##
# ##   Se llena DESPUÉS de completar la Parte B y de correr               ##
# ##   `python experimentos.py` (la corrida definitiva, sin --rapido).    ##
# ##                                                                      ##
# ##########################################################################
# ##########################################################################

############################################################
# 0. La tabla comparativa
#
# `experimentos.py` imprime esta tabla ya escrita como código Python y deja
# una copia en `resultados/tabla_comparativa.txt`. Cópiala y pégala acá tal
# cual: es una lista de diccionarios, uno por configuración probada, con
# estas nueve claves:
#
#   {"experimento": "ejemplo", "lambda_l2": 0.0, "p_dropout": 0.0,
#    "batchnorm": "no", "planificador": "constante", "epocas": 120,
#    "acc_ent": 0.1234, "acc_val": 0.1234, "brecha": 0.1234},
#
# `batchnorm` es "si" o "no"; `planificador` es "constante", "escalonado" o
# "coseno"; el resto son números. La clave `epocas` deja constancia de con
# cuántas épocas se corrió cada fila: una tabla generada con `--rapido` mide
# otra cosa y el corrector la rechaza.
############################################################

# BEGIN_TU_CODIGO
TABLA_COMPARATIVA = [
    {"experimento": "base", "lambda_l2": 0.0, "p_dropout": 0.0,
     "batchnorm": "no", "planificador": "constante", "epocas": 120,
     "acc_ent": 1.0, "acc_val": 0.667, "brecha": 0.332},
    {"experimento": "l2_1e-04", "lambda_l2": 0.0001, "p_dropout": 0.0,
     "batchnorm": "no", "planificador": "constante", "epocas": 120,
     "acc_ent": 1.0, "acc_val": 0.667, "brecha": 0.3335},
    {"experimento": "l2_1e-03", "lambda_l2": 0.001, "p_dropout": 0.0,
     "batchnorm": "no", "planificador": "constante", "epocas": 120,
     "acc_ent": 1.0, "acc_val": 0.6713, "brecha": 0.3281},
    {"experimento": "l2_1e-02", "lambda_l2": 0.01, "p_dropout": 0.0,
     "batchnorm": "no", "planificador": "constante", "epocas": 120,
     "acc_ent": 0.965, "acc_val": 0.6823, "brecha": 0.2826},
    {"experimento": "l2_5e-02", "lambda_l2": 0.05, "p_dropout": 0.0,
     "batchnorm": "no", "planificador": "constante", "epocas": 120,
     "acc_ent": 0.7317, "acc_val": 0.8417, "brecha": -0.1088},
    {"experimento": "l2_1e-01", "lambda_l2": 0.1, "p_dropout": 0.0,
     "batchnorm": "no", "planificador": "constante", "epocas": 120,
     "acc_ent": 0.495, "acc_val": 0.4907, "brecha": 0.0051},
    {"experimento": "l2_2e-01", "lambda_l2": 0.2, "p_dropout": 0.0,
     "batchnorm": "no", "planificador": "constante", "epocas": 120,
     "acc_ent": 0.2867, "acc_val": 0.259, "brecha": 0.0279},
    {"experimento": "dropout_0.2", "lambda_l2": 0.0, "p_dropout": 0.2,
     "batchnorm": "no", "planificador": "constante", "epocas": 120,
     "acc_ent": 1.0, "acc_val": 0.6557, "brecha": 0.3454},
    {"experimento": "dropout_0.5", "lambda_l2": 0.0, "p_dropout": 0.5,
     "batchnorm": "no", "planificador": "constante", "epocas": 120,
     "acc_ent": 0.9567, "acc_val": 0.6643, "brecha": 0.3047},
    {"experimento": "batchnorm", "lambda_l2": 0.0, "p_dropout": 0.0,
     "batchnorm": "si", "planificador": "constante", "epocas": 120,
     "acc_ent": 1.0, "acc_val": 0.5523, "brecha": 0.4308},
    {"experimento": "batchnorm_dropout_0.5", "lambda_l2": 0.0, "p_dropout": 0.5,
     "batchnorm": "si", "planificador": "constante", "epocas": 120,
     "acc_ent": 0.9183, "acc_val": 0.666, "brecha": 0.2386},
    {"experimento": "l2mejor_escalonado", "lambda_l2": 0.05, "p_dropout": 0.0,
     "batchnorm": "no", "planificador": "escalonado", "epocas": 120,
     "acc_ent": 0.7367, "acc_val": 0.8517, "brecha": -0.1157},
    {"experimento": "l2mejor_coseno", "lambda_l2": 0.05, "p_dropout": 0.0,
     "batchnorm": "no", "planificador": "coseno", "epocas": 120,
     "acc_ent": 0.7383, "acc_val": 0.8513, "brecha": -0.113},
    {"experimento": "combinacion", "lambda_l2": 0.05, "p_dropout": 0.3,
     "batchnorm": "si", "planificador": "escalonado", "epocas": 120,
     "acc_ent": 0.8367, "acc_val": 0.7247, "brecha": 0.124},
]
# END_TU_CODIGO


############################################################
# 1. Sobreajuste de referencia (fila «base» de la tabla)
############################################################

# Exactitud de validación de la corrida «base», sin regularización de ningún
# tipo.
# BEGIN_TU_CODIGO
BASE_ACC_VAL = 0.667
# END_TU_CODIGO

# Brecha (acc_ent - acc_val) de esa misma corrida «base».
# BEGIN_TU_CODIGO
BASE_BRECHA = 0.332
# END_TU_CODIGO


############################################################
# 2. Barrido de regularización L2
#
# «Corridas del barrido» son las filas con lambda_l2 > 0, sin dropout, sin
# normalización por lotes y con planificador constante.
############################################################

# Valor de lambda del barrido que consiguió la mayor exactitud de validación.
# BEGIN_TU_CODIGO
MEJOR_LAMBDA = 0.05
# END_TU_CODIGO

# Exactitud de validación de la corrida del barrido con el lambda MÁS GRANDE
# (la del extremo derecho de la curva).
# BEGIN_TU_CODIGO
ACC_VAL_LAMBDA_MAYOR = 0.259
# END_TU_CODIGO


############################################################
# 3. Dropout
#
# Escala de alternativas, usada también en la sección 4. Comparando la
# exactitud de validación de una configuración contra la de su referencia:
#
#   "a"  la mejora en más de 0,02
#   "b"  la deja prácticamente igual (cambio de a lo más 0,02, hacia arriba
#        o hacia abajo)
#   "c"  la empeora en más de 0,02
############################################################

# La MEJOR de las corridas de dropout solo (sin L2 y sin normalización por
# lotes), comparada contra la corrida «base».
# BEGIN_TU_CODIGO
EFECTO_DROPOUT = "b"
# END_TU_CODIGO


############################################################
# 4. Normalización por lotes
############################################################

# La corrida con normalización por lotes sola (sin L2 y sin dropout),
# comparada contra la corrida «base».
# BEGIN_TU_CODIGO
EFECTO_BATCHNORM = "c"
# END_TU_CODIGO

# La corrida con normalización por lotes MÁS dropout, comparada contra la
# corrida con normalización por lotes sola.
# BEGIN_TU_CODIGO
EFECTO_BATCHNORM_MAS_DROPOUT = "a"
# END_TU_CODIGO


############################################################
# 5. Planificadores de tasa de aprendizaje
############################################################

# Cuánta exactitud de validación agregó el mejor de los dos planificadores
# sobre la corrida de L2 con MEJOR_LAMBDA y tasa constante. Es una resta:
#   acc_val(mejor planificador) - acc_val(mejor lambda con tasa constante).
# Puede salir negativa; si sale negativa, se escribe con signo.
# BEGIN_TU_CODIGO
GANANCIA_PLANIFICADOR = 0.01
# END_TU_CODIGO


############################################################
# 6. Configuración ganadora
############################################################

# Nombre exacto (clave «experimento» de la tabla) de la configuración que
# gana al aplicar sobre TODAS las filas el criterio del Problema 5: mayor
# exactitud de validación, empates dentro de 0,005 resueltos por la menor
# magnitud de brecha, y el resto por orden de aparición.
# BEGIN_TU_CODIGO
EXPERIMENTO_GANADOR = "l2mejor_coseno"
# END_TU_CODIGO


# ##########################################################################
# ##########################################################################
# ##                                                                      ##
# ##   PARTE B — LAS CINCO FUNCIONES                                      ##
# ##                                                                      ##
# ##########################################################################
# ##########################################################################

# --------------------------------------------------------------------------
# Problemas 1 y 2 — la red del estudio y su optimizador
# --------------------------------------------------------------------------
def construir_modelo(
    dim_entrada: int,
    n_clases: int,
    oculto: int = 128,
    p_dropout: float = 0.0,
    usar_batchnorm: bool = False,
) -> nn.Sequential:
    """Construye el perceptrón multicapa del estudio como un `nn.Sequential`.

    El orden de las capas debe ser EXACTAMENTE este (los corchetes indican
    capas que solo aparecen si el interruptor correspondiente está activo):

        Linear(dim_entrada, oculto)
        [BatchNorm1d(oculto)   si usar_batchnorm]
        ReLU()
        [Dropout(p_dropout)    si p_dropout > 0]
        Linear(oculto, oculto)
        [BatchNorm1d(oculto)   si usar_batchnorm]
        ReLU()
        [Dropout(p_dropout)    si p_dropout > 0]
        Linear(oculto, n_clases)

    La última capa entrega puntajes sin normalizar (logits): la función de
    pérdida `nn.CrossEntropyLoss` aplica la softmax internamente, así que no
    hay que agregarla acá.

    Args:
        dim_entrada: cantidad de características de entrada.
        n_clases: cantidad de clases de salida.
        oculto: neuronas por capa oculta.
        p_dropout: probabilidad de apagado. Si es 0, no se agrega `Dropout`.
        usar_batchnorm: si es True, se agrega `BatchNorm1d` DESPUÉS de cada
            capa lineal oculta y ANTES de la activación.

    Returns:
        Un `nn.Sequential` con las capas en el orden indicado.
    """
    # BEGIN_TU_CODIGO
    capas: list[nn.Module] = [nn.Linear(dim_entrada, oculto)]
    if usar_batchnorm:
        capas.append(nn.BatchNorm1d(oculto))
    capas.append(nn.ReLU())
    if p_dropout > 0:
        capas.append(nn.Dropout(p_dropout))

    capas.append(nn.Linear(oculto, oculto))
    if usar_batchnorm:
        capas.append(nn.BatchNorm1d(oculto))
    capas.append(nn.ReLU())
    if p_dropout > 0:
        capas.append(nn.Dropout(p_dropout))

    capas.append(nn.Linear(oculto, n_clases))
    return nn.Sequential(*capas)
    # END_TU_CODIGO


def crear_optimizador(
    modelo: nn.Module,
    tasa_aprendizaje: float = 0.03,
    lambda_l2: float = 0.0,
) -> torch.optim.Optimizer:
    """Devuelve un optimizador SGD con impulso (momentum) y regularización L2.

    Debe ser `torch.optim.SGD` sobre TODOS los parámetros del modelo, con:

      * `lr = tasa_aprendizaje`
      * `momentum = 0.9`
      * `weight_decay = lambda_l2`

    Recuerda lo visto en el curso: `weight_decay` es exactamente el término que
    agrega `lambda * w` al gradiente, es decir, la penalización
    `(lambda/2) * ||w||^2` sobre la pérdida.
    """
    # BEGIN_TU_CODIGO
    return torch.optim.SGD(
        modelo.parameters(),
        lr=tasa_aprendizaje,
        momentum=0.9,
        weight_decay=lambda_l2,
    )
    # END_TU_CODIGO


# --------------------------------------------------------------------------
# Problema 3 — planificadores de tasa de aprendizaje
# --------------------------------------------------------------------------
def crear_planificador(optimizador: torch.optim.Optimizer, tipo: str, epocas: int):
    """Devuelve el planificador de tasa de aprendizaje pedido.

    Se llama `planificador.step()` una vez al final de cada época.

    Tipos admitidos:

      * `"constante"`: devuelve `None` (la tasa no cambia nunca).
      * `"escalonado"`: `torch.optim.lr_scheduler.StepLR` con
        `step_size = max(1, epocas // 3)` y `gamma = 0.1`. Es decir, la tasa se
        divide por diez tres veces a lo largo del entrenamiento.
      * `"coseno"`: `torch.optim.lr_scheduler.CosineAnnealingLR` con
        `T_max = epocas` y `eta_min = 0.0`. La tasa baja siguiendo medio ciclo
        de coseno, desde su valor inicial hasta cero.

    Cualquier otro valor de `tipo` debe levantar `ValueError`.
    """
    # BEGIN_TU_CODIGO
    if tipo == "constante":
        return None
    if tipo == "escalonado":
        return torch.optim.lr_scheduler.StepLR(
            optimizador,
            step_size=max(1, epocas // 3),
            gamma=0.1,
        )
    if tipo == "coseno":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizador,
            T_max=epocas,
            eta_min=0.0,
        )
    raise ValueError(f"Tipo de planificador no admitido: {tipo!r}")
    # END_TU_CODIGO


# --------------------------------------------------------------------------
# Problemas 4 y 5 — medición de la brecha y comparación
# --------------------------------------------------------------------------
def brecha(historia: dict, ultimas: int = 5) -> float:
    """Brecha entre entrenamiento y validación al final del entrenamiento.

    Se define como el promedio de `acc_ent[e] - acc_val[e]` sobre las últimas
    `ultimas` épocas de la historia. Promediar las últimas épocas, en vez de
    mirar solo la última, evita que el resultado dependa del ruido de una sola
    medición.

    Si la historia tiene menos de `ultimas` épocas, se usan todas las que haya.

    Args:
        historia: diccionario devuelto por `util.entrenar`, con las listas
            `acc_ent` y `acc_val`.
        ultimas: cantidad de épocas finales a promediar (debe ser >= 1).

    Returns:
        La brecha promedio, como `float`. Un valor positivo grande indica
        sobreajuste; un valor cercano a cero (o negativo) indica que el modelo
        generaliza tan bien como se ajusta.
    """
    if ultimas < 1:
        raise ValueError("`ultimas` debe ser al menos 1")
    # BEGIN_TU_CODIGO
    ent = historia["acc_ent"][-ultimas:]
    val = historia["acc_val"][-ultimas:]
    if len(ent) == 0:
        raise ValueError("La historia no contiene épocas")
    diferencias = [float(a) - float(b) for a, b in zip(ent, val)]
    return float(sum(diferencias) / len(diferencias))
    # END_TU_CODIGO


def mejor_configuracion(filas: list[dict], tolerancia: float = 0.005) -> dict:
    """Elige la mejor configuración de la tabla comparativa.

    Criterio, en este orden:

      1. Se toma la mayor exactitud de validación observada, `mejor_acc`.
      2. Son candidatas todas las filas con
         `acc_val >= mejor_acc - tolerancia`. Diferencias tan pequeñas no son
         distinguibles del ruido experimental, así que no deciden nada.
      3. Entre las candidatas gana la de MENOR magnitud de brecha, es decir la
         de menor `abs(brecha)`: a igual exactitud de validación, preferimos el
         modelo cuyo comportamiento en entrenamiento y en validación coincide.
      4. Si aún hay empate exacto, gana la que aparece primero en `filas`.

    Args:
        filas: lista de diccionarios con al menos las claves `acc_val` y
            `brecha` (valores numéricos).
        tolerancia: holgura en exactitud de validación para considerar
            equivalentes dos configuraciones.

    Returns:
        El mismo diccionario ganador que venía en `filas` (no una copia).

    Raises:
        ValueError: si `filas` está vacía.
    """
    # BEGIN_TU_CODIGO
    if not filas:
        raise ValueError("`filas` no puede estar vacía")
    mejor_acc = max(float(f["acc_val"]) for f in filas)
    umbral = mejor_acc - float(tolerancia) - 1e-12
    candidatas = [f for f in filas if float(f["acc_val"]) >= umbral]
    return min(candidatas, key=lambda f: abs(float(f["brecha"])))
    # END_TU_CODIGO
