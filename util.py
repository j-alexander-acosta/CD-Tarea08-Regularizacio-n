"""Utilidades de la tarea de regularización.

Este módulo entrega todo lo que NO se evalúa: la generación del conjunto de
datos sintético, el bucle de entrenamiento, el cálculo de exactitud y las
funciones de reporte (la tabla y los gráficos). No hay nada que completar acá.

El conjunto de datos se genera localmente con `numpy`: no se descarga nada
desde internet, así que la tarea corre sin conexión.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin ventana: obligatorio en los PC del laboratorio

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

# --------------------------------------------------------------------------
# Configuración global del estudio experimental
# --------------------------------------------------------------------------
DIM = 30                 # cantidad de sensores (dimensión de la entrada)
N_CLASES = 4             # cantidad de regímenes de operación (clases)
N_ENTRENAMIENTO = 600    # conjunto de entrenamiento deliberadamente pequeño
N_VALIDACION = 3000      # conjunto de validación grande y con etiquetas limpias
RUIDO_ETIQUETA = 0.20    # 20 % de las etiquetas de entrenamiento están mal
OCULTO = 128             # neuronas por capa oculta
EPOCAS = 120
TAM_LOTE = 32
TASA_APRENDIZAJE = 0.03
SEMILLA = 20260

CARPETA_RESULTADOS = Path(__file__).resolve().parent / "resultados"

COLUMNAS = [
    "experimento",
    "lambda_l2",
    "p_dropout",
    "batchnorm",
    "planificador",
    # Deja constancia de con cuántas épocas se corrió cada fila: una tabla
    # generada con `experimentos.py --rapido` mide otra cosa y no sirve como
    # entrega. El autograder revisa esta clave.
    "epocas",
    "acc_ent",
    "acc_val",
    "brecha",
]


@dataclass
class Datos:
    """Conjuntos de entrenamiento y validación ya normalizados."""

    X_ent: torch.Tensor
    y_ent: torch.Tensor
    X_val: torch.Tensor
    y_val: torch.Tensor

    @property
    def dim(self) -> int:
        return int(self.X_ent.shape[1])

    @property
    def n_clases(self) -> int:
        return int(self.y_ent.max().item()) + 1


def fijar_semilla(semilla: int = SEMILLA) -> None:
    """Fija las semillas de numpy y torch para que los experimentos se repitan."""
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    os.environ["PYTHONHASHSEED"] = str(semilla)


def generar_datos(
    n_entrenamiento: int = N_ENTRENAMIENTO,
    n_validacion: int = N_VALIDACION,
    dim: int = DIM,
    amplitud: float = 6.0,
    sigma: float = 1.0,
    radio: float = 1.3,
    margen: float = 0.18,
    ruido_etiqueta: float = RUIDO_ETIQUETA,
    semilla: int = SEMILLA,
) -> Datos:
    """Genera el conjunto sintético «monitoreo de una planta».

    La historia: una planta tiene `dim` sensores, pero el régimen de operación
    real depende solo de dos variables latentes que nadie mide directamente.
    Cada observación es una mezcla lineal aleatoria de esas dos variables más
    ruido gaussiano independiente en cada sensor. La clase se define con una
    regla NO lineal sobre las dos variables latentes (signo del producto y
    radio), de modo que un modelo lineal no basta.

    Además, el 20 % de las etiquetas del conjunto de ENTRENAMIENTO viene mal
    anotado (algo perfectamente normal en datos industriales). Las etiquetas de
    validación están limpias. Esa asimetría es la que vuelve visible el
    sobreajuste: memorizar las etiquetas malas cuesta exactitud de validación.
    """
    rng = np.random.default_rng(semilla)
    # Subespacio de dos dimensiones donde vive la señal, elegido al azar.
    Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    base = Q[:, :2]

    def muestrear(n: int):
        zetas, etiquetas = [], []
        while len(zetas) < n:
            z = rng.normal(size=2)
            r = float(np.linalg.norm(z))
            # Se descartan los puntos pegados a la frontera: así el problema
            # tiene una solución casi perfecta y la brecha que midamos viene
            # del sobreajuste, no de un límite intrínseco de la tarea.
            if abs(r - radio) < margen or abs(z[0]) < margen or abs(z[1]) < margen:
                continue
            zetas.append(z)
            etiquetas.append(2 * int(z[0] * z[1] > 0) + int(r > radio))
        z = np.asarray(zetas)
        y = np.asarray(etiquetas)
        X = amplitud * z @ base.T + rng.normal(0.0, sigma, size=(n, dim))
        return X.astype(np.float32), y.astype(np.int64)

    X_ent, y_ent = muestrear(n_entrenamiento)
    X_val, y_val = muestrear(n_validacion)

    if ruido_etiqueta > 0:
        k = int(ruido_etiqueta * len(y_ent))
        idx = rng.choice(len(y_ent), size=k, replace=False)
        y_ent[idx] = (y_ent[idx] + rng.integers(1, N_CLASES, size=k)) % N_CLASES

    # Normalización por característica, calculada SOLO con el entrenamiento.
    mu = X_ent.mean(axis=0)
    sd = X_ent.std(axis=0) + 1e-8
    X_ent = (X_ent - mu) / sd
    X_val = (X_val - mu) / sd

    return Datos(
        torch.as_tensor(X_ent),
        torch.as_tensor(y_ent),
        torch.as_tensor(X_val),
        torch.as_tensor(y_val),
    )


@torch.no_grad()
def exactitud(modelo: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """Exactitud del modelo en modo evaluación (dropout y BN desactivados)."""
    modelo.eval()
    return float((modelo(X).argmax(dim=1) == y).float().mean().item())


def entrenar(
    modelo: nn.Module,
    optimizador: torch.optim.Optimizer,
    planificador,
    datos: Datos,
    epocas: int = EPOCAS,
    tam_lote: int = TAM_LOTE,
    semilla: int = SEMILLA,
) -> dict:
    """Entrena por mini-lotes y devuelve la historia época a época.

    La historia es un diccionario con las listas `epoca`, `perdida_ent`,
    `acc_ent`, `acc_val` y `lr` (la tasa de aprendizaje usada en esa época).
    """
    criterio = nn.CrossEntropyLoss()
    generador = torch.Generator().manual_seed(semilla)
    historia = {"epoca": [], "perdida_ent": [], "acc_ent": [], "acc_val": [], "lr": []}
    n = int(datos.X_ent.shape[0])

    for epoca in range(1, epocas + 1):
        modelo.train()
        orden = torch.randperm(n, generator=generador)
        acumulada, vistos = 0.0, 0
        for i in range(0, n, tam_lote):
            indices = orden[i : i + tam_lote]
            if len(indices) < 2:
                continue  # un lote de 1 rompe la normalización por lotes
            optimizador.zero_grad()
            perdida = criterio(modelo(datos.X_ent[indices]), datos.y_ent[indices])
            perdida.backward()
            optimizador.step()
            acumulada += float(perdida.item()) * len(indices)
            vistos += len(indices)

        lr_actual = float(optimizador.param_groups[0]["lr"])
        if planificador is not None:
            planificador.step()

        historia["epoca"].append(epoca)
        historia["perdida_ent"].append(acumulada / max(vistos, 1))
        historia["acc_ent"].append(exactitud(modelo, datos.X_ent, datos.y_ent))
        historia["acc_val"].append(exactitud(modelo, datos.X_val, datos.y_val))
        historia["lr"].append(lr_actual)

    return historia


# --------------------------------------------------------------------------
# Reportes
# --------------------------------------------------------------------------
def tabla_como_python(filas: list[dict]) -> str:
    """Devuelve la tabla comparativa escrita como código Python.

    La salida es la asignación completa de `TABLA_COMPARATIVA`, lista para
    pegarse en la Parte A de `submission.py` sin editar ni una coma.
    """
    def valor(x) -> str:
        if isinstance(x, str):
            return f'"{x}"'
        if isinstance(x, bool):
            return '"si"' if x else '"no"'
        if isinstance(x, int):
            return str(x)
        return repr(round(float(x), 4))

    lineas = ["TABLA_COMPARATIVA = ["]
    # Tres claves por línea: entra en el ancho de una pantalla y se lee.
    for fila in filas:
        campos = [f'"{c}": {valor(fila.get(c, ""))}' for c in COLUMNAS]
        bloques = [", ".join(campos[i : i + 3]) for i in range(0, len(campos), 3)]
        lineas.append("    {" + bloques[0] + ",")
        for bloque in bloques[1:-1]:
            lineas.append("     " + bloque + ",")
        lineas.append("     " + bloques[-1] + "},")
    lineas.append("]")
    return "\n".join(lineas) + "\n"


def guardar_texto(contenido: str, ruta: Path) -> Path:
    """Escribe `contenido` en `ruta`, creando la carpeta si hace falta."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(contenido, encoding="utf-8")
    return ruta


def graficar_curvas(historias: dict[str, dict], ruta: Path, titulo: str) -> Path:
    """Grafica exactitud de entrenamiento (punteada) y validación (continua)."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for nombre, historia in historias.items():
        linea, = ax.plot(historia["epoca"], historia["acc_val"], label=f"{nombre} (val)")
        ax.plot(
            historia["epoca"],
            historia["acc_ent"],
            linestyle="--",
            alpha=0.6,
            color=linea.get_color(),
            label=f"{nombre} (ent)",
        )
    ax.set_xlabel("época")
    ax.set_ylabel("exactitud")
    ax.set_title(titulo)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)
    return ruta


def graficar_barrido(
    lambdas: list[float],
    acc_ent: list[float],
    acc_val: list[float],
    brechas: list[float],
    ruta: Path,
) -> Path:
    """Dos paneles: exactitudes y brecha en función de lambda (eje logarítmico)."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    # lambda = 0 no cabe en un eje logarítmico: se dibuja una década más abajo.
    positivos = [x for x in lambdas if x > 0]
    piso = min(positivos) / 10 if positivos else 1e-6
    xs = [x if x > 0 else piso for x in lambdas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    ax1.semilogx(xs, acc_ent, "o--", label="entrenamiento")
    ax1.semilogx(xs, acc_val, "s-", label="validación")
    ax1.set_xlabel(r"$\lambda$ (0 se dibuja en el extremo izquierdo)")
    ax1.set_ylabel("exactitud")
    ax1.set_title("Exactitud vs. regularización L2")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=9)

    ax2.semilogx(xs, brechas, "d-", color="tab:red")
    ax2.axhline(0.0, color="gray", linewidth=0.8)
    ax2.set_xlabel(r"$\lambda$ (0 se dibuja en el extremo izquierdo)")
    ax2.set_ylabel("brecha (ent - val)")
    ax2.set_title("Brecha vs. regularización L2")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)
    return ruta


def graficar_tasas(historias: dict[str, dict], ruta: Path) -> Path:
    """Grafica la trayectoria de la tasa de aprendizaje de cada planificador."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for nombre, historia in historias.items():
        ax.plot(historia["epoca"], historia["lr"], label=nombre)
    ax.set_xlabel("época")
    ax.set_ylabel("tasa de aprendizaje")
    ax.set_title("Planificadores de tasa de aprendizaje")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)
    return ruta

