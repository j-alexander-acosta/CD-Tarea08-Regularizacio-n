# Tarea: Regularización

Ciencia de Datos — Universidad Católica del Norte

## Contenido de la carpeta

| Archivo | Para qué sirve |
|---|---|
| `enunciado.pdf` | El enunciado completo. Léelo primero. |
| `submission.py` | **El único archivo que se entrega.** Trae la Parte A (la tabla del estudio y sus nueve lecturas) y la Parte B (las cinco funciones). |
| `experimentos.py` | Corre el estudio completo e imprime la tabla lista para pegar. |
| `util.py` | Datos sintéticos, bucle de entrenamiento y gráficos. No se toca. |
| `grader.py` | Autograder. Corre sin conexión y revisa 60 de los 100 puntos. |
| `requirements.txt` | Dependencias (`torch`, `numpy`, `matplotlib`). |
| `resultados/` | Acá quedan los cuatro gráficos y una copia de la tabla. No se entrega. |

## Antes de empezar

`COMO-TRABAJAR.pdf` trae las instrucciones generales: qué instalar, cómo abrir
una terminal en esta carpeta, qué significa el puntaje del corrector y los
errores más frecuentes. Sirve para todas las tareas del curso.

Un detalle que conviene saber de entrada: en Windows el intérprete se llama
`python` (o `py`), y en Linux y macOS suele ser `python3`. Los comandos de acá
usan `python`: si tu sistema responde «command not found», prueba con
`python3`.

## Cómo trabajar

```bash
python grader.py            # ve qué falta (al principio falla todo)
# ... completa la Parte B de submission.py: las cinco funciones ...
python experimentos.py --rapido   # prueba corta mientras depuras
python experimentos.py            # corrida definitiva
# ... pega la tabla que imprime en la Parte A de submission.py y, mirando
#     esa tabla y los gráficos de resultados/, completa las nueve lecturas ...
python grader.py            # debería quedar en 60/60
```

`--rapido` corre con muy pocas épocas: sirve para comprobar que el código anda,
pero sus números **no son** los del estudio (con tan pocas épocas la red todavía
no alcanza a sobreajustar y varias lecturas salen al revés). La tabla guarda una
clave `epocas` y el autograder la revisa, así que la tabla que entregues tiene
que venir de la corrida definitiva.

Todo el conjunto de datos se genera localmente con `numpy`: no se descarga
nada, así que la tarea funciona igual sin conexión a internet.

## Qué entregar

Un solo archivo: **`submission.py`**, por Campus Virtual. Nada más: ni la
carpeta `resultados/`, ni los gráficos, ni un `.zip`.

Los cuatro gráficos se siguen pidiendo como trabajo tuyo (son la forma de
leer el estudio y decidir las respuestas), pero no se entregan ni se puntúan:
lo que se corrige del estudio son la tabla y las nueve lecturas de la Parte A.

El `grader.py` que viene con la tarea comprueba una parte del puntaje: llegar
a su total completo es condición necesaria y no suficiente, porque la nota la
pone el corrector del curso, que corre esas mismas pruebas más otras sobre lo
mismo. Nada se revisa a mano.

El corrector del curso contrasta además tu `TABLA_COMPARATIVA` con la corrida
del estudio: tiene que traer las mismas configuraciones y números compatibles
con los de esa corrida. Que los decimales se muevan un poco de una máquina a
otra está contemplado; una tabla escrita a mano, no. Las nueve lecturas se
revisan sobre esa misma tabla.
