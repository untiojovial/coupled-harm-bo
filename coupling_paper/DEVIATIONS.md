# Desviaciones del protocolo congelado

Registro de todo cambio posterior al commit de congelación de `PROTOCOL.md`. Cada entrada debe indicar la fecha, qué cambia, el motivo y qué resultados quedan afectados (estos pasan a ser no confirmatorios).

Commit de congelación: `e6e50f3` (28-11-2026). Huellas del código congelado en `study/FROZEN_CODE.sha256`; comprobar con `sha256sum -c study/FROZEN_CODE.sha256` desde `coupling_paper/`.

*Sin desviaciones hasta la fecha.*

## Fase 4

Commit de congelación de `PROTOCOL4.md`: `f04aaa6` (29-11-2026). Huellas en `phase4/FROZEN_CODE4.sha256`; comprobar con `sha256sum -c phase4/FROZEN_CODE4.sha256` desde `coupling_paper/`.

Antes de congelar se cambió la regla de niveles del borrador. Ese cambio está documentado en `PROTOCOL4.md` §4 y no es una desviación.

**Fase 4 cerrada sin desviaciones.** Todas las etapas (suite, rama real, mundo global y análisis) se ejecutaron con el código congelado, tras comprobar las huellas.

Hay un único análisis añadido después de ver los datos: `phase4/exploratory_m.py`. Trata la utilidad del lema de M como diagnóstico, con un criterio de refutación fijado antes de ver los datos de la fase 4. Está fuera del código congelado, se etiqueta como exploratorio en `FASE4_RESULTADOS.md` §3 y no modifica ningún resultado preregistrado.

## Fase 5

Commit de congelación de `PROTOCOL5.md`: el que introduce `phase5/FROZEN_CODE5.sha256` (29-11-2026). Comprobar con `sha256sum -c phase5/FROZEN_CODE5.sha256` desde `coupling_paper/`.

`PROTOCOL5.md` §9 documenta los cambios de diseño anteriores a la congelación, decididos con el piloto: la equivalencia S1 frente a LP-12 y las 50 réplicas de LP en los árboles. No son desviaciones.

### D5-1. Cola de la banda de Bernstein en la validación exacta V1 (29-11-2026)

**Qué ocurrió.** `band.bernstein_band(counts, n, gamma)` reparte γ como `gamma / (2 * len(counts))`. Con un vector de 12 recuentos, `len` vale q + 1 y la cola es γ/(2(q+1)) = γ/24, como fija `PROTOCOL5.md` §3. Pero `trees.evaluate` le pasa la matriz de recuentos de todos los experimentos a la vez, de forma (2.000, q + 1). Entonces `len` vale 2.000 y la cola resulta γ/4.000 en lugar de γ/(2(q+1)).

Así, la V1 confirmatoria (`results/phase5/confirmatory/trees.json`, generada con el código congelado) **no validó la banda del protocolo**, sino una mucho más ancha. Lo mismo pasó con los árboles del piloto (`results/phase5/pilot/trees_dev.json`).

**Cómo se detectó.** Al preparar el informe, después de ver la V1 confirmatoria y antes de ver el análisis final de P3. Los casos *low* (h < 0,03 con α = 0,10) tenían longitud decidible 0 incluso con $n_k$ = 100, lo que es incompatible con la banda del protocolo. La comprobación en `low_1` con 5 experimentos y la cola correcta dio ℓ = 0,68 en el primero.

**Qué no está afectado.** En los datos reales (`analysis5.per_curve`) los recuentos son un vector de 12 y la cola es la correcta. B2, B3, S1, el resto de secundarios en P1 y P3, la PRG y las mallas protegidas, LP-12 y DKW en los árboles no cambian. Esto se comprueba: el resumen de P1 y P3 tiene que salir idéntico al ejecutar el análisis con el código corregido. Ninguna decisión de diseño del piloto dependía de las longitudes de Bernstein en los árboles (§9: S1 y las 50 réplicas de LP salen de los datos reales y de los tiempos).

**Corrección.** En `band.py`, `len(counts)` pasa a ser `counts.shape[-1]`. Para un vector es lo mismo, y para la matriz da q + 1. No se toca ningún otro archivo congelado.
- `phase5/FROZEN_CODE5.sha256` se actualiza con la nueva huella de `band.py`; la original está en el commit `48f5ac2`.
- La salida original de la V1 se conserva como `trees_asfrozen.json`, y el análisis congelado como `analysis5_asfrozen.json`.
- Con el código corregido se reejecutan `validate_trees.py` (misma etiqueta, mismas semillas y mismos recuentos; solo cambia la cola) y `analysis5.py`, con `run_phase5.sh` sin cambios.

**Estatus.** El código congelado tenía un error, así que la V1 corregida es una reejecución de la prueba preregistrada sobre la banda que el protocolo definía, no una prueba nueva. Por transparencia se reportan las dos versiones, y la V1 corregida se etiqueta como afectada por D5-1. Esta entrada se registra antes de generar los datos corregidos.

**Resultado** (posterior al registro).
- La V1 corregida no se refuta: la descobertura máxima de la curva es 0,035, la de los coeficientes 0,048, y el p de Holm vale 1 en las 54 pruebas.
- La ℓ media de Bernstein en los árboles pasa de 0,165 a 0,309.
- Comprobación hecha: el análisis con el código corregido coincide campo a campo con el congelado en P1, P3, R1, R2, la PRG y las 452 curvas. Solo cambia V1.

**Fase 5 cerrada con una desviación (D5-1).** Hay además un análisis añadido después de ver los datos: `phase5/exploratory5.py`, con tres partes:
- los cruces frente a los cambios estrictos de la fase 3, con su dirección;
- la PRG frente a la frontera siempre/nunca;
- el diagnóstico de LP-12 en `interior_3`.

Está fuera del código congelado, se etiqueta como exploratorio en `FASE5_RESULTADOS.md` y no modifica ningún resultado preregistrado.

## Fase 5c

Commit de congelación de `PROTOCOL5C.md`: el que introduce `phase5c/FROZEN_CODE5C.sha256` (29-11-2026). Comprobar con `sha256sum -c phase5c/FROZEN_CODE5C.sha256` desde `coupling_paper/`.

`PROTOCOL5C.md` §9 documenta los cambios anteriores a la congelación decididos con el piloto: el tamaño mínimo por estrato y el orden mezcla > πBO, ambos secundarios. No son desviaciones.

**Fase 5c cerrada sin desviaciones.** Todos los bloques se ejecutaron con las huellas comprobadas y con el código congelado sin cambios. Las comprobaciones internas pasaron:
- reproducción de la fase 3 en los 226 datasets;
- placebo con ρ = 1;
- ejecutor cronológico de `band30`.

El script `phase5c/exploratory5c.py` (X1–X4) está fuera del código congelado, se etiqueta como exploratorio en `FASE5C_RESULTADOS.md` y no modifica ningún resultado preregistrado.
