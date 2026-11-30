# Fase 2a: corpus de datasets reales

28-11-2026. Manifiestos: `results/corpus_manifest.json` (clasificación) y `results/corpus_manifest_regression.json`. Los datos descargados y procesados **no se redistribuyen** en el repositorio. Cada entrada del manifiesto permite volver a obtenerlos y verificarlos.

## Acceso

- **OpenML.** Los datos se descargan en Parquet desde `data.openml.org`, guardando su sha256. Si falla, se usa el ARFF de la API, verificado contra el md5 que publica OpenML.
- **PMLB.** Se descarga del almacenamiento LFS de GitHub (`media.githubusercontent.com`). Cada fichero se verifica contra el sha256 de su puntero LFS.

## Fuentes

| Tipo | Suites |
|---|---|
| Clasificación | OpenML-CC18 (study 99), OpenML100 (14), OpenML100-friendly (225), AutoML Benchmark (271, 218), Grinsztajn et al. (334, 337), TabZilla-hard (379), TabArena-v0.1 (457), PMLB |
| Regresión | OpenML-CTR23 (353), AMLB regresión (269), Grinsztajn regresión (335, 336), TabArena-v0.1, PMLB |

## Reglas

Todas están fijadas antes de calcular cualquier resultado HPO y dependen solo de metadatos o del contenido del dataset.

1. **Elegibilidad:**
   - 150–200.000 filas y ≤ 500 variables;
   - en clasificación, 2–30 clases y clase minoritaria ≥ 15 (≥ 10 tras el submuestreo);
   - en regresión, ≥ 10 valores distintos del objetivo;
   - en PMLB se excluyen `_deprecated_*`, GAMETES, Feynman y Strogatz.
2. **Procesado:**
   - se eliminan las filas sin objetivo;
   - imputación con mediana o moda;
   - one-hot para categóricas con ≤ 10 niveles, códigos ordinales en otro caso;
   - submuestreo a 2.000 filas (estratificado en clasificación), con semilla derivada de la clave del dataset.
3. **Duplicados.** La unidad de inferencia es el dataset, así que la regla es conservadora: puede fusionar dos datasets distintos, pero nunca cuenta dos veces el mismo. Hay duplicado si se cumple cualquiera de estas condiciones:
   - el mismo nombre normalizado, sin el prefijo numérico de PMLB;
   - la misma familia de nombre con n a ±2 %;
   - las mismas proporciones de clase (o cuantiles del objetivo) con n a ±2 % y ≥ 80 % de coincidencia en la firma de cardinalidad por columna;
   - un alias explícito de instancias compartidas, como Australian/credit-approval, dna/splice, segment/segmentation, Satellite/satimage, la familia de tiroides de Garavan, las tres variantes de KDDCup09, houses/california o house_8L/house_16H (la lista completa está en `corpus.py`).

   Se conserva la copia de OpenML presente en más suites.
4. **Etiquetas:**
   - *artificial*: generadores conocidos (Friedman, LED, MONK, paridad, BNG, kin8nm, puma, 2dplanes…), excluidos del análisis primario y usados como controles;
   - *anonimizado*: datasets ChaLearn reales con variables ofuscadas, usados en un análisis de sensibilidad.

## Resultado

| | Candidatos | Pasan metadatos | Construidos | Duplicados | **Únicos** | **Reales** | Artificiales | Errores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clasificación | 365 | 280 | 273 | 93 | 180 | **160** | 20 | 0 |
| Regresión | 290 | 200 | 187 | 48 | 139 | **72** | 67 | 0 |

**Clasificación real.** Mediana de 2.000 filas usadas (cuartil inferior 561) y 22 columnas codificadas (rango intercuartílico 11–46). 130 son binarios. Incluye 53 de OpenML-CC18, 63 de OpenML100, 38 de AMLB, 20 de TabZilla-hard y 19 de TabArena.

**Regresión real.** Mediana de 2.000 filas y 14 columnas; incluye 22 de CTR23 y 22 de AMLB.

Como referencia, OpenML-CC18 tiene 72 datasets y HPO-B unas pocas docenas de datasets por espacio de búsqueda. Con 160 datasets reales de clasificación como unidades independientes, el panel primario es varias veces mayor que el habitual en estudios de transferencia en BO.

## Implicaciones para el protocolo (fase 2b)

- **Coste.** Con un espacio SVC de 8×8 configuraciones y R = 10 splits por configuración, la clasificación son ≈ 100.000 ajustes, unas horas en 4 núcleos. Un segundo espacio (HistGradientBoosting) para generalización costaría del orden de 3–4 veces más.
- **Modelo de ruido real.** El mundo es la asignación de split por configuración, $r(x)\in\{1..R\}$. El Teorema A.2 se extiende a este caso discreto con el operador de Bonami–Beckner (cada coordenada se conserva con probabilidad ρ y se remuestrea si no) y la descomposición de Efron–Stein. Está verificado de forma exacta en `phase1/exact_discrete.py`: h es un polinomio de grado ≤ d, la cota B se cumple **y se alcanza con igualdad**, y el placebo es cóncavo. La familia ρ ∈ [0, 1] es, por tanto, físicamente realizable en HPO real.

## Reproducción

```bash
python coupling_paper/phase2/corpus.py --cache <dir_cache>
python coupling_paper/phase2/corpus.py --cache <dir_cache> --task regression
```

Requiere las versiones de `requirements.txt` (en la raíz del repositorio) y acceso a `openml.org` y a `media.githubusercontent.com`. OpenML puede publicar versiones nuevas de un dataset: el manifiesto fija `did`, versión y hashes.
