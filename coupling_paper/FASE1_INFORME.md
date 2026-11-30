# Fase 1: núcleo teórico verificado (informe)

28-11-2026. Resultados en `phase1/results/`, con hashes en `phase1/results/SHA256SUMS`. Ninguna comprobación modifica el código congelado del proyecto ni los resultados del ensayo primario.

**Dictamen: GO para la fase 2.** Se cumplen los cuatro criterios del plan; el tercero, con una matización (§4).

## 1. Verificación exacta del Teorema A.2 y del Teorema A.3 (`phase1/exact_trees.py`)

**Modelo sin Monte Carlo.** Las políticas adaptativas son árboles de decisión aleatorios (profundidad 1–3) sobre un campo gaussiano de 6 coordenadas, con costes enteros en las hojas (hay empates). Las hojas son productos de semirrectas sobre coordenadas distintas, así que toda probabilidad conjunta es un producto de probabilidades de rectángulos normales bivariados. Las calculamos en forma cerrada con la función T de Owen, validada frente a cuadratura con error máximo 3,3·10⁻¹⁶. Por separado se multiplica la serie de Hermite de cada factor (K = 240 términos) para obtener los coeficientes $c_k$.

| Comprobación | Pares de políticas | Resultado |
|---|---:|---|
| E1. Serie de Mehler = forma cerrada (\|ρ\| ≤ 0,9) | 400 | error máx. **1,7·10⁻¹⁵** |
| E2. \|h(ρ)−h(0)\| ≤ \|ρ\|·B en [−1, 1] | 400 | **0 violaciones** (exceso máx. 2·10⁻¹⁶) |
| E2'. Ajuste de B (cociente máx. \|h−h(0)\|/B) | 300 | Mediana 0,01 (árboles independientes) y 0,34 (sombra); **máximo 0,999**: la cota casi se alcanza |
| E3. Placebo no creciente, cóncavo y ≥ (1−ρ)Δ(0) | 200 | Desviaciones máximas ≤ 2,2·10⁻¹⁶ |
| E4. Canales disjuntos ⇒ h constante | 100 | rango en ρ = **0** |
| E5. h(ρ) dentro de las cotas exactas por programa lineal; Makarov = LP | 400 | 0 fuera; \|Makarov − LP\| ≤ 3,3·10⁻¹⁶ |
| E5'. Condicionar estrecha (Teorema A.3) | 100 mezclas | 0 violaciones; reducción media de anchura **0,21** |

*Incidencias corregidas durante la verificación.* (a) La primera implementación de la fórmula de Makarov usaba una rejilla que no recogía los límites laterales de los átomos. Daba hasta 0,99 de diferencia con el LP; con la rejilla correcta, la diferencia es 10⁻¹⁶. Era un fallo del script, no del enunciado. Para costes discretos, las fórmulas correctas son
$\ell=\max(0,\max_{v}[F_0(v)-F_1(v+\delta)])$ y $u=1-\max(0,\max_w[F_1(w)-F_0((w-\delta)^-)])$.
(b) Errores de redondeo en $q_v(1-q_v)$ producían NaN en B, lo que habría podido ocultar violaciones de E2. Ahora se recortan las probabilidades al intervalo [0, 1] y el script exige que todo sea finito.

## 2. Recomprobación de alta precisión del piloto (`phase1/recheck_mc.py`)

El piloto (40 pares por tarea) tenía 16 tareas señaladas: 13 con el placebo no monótono y 5 casos (tarea, brazo) con \|h(1)−h(0)\| > B. Repetimos exactamente esas tareas con las mismas semillas y **1.000 pares**, añadiendo intervalos bootstrap pareados.

**Resultado: 0 violaciones significativas** de monotonía y 0 de la cota. Quedan dos incrementos negativos residuales (−0,0005 y −0,0029), con intervalos que contienen el 0. Las violaciones del piloto eran error Monte Carlo.

## 3. Cotas condicionales válidas (`phase1/conditional_bounds.py`)

El objetivo es el promedio entre tareas de la cota inferior (o superior) sharp por tarea, con nivel nominal del 95 %. Comparamos cuatro estimadores:

- *plug-in* con aproximación normal;
- división muestral cruzada con aproximación normal;
- división muestral con Hoeffding;
- *plug-in* corregido por DKW.

**Población discreta** (árboles exactos, θ = [0,367; 0,519]):

| m tareas × n réplicas | *plug-in* | división (normal) | Hoeffding / DKW |
|---|---|---|---|
| 40 × 40 | 94,5 % / 93,5 % | 96,8 % / 96,0 % | 100 % (casi vacías) |
| 40 × 200 | 93,5 % / 95,3 % | 93,5 % / 95,5 % | 100 % |
| 100 × 40 | 93,8 % / 92,8 % | 98,3 % / 97,0 % | 100 % |

**Población continua** (costes gaussianos por tarea, θ = [0,227; 0,777], anchura verdadera 0,55):

| m × n | *plug-in*: cobertura inf./sup. (anchura) | división: cobertura (anchura) |
|---|---|---|
| 40 × 40 | **73,0 % / 75,3 %** (0,59) | 99,5 % / 99,0 % (0,75) |
| 40 × 200 | 91,0 % / 91,0 % (0,65) | 98,8 % / 98,3 % (0,71) |
| 100 × 40 | **43,0 % / 49,0 %** (0,55) | 100 % / 100 % (0,70) |

**Conclusión.** Con costes casi continuos, como los de BO, el *plug-in* no es válido, y empeora al añadir tareas porque su sesgo no se promedia. El estimador por división conserva la cobertura a cambio de unos 0,15 de anchura. Las versiones válidas en muestra finita (Hoeffding, DKW) son casi vacías con m ≤ 100.

**Matización del criterio (iii):** sí existe un estimador válido y no vacío, pero su validez es asintótica entre tareas. En el paper, las cotas condicionales serán un análisis secundario. Los estimandos primarios h(1) y h(0) están puntualmente identificados en el diseño reproducible.

## 4. Sensibilidad a δ y *probability of improvement* (`phase1/delta_poi.py`, `phase1/poi_exact.py`)

Datos del piloto con σ = 0,1 (40 tareas × 40 pares):

| Brazo B | PoI con ρ = −1 / 0 / 0,5 / 0,95 / 1 | PoI Mann–Whitney (independiente) | Daño δ=0: ρ=0 → ρ=1 | Daño δ=0,01: ρ=0 → ρ=1 |
|---|---|---:|---|---|
| local (placebo) | 0,485 / 0,488 / 0,499 / 0,503 / 0,500 | 0,500 | **34,4 % → 0** | 10,2 % → 0 |
| mezcla | 0,512 / 0,516 / 0,523 / 0,530 / 0,522 | 0,523 | **32,7 % → 5,3 %** | 11,9 % → 4,1 % |
| ICM | 0,664 / 0,656 / 0,659 / 0,666 / 0,672 | 0,663 | 27,9 % → 24,3 % | 12,3 % → 12,4 % |

**Proposición C2e** (nueva en esta fase). Sea κ antisimétrica y acotada por 1, por ejemplo κ(x,y) = sgn(x−y), con PoI = ½(1 + E κ(C₀,C₁)). Sea $K$ cualquier acoplamiento *intercambiable* de los mundos (ω, ω′), con independencia y OU como casos particulares. Entonces:

(i) en el placebo, $\mathbb E_K\kappa(\Phi_0(\omega),\Phi_0(\omega'))=0$;

(ii) $|\mathrm{PoI}_K-\mathrm{PoI}_{\perp}|\le 2\Pr\{\Phi_1(\omega)\ne\Phi_0(\omega)\}$.

*Prueba.* (i) La intercambiabilidad y la antisimetría dan $E=-E$. (ii) Se resta el placebo, nulo por (i), en ambos acoplamientos. Se usa $|\kappa(a,b)-\kappa(a,b')|\le 2\cdot\mathbf 1\{b\ne b'\}$ y la igualdad de las marginales de ω′. Eso acota la diferencia de esperanzas por 4·P(Φ₁ ≠ Φ₀), y el factor ½ de la PoI da 2. □

**Verificación exacta** en 300 pares de árboles: la PoI del placebo es ½ con error 3·10⁻¹⁶, hay 0 violaciones de (ii) y la cota es holgada (cociente máximo 0,19). En cambio, el daño estricto del placebo con ρ = 0 llega a 0,41.

**Consecuencia para el paper: hay una jerarquía.** La diferencia de medias no depende del acoplamiento. Las métricas antisimétricas son exactas en el placebo y robustas cerca de él. Las frecuencias de daño con umbral, que son las que deciden, no tienen esa protección. Esto delimita con precisión qué parte de la práctica de rliable es segura y cuál no.

## 5. Viabilidad del estudio real

- OpenML, UCI, figshare y Hugging Face están bloqueados por la red del entorno (proxy 403).
- **PMLB es accesible** a través de `media.githubusercontent.com` (almacenamiento LFS). Hay 179 entradas de clasificación, ≈150 utilizables tras quitar las obsoletas y GAMETES. Los punteros LFS contienen el sha256 de cada fichero, lo que da procedencia verificable.
- Coste medido de SVC con escalado: 4–11 ms por ajuste con n ≤ 700 y 0,57 s con n = 4.601. Con datasets de 150–2.000 filas, 64 configuraciones × 24 splits × 30 datasets son ≈ 46.000 ajustes, unos minutos en 4 núcleos.
- Un dataset (`credit_approval_australia`) tiene celdas vacías: la regla de selección debe excluir los que tengan valores ausentes.

## 6. Cambios en el plan tras la fase 1

1. **Nueva contribución C2e** (jerarquía de métricas) y nueva hipótesis **H4**: en HPO real, la PoI varía ≤ 0,02 entre acoplamientos mientras el daño con umbral varía ≥ 5 puntos en algún brazo.
2. **C3 queda como herramienta**, con antecedentes en Chernozhukov–Lee–Rosen (2013), el AU-learner y Lee (2021).
3. El protocolo de ruido indexado por evento se atribuye a Buffalo et al. (2026).
4. La fuente de datos de la fase 2 es **PMLB**, con el oid LFS de cada fichero registrado en el protocolo.
5. Decisión de diseño pendiente para la fase 2: el «mundo» puede ser un split común a todas las configuraciones (como en el estudio anterior del repositorio) o un split indexado por `(config, r)`, que es un campo de ruido por candidato. Propuesta: el segundo como primario, porque es el que hace válida la semántica del Lema B.3 y del Teorema A.2. El primero se usaría como sensibilidad.

## Addendum: ruido discreto (`phase1/exact_discrete.py`)

En HPO real el ruido es la asignación de split por configuración. El análogo del acoplamiento OU es el operador de Bonami–Beckner (conservar cada coordenada con probabilidad ρ, remuestrear si no). La enumeración exacta en 400 pares de políticas sobre {0,1,2}⁴ confirma: h(ρ) es un polinomio de grado ≤ 4 (error de ajuste 1,6·10⁻¹⁵), 0 violaciones de la cota B y **B alcanzada con igualdad** (cociente 1,0); con canales disjuntos h es constante, y el placebo es monótono y cóncavo.

## Reproducción

Con Python 3.12 y numpy/scipy/scikit-learn en las versiones de `requirements.txt` (raíz del repositorio), desde `coupling_paper/phase1/`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python exact_trees.py
python poi_exact.py
python conditional_bounds.py
python delta_poi.py
python recheck_mc.py
```

Tardan aproximadamente 26 s, 60 s, 25 s, 1 s y 6 min (este último con 4 procesos). Los resultados son deterministas dadas las semillas; `recheck_mc.py` reutiliza `phase1/pilot/study_coupling.py`, el generador del piloto exploratorio, guardado junto con sus datos en `phase1/pilot/`. El script congelado `conditional_bounds.py` se ejecuta con `run_conditional_bounds.py`, que solo redirige la ruta de esos datos.
