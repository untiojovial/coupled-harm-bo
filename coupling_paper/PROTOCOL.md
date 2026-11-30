# Protocolo congelado del estudio confirmatorio (fase 2b)

**Congelado el 28-11-2026** en el commit que introduce este fichero, antes de generar ningún dato confirmatorio. El código que lo implementa (`study/common.py`, `study/tables.py`, `study/episodes.py`, `study/analysis.py`) queda congelado en el mismo commit. Cualquier cambio posterior se registrará con fecha y motivo en `DEVIATIONS.md`, y los resultados afectados se presentarán como no confirmatorios. El piloto (§9) usó datasets excluidos del análisis confirmatorio.

## 1. Pregunta y estimandos

Comparamos dos optimizadores adaptativos que comparten un prefijo de 3 consultas. ¿Cambia la frecuencia de daño, y con ella la decisión de transferir, según cómo se acoplen los dos mundos contrafactuales? ¿Lo hace en la dirección que predice la teoría (borrador A, CLAIMS C1–C2f)?

Por dataset, régimen de fuente y brazo B, con $D_\rho=C_B(\eta_\rho)-C_0(\xi)$:

- daño $h(\rho)=\Pr(D_\rho>\delta)$;
- $\mathrm{PoI}(\rho)=\Pr(D_\rho<0)+\tfrac12\Pr(D_\rho=0)$;
- diferencia media $\mathbb E D_\rho$ (invariante salvo error Monte Carlo);
- solapamiento en el mismo mundo: fracción de las 12 consultas posteriores al prefijo del brazo B que también hace la política local con ρ = 1.

## 2. Datos

| Panel | Datasets confirmatorios | Espacio | Métrica |
|---|---|---|---|
| **P1 (primario)** | 157 de clasificación reales (`corpus_manifest.json`, sin los artificiales, menos 3 del piloto) | SVC-RBF | *balanced accuracy* |
| P2 (robustez) | Los mismos 157 | HistGradientBoosting | *balanced accuracy* |
| P3 (generalización) | 69 de regresión reales (`corpus_manifest_regression.json`, menos 3 del piloto) | SVR-RBF | R² recortado en −1 |
| Control | 20 de clasificación artificiales, en el espacio de P1 (fuentes del conjunto confirmatorio) | SVC-RBF | *balanced accuracy* |

- **Piloto** (excluido): clasificación `openml-1063`, `openml-6`, `pmlb-nursery`; regresión `openml-42730`, `pmlb-547_no2`, `pmlb-690_visualizing_galaxy`. Se eligieron con semilla fija (`common.pilot_keys`).
- **Sensibilidad:** se excluyen los 6 datasets ChaLearn anonimizados.

## 3. Tablas HPO (`study/tables.py`)

- **Espacio de búsqueda:** rejilla 8 × 8 = 64 configuraciones, normalizada a [0,1]².
  - SVC/SVR: log₁₀ C ∈ [−2, 3] y log₁₀(γ·d) ∈ [−3, 2], con `max_iter` = 200.000.
  - HGB: log₁₀(tasa de aprendizaje) ∈ [−2,5; 0], `max_leaf_nodes` = 2²…2⁹, 100 iteraciones, sin parada temprana, `random_state` = r.
- **Réplicas:** R = 10 particiones 70/30 (estratificadas en clasificación), con semilla derivada del identificador del dataset.
- **Preprocesado:** el estandarizado se ajusta en cada parte de entrenamiento. SVR se ajusta sobre el objetivo estandarizado en entrenamiento.
- **Fallos:** un ajuste fallido puntúa con el peor valor de la métrica (0 o −1) y se registra.
- La tabla $U[x,r]$ se guarda por dataset.

## 4. Mundos, acoplamientos, políticas y episodios (`study/episodes.py`)

**Mundo y objetivo.**
- Un mundo es el campo $\xi=(r_x)_{x}$, con $r_x$ uniforme iid en {0…9}. Consultar $x$ devuelve $U[x,r_x]$.
- El objetivo latente es $f(x)=\frac1R\sum_rU[x,r]$.
- El coste es la media del *simple regret* de f en las consultas 4…15 (presupuesto B = 15, prefijo de 3).

**Acoplamiento.**
- Familia de Bonami–Beckner: $\eta_\rho(x)=\xi_x$ si $u_x<\rho$; en otro caso, una extracción independiente.
- Valores de ρ ∈ {0; 0,25; 0,5; 0,75; 0,9; 1}, con $u$ común a todos los ρ.
- El prefijo (3 configuraciones uniformes sin reemplazo) y su ruido son comunes a ambos brazos.

**Fuente por dataset objetivo.** Otro dataset del mismo panel y conjunto, con dos regímenes:
- *nearest* (primario): el más próximo en metacaracterísticas estandarizadas (log filas, log columnas y, en clasificación, log(clases+1) y log proporción minoritaria);
- *random*: semilla fija por objetivo.

**Políticas.** Son las del archivo de referencia. Usan la misma transformación afín de las utilidades, con media y desviación de la tabla media de la fuente. La varianza de ruido es el cuadrado de la mediana de la desviación entre réplicas de la fuente, escalada, con suelo 10⁻⁴. El kernel es RBF con longitud de escala 0,25.
- A = GP-EI local (`AdaptiveTransfer` sin fuentes).
- Brazos B:
  - `local` (placebo);
  - `transfer`: mezcla prequential con suelo 0,1 y k = 1;
  - `icm`: ICM fijo con correlación 0,5;
  - `icm_0.25` e `icm_0.1`: gradiente de solapamiento.
- `FixedICMnd` solo cambia `observe` para conservar todas las coordenadas. Es idéntico al archivado en 1-D (diferencia 0, comprobado).

**Episodios.** 200 por dataset y régimen, con semillas `seed_of("episode", panel, objetivo, régimen, m)`.

## 5. Estadísticos por dataset (`study/analysis.py`)

- $h(\rho)$, PoI(ρ), $\mathbb E D_\rho$ y solapamiento.
- Intervalo bootstrap pareado al 95 % (2.000 remuestreos de episodios) de $h(1)-h(0)$.
- **Cambio de decisión** con α = 10 %: aceptar transferir si $h\le\alpha$. Hay cambio si la decisión difiere entre ρ = 0 y ρ = 1 *y* el intervalo de $h(1)-h(0)$ excluye 0.
- Diagnósticos secundarios:
  - cota B con marginales (válida aunque el prefijo sea aleatorio, porque por Cauchy–Schwarz $\mathbb E_H B(H)\le B$);
  - cotas de Makarov por dataset con *plug-in* y división muestral;
  - rangos en ρ de $h$ y PoI.

## 6. Hipótesis primarias

Panel P1, régimen *nearest*, δ = 0,005, α = 0,10. Corrección de Holm al 0,05 sobre H1–H4.

| | Enunciado | Test |
|---|---|---|
| **H1** | La proporción de datasets con cambio de decisión en algún brazo primario (`transfer`, `icm`) es > 0,05 | Binomial exacto unilateral frente a 0,05 |
| **H2** | Spearman(solapamiento, $h(0)-h(1)$) > 0 sobre (dataset × 4 brazos de gradiente) | p unilateral por bootstrap de datasets (4.000) |
| **H3** | La proporción de datasets con daño del placebo $h(0)\ge0{,}05$ es > 0,5 | Binomial exacto unilateral frente a 0,5 |
| **H4** | Rango en ρ de $h$ > rango en ρ de PoI (media por dataset sobre los 4 brazos) | Wilcoxon de rangos con signo unilateral |

Una hipótesis queda **respaldada** si su p ajustado por Holm es < 0,05. Los resultados se publican tanto si se respaldan como si no.

**Comprobaciones de sanidad obligatorias**, que si fallan invalidan el análisis hasta corregir el error:
- con ρ = 1, el placebo reproduce exactamente la trayectoria local en todos los episodios;
- la oscilación máxima de $\mathbb E D_\rho$ en ρ es pequeña frente a δ (se reporta);
- no hay fallos de ajuste sin registrar.

## 7. Análisis secundarios (sin corrección; descriptivos o de replicación)

- Régimen *random*; δ ∈ {0; 0,002; 0,01; 0,02}; α ∈ {0,05; 0,2}.
- H1–H4 en P2 y P3 como réplicas.
- Controles artificiales.
- Exclusión de los anonimizados.
- Fracción de datasets con B informativa (< 1) y con \|h(1)−h(0)\| > B.
- Cotas de Makarov *plug-in* frente a división muestral.

## 8. Potencia

H1 se evalúa con un binomial exacto y n = 157. El valor crítico es ≥ 14 cambios al 0,05 y ≥ 16 al nivel de Holm más estricto (0,0125).

| Proporción real de cambios | 0,08 | 0,10 | 0,12 | 0,15 | 0,20 |
|---|---:|---:|---:|---:|---:|
| Potencia (α = 0,05) | 0,38 | 0,71 | 0,91 | 0,99 | 1,00 |
| Potencia (α = 0,0125) | 0,19 | 0,51 | 0,79 | 0,97 | 1,00 |

En P3 (n = 69) la potencia es menor (0,83 con una proporción de 0,15 y α = 0,05), por eso P3 es secundario. H3 con n = 157 tiene potencia 0,92 si la proporción real es 0,65.

En el piloto (3 datasets, sin valor inferencial), 2 de 3 cambiaron de decisión en el brazo `transfer` y el daño del placebo tuvo mediana 0,125. La potencia es suficiente si la proporción real supera ≈ 0,12.

## 9. Piloto y cambios previos a la congelación

El piloto (§2) validó el circuito y midió tiempos: unos 58 s de CPU por dataset y régimen en episodios, y entre 4 s y varios minutos por tabla. Motivó tres cambios, todos anteriores a la congelación:

1. El ICM archivado solo admite 1-D. Se añadió `FixedICMnd`, idéntico en 1-D.
2. La mezcla archivada coincide con el GP local en ≈ 100 % de los mundos, mientras que el ICM con correlación 0,5 coincide en 0 %. Se añadieron los brazos ICM con correlación 0,25 y 0,1, para tener un gradiente de canales compartidos.
3. La coincidencia exacta de trayectorias era casi binaria (1 o 0), así que H2 usa el **solapamiento de consultas** como medida continua. Las medianas del piloto fueron 1,0 / 0,60 / 0,50 / 0,45.

No se tocaron δ, α, el presupuesto, el número de episodios ni las hipótesis H1, H3 y H4.

## 10. Exclusiones y fallos

- Un dataset se excluye solo si su tabla no puede generarse tras un reintento, o si $f$ es constante (todas las configuraciones empatan). Se reporta con su motivo.
- Los ajustes fallidos individuales siguen la regla de §3.
- No se excluye ningún dataset por sus resultados.

## 11. Reproducción

Con `--cache` apuntando a los datos del corpus (fase 2a) y desde `coupling_paper/study/`:

```bash
python tables.py P1 --cache <cache> --out ../results/confirmatory/tables/P1 --subset confirmatory
```

```bash
python episodes.py P1 --tables ../results/confirmatory/tables/P1 --out ../results/confirmatory/episodes/P1 --subset confirmatory
```

```bash
python analysis.py ../results/confirmatory/episodes/P1 --out ../results/confirmatory/analysis_P1.json
```

P2 y P3 se ejecutan igual. Los controles usan `--subset artificial`, pasando a `episodes.py` las tablas artificiales y las confirmatorias de P1. El coste estimado es de 5–6 h de reloj en 4 núcleos.
