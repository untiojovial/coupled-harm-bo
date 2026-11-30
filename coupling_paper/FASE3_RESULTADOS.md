# Fase 3: resultados del estudio confirmatorio

Protocolo congelado en el commit `e6e50f3` (28-11-2026). Antes de cada paso se comprobaron las huellas de `study/FROZEN_CODE.sha256`, y `DEVIATIONS.md` sigue sin desviaciones.

- **Datos confirmatorios:** `results/confirmatory/`, con las tablas, los episodios y `analysis_<panel>.json`.
- **Análisis exploratorios:** `exploratory/` y `results/exploratory/`. Se marcan como tales y no forman parte de la inferencia confirmatoria.

Estado: **fase 3 completa**. P1 ✅ · P3 ✅ · P2 ✅ · controles artificiales ✅.

## 1. Panel primario P1

SVC-RBF, 157 datasets reales de clasificación, régimen *nearest*, δ = 0,005, α = 0,10, Holm sobre H1–H4.

| Hipótesis | Estadístico | p (Holm) | ¿Respaldada? |
|---|---|---|---|
| **H1.** Cambio de decisión en > 5 % de los datasets | 25/157 = **15,9 %** (IC 95 % unilateral ≥ 11,3 %). Por brazo: mezcla 24, ICM 3 | 9,4·10⁻⁷ | **Sí** |
| **H2.** Solapamiento → sensibilidad al acoplamiento | Spearman **0,35** (cota inferior unilateral al 95 %: 0,29) | < 2,5·10⁻⁴ | **Sí** |
| **H3.** Daño del placebo ≥ 0,05 en > 50 % de los datasets | 58/157 = 36,9 %; mediana de h₀ del placebo 0,025 | 1,0 | No |
| **H4.** Rango en ρ de h > rango en ρ de la PoI | medianas 0,016 frente a 0,034 (dirección opuesta) | 1,0 | No |

Para H2, la p bootstrap observada es 0/4.000.

**Comprobaciones de sanidad.** Todas se superan.
- Con ρ = 1, el placebo reproduce la trayectoria local en los 62.800 episodios.
- La oscilación de 𝔼D_ρ en ρ tiene mediana 0,0002 y percentil 95 de 0,0010. Su máximo es 0,0039, el 78 % de δ, en un único caso (dataset, brazo) de 1.256; es compatible con el error Monte Carlo.
- Ningún ajuste ha fallado.
- La cota B (Teorema A.2) **no se viola en ningún caso** de 1.256. Solo es informativa (B < 1) en el 8,9 %, como se anticipaba para costes casi continuos.

**Dirección de los cambios.** Los 25 cambios van en el mismo sentido: con mundos independientes (ρ = 0) se rechaza transferir (h > α); en el mismo mundo (ρ = 1) se acepta.

**Análisis secundarios preregistrados.**

| Variante | Cambios de decisión (H1) | Placebo ≥ 0,05 (H3) | Rango h / rango PoI (H4) | Respaldadas |
|---|---|---|---|---|
| δ = 0 | 135/157 | 155/157 | 0,104 / 0,034 | H1–H4 |
| δ = 0,002 | 70 | 111 | 0,041 / 0,034 | H1–H4 |
| δ = 0,01 | 7 | 24 | 0,006 / 0,034 | H2 |
| δ = 0,02 | 3 | 8 | 0 / 0,034 | H2 |
| α = 0,05 | 44 | 58 | igual que el primario | H1, H2 |
| α = 0,20 | 8 | 58 | igual que el primario | H2 |
| Régimen *random* | 26 (mezcla 25) | 39,5 % | 0,019 / 0,032 | H1, H2 |

En la variante δ = 0, H3 se cumple de forma trivial: el placebo empata exactamente con probabilidad < 1.

**Lectura.**
1. El fenómeno central (C1) **se confirma**: un 16 % de los datasets cambia de decisión solo por el acoplamiento.
2. Su magnitud depende fuertemente de la tolerancia δ. Con δ = 0, que corresponde a la «tasa de transferencia negativa» habitual en la literatura, lo sufre el 86 % de los datasets. Con δ ≥ 0,01, en unidades de *balanced accuracy*, desaparece casi por completo. Esto es una limitación que el paper debe declarar en primer plano. También es su mensaje práctico: reportar frecuencias de daño con tolerancia nula o muy pequeña sin fijar el acoplamiento produce conclusiones que dependen del diseño de evaluación.
3. **H3 falla** porque el piloto (3 datasets, mediana 0,125) sobreestimó el daño del placebo. Su distribución real es asimétrica:
   - mediana 0,025 y media 0,052;
   - percentil 90 de 0,15;
   - el 17 % de los datasets tiene daño 0.
4. **H4 falla**, y en la dirección contraria. La explicación post hoc está en §2 (E3). Al tratarse de una explicación posterior, en el paper H4 debe figurar como no respaldada.

## 2. Diagnósticos exploratorios de P1 (no preregistrados)

Script `exploratory/diagnostics.py`; salida en `results/exploratory/diagnostics_P1_nearest.json`.

**E1. Curva del placebo en datos reales.** La media entre datasets de h(ρ) es 0,052 / 0,043 / 0,032 / 0,020 / 0,009 / 0 para ρ = 0 / 0,25 / 0,5 / 0,75 / 0,9 / 1.
- Es **decreciente y cóncava**: las pendientes valen −0,035, −0,043, −0,051, −0,069 y −0,091. ~~Es lo que predice la teoría (placebo cóncavo y decreciente).~~ **[Corregido en FE-1: con δ > 0 la teoría no lo garantiza; es una observación empírica.]**
- La PoI − ½ del placebo tiene media entre −0,001 y +0,0014 en todos los ρ, con IC que contienen el 0. Coincide con la Proposición C2e(i): la PoI del placebo vale exactamente ½ con cualquier acoplamiento intercambiable.

**E2. La jerarquía de métricas, con signo.** Media entre datasets de h(0) − h(1) frente a PoI(0) − PoI(1), con IC bootstrap al 95 %:

| Brazo | Solapamiento mediano | h(0) − h(1) | PoI(0) − PoI(1) |
|---|---:|---|---|
| placebo | 1,00 | **+0,052** [0,042; 0,063] | +0,001 [−0,003; 0,006] |
| mezcla | 0,985 | **+0,042** [0,033; 0,051] | +0,003 [−0,002; 0,007] |
| ICM 0,5 | 0,56 | +0,006 [0,003; 0,009] | −0,004 [−0,008; 0,000] |
| ICM 0,25 | 0,61 | +0,011 [0,007; 0,015] | −0,008 [−0,013; −0,004] |
| ICM 0,1 | 0,70 | +0,017 [0,012; 0,022] | −0,009 [−0,013; −0,004] |

El desplazamiento de h crece con el solapamiento, como predice H2. La PoI no se mueve en los brazos casi idénticos al local (placebo y mezcla). Esto es la Proposición C2e(ii): su cota 2·P(trayectorias distintas) es ≈ 0,09 para la mezcla. En los ICM, cuya concordancia de trayectoria es ≈ 0 y donde la cota es vacía, sí se mueve algo.

**E3. Por qué falla H4 tal como se preregistró.** El estadístico «rango en ρ» de una frecuencia estimada con 200 episodios está sesgado hacia arriba por el error Monte Carlo, y ese sesgo es mayor cerca de ½ que cerca de 0.
- El error estándar binomial es 0,035 para una PoI ≈ ½ y 0,011 para h ≈ 0,025.
- El rango de la PoI del placebo, cuyo valor poblacional es exactamente 0, tiene mediana observada **0,0375**: es puro ruido.
- Por tanto, H4 comparaba suelos de ruido, no sensibilidades al acoplamiento. Fue un error de diseño del protocolo, que el paper debe reconocer.
- La versión con signo (media en brazos de h(0)−h(1) frente a la de PoI(0)−PoI(1)) da 0,019 frente a −0,005 (Wilcoxon p = 1,5·10⁻¹³). Pero es una reformulación post hoc y solo puede presentarse como exploratoria.

**E4. El daño del placebo no es solo ruido de observación.** La correlación entre el daño del placebo y la escala de ruido del objetivo (mediana de la desviación entre splits, σ) es casi nula: Spearman 0,06. Los cambios de decisión aparecen en todos los tramos de σ/δ:

| σ/δ | < 0,5 | 0,5–1 | 1–2 | 2–4 | ≥ 4 |
|---|---|---|---|---|---|
| Cambios / datasets | 5/31 | 4/9 | 4/34 | 6/61 | 6/22 |

El coste se mide en regret de f, no en unidades de ruido. Un ruido pequeño basta para que GP-EI tome otra trayectoria, y esa trayectoria tiene otro regret. El mecanismo es la adaptatividad, no la magnitud del ruido.

**E5. Mecanismo de los cambios.** 21 de los 24 cambios de la mezcla coinciden con cambios del propio placebo, que «cambia de decisión» en 25 datasets. Es decir, con mundos independientes se declararía transferencia negativa en datasets donde la mezcla es indistinguible del GP local en el mismo mundo (solapamiento 0,985). Ese daño es el del placebo, no el de la transferencia: es exactamente la tesis central del estudio.

## 3. Panel de generalización P3 (réplica preregistrada)

SVR-RBF, 69 datasets reales de regresión, R² recortado en −1. Sin exclusiones; 0 ajustes fallidos. Mismo análisis congelado que P1.

| Hipótesis | Estadístico | p (Holm) | ¿Respaldada? |
|---|---|---|---|
| **H1** | 13/69 = **18,8 %** (IC unilateral ≥ 11,5 %); los 13 en la mezcla | 1,0·10⁻⁴ | **Sí** |
| **H2** | Spearman **0,44** (cota inferior 0,36) | < 2,5·10⁻⁴ | **Sí** |
| H3 | 38/69 = 55,1 %; mediana del placebo 0,055 | 0,47 | No |
| H4 | rango de h 0,026 frente a rango de PoI 0,032 | 0,81 | No |

**Sanidad.**
- Placebo idéntico con ρ = 1 en todos los episodios.
- Oscilación de 𝔼D_ρ: mediana 0,0003, percentil 95 0,0021, máximo 0,0044.
- 0 violaciones de la cota B; B informativa en el 6,5 % de los casos.

**Variantes.**
- *Random*: 20 cambios; H1 y H2 respaldadas.
- Cambios de decisión según la tolerancia δ:

  | δ | 0 | 0,002 | 0,01 | 0,02 |
  |---|---|---|---|---|
  | Cambios | 52 | 34 | 7 | 5 |

- Con α = 0,05 hay 27 cambios y con α = 0,2 hay 10; en ambos casos H1 y H2 se respaldan.

**Exploratorio (P3).**
- **Placebo:** h(ρ) medio es 0,086 / 0,074 / 0,058 / 0,036 / 0,016 / 0, decreciente y cóncavo. La PoI − ½ queda en ±0,0015.
- **Jerarquía:** para el placebo, h(0)−h(1) = +0,086, frente a una PoI(0)−PoI(1) de −0,001; para la mezcla, +0,069 frente a 0,000. En los ICM, la PoI no se mueve de forma detectable.
- **Mecanismo:** 12 de los 13 cambios de la mezcla coinciden con cambios del placebo (17 en total).
- **A diferencia de P1**, el daño del placebo sí aumenta con la escala de ruido del objetivo (Spearman 0,48). Los cambios aparecen solo con σ/δ ≥ 2: hay 13 en 65 datasets y ninguno en los 4 con σ/δ < 2.

## 4. Lectura conjunta provisional (P1 + P3; la final está en §8)

- **Se reproducen en dos dominios:** H1 (relevancia) y H2 (mecanismo), con dos espacios de búsqueda y dos métricas, y en los dos regímenes de fuente.
- **No se reproducen:**
  - H3: el daño del placebo es real pero menor que en el piloto;
  - H4: fallo de diseño del estadístico, ver E3.
- **Forma de la curva del placebo:** decreciente y cóncava en los dos paneles. **[FE-1: observación empírica, no predicción teórica con δ > 0.]**
- **Dirección de los cambios:** los 38 confirmatorios van todos en el mismo sentido. La evaluación con mundos independientes rechaza transferencias que en el mismo mundo son inocuas.

## 5. Controles artificiales (descriptivo)

Son 20 datasets artificiales de clasificación, en el espacio de P1, con fuentes tomadas del conjunto confirmatorio de P1. No hubo ajustes fallidos.
- **Cambios de decisión:** 2/20 (10 %), los dos en la mezcla y los dos coincidentes con cambios del placebo. H1 no es significativa (p de Holm 0,79), lo esperable con una potencia baja con n = 20.
- **H2:** Spearman **0,54** (cota inferior 0,35).
- **Placebo:** mediana de h₀ 0,025; 6/20 con h₀ ≥ 0,05.
- **H4:** no respaldada.
- **Sanidad:** todo correcto. 0 violaciones de B; B informativa en el 13 % de los casos.

**Exploratorio.** La curva media del placebo es 0,040 / 0,034 / 0,022 / 0,016 / 0,008 / 0. Es decreciente, pero **no cóncava** en la muestra: las pendientes oscilan, lo que es compatible con el error Monte Carlo de 20 datasets. La PoI − ½ queda en ±0,006.

El mecanismo (solapamiento → sensibilidad) se observa también en datos sintéticos. La frecuencia de cambios es de la misma magnitud que en los datos reales.

## 6. Panel de robustez P2 (réplica preregistrada)

HistGradientBoosting con los mismos 157 datasets de clasificación. No hubo ajustes fallidos.

**Exclusiones (§10):** 2 datasets, `openml-1466` y `pmlb-clean1`, por objetivo constante. Las 64 configuraciones empatan en *balanced accuracy*. Se analizan 155.

Los controles se ejecutaron antes que P2 por planificación. El orden no afecta a ningún resultado, porque todas las semillas se derivan de identificadores.

| Hipótesis | Estadístico | p (Holm) | ¿Respaldada? |
|---|---|---|---|
| H1 | 7/155 = 4,5 % (IC unilateral ≥ 2,1 %) | 1,0 | **No** |
| **H2** | Spearman **0,12** (cota inferior 0,034) | 0,041 | **Sí** (justo) |
| H3 | 21/155 = 13,5 %; mediana del placebo 0,005 | 1,0 | No |
| H4 | rango de h 0,005 frente a rango de PoI 0,033 | 1,0 | No |

En H1, la mezcla aporta 7 cambios y el ICM 0,5 aporta 2.

**Sanidad.**
- Placebo idéntico con ρ = 1 en todos los episodios.
- Oscilación de 𝔼D_ρ: mediana 0,0001, máximo 0,0017.
- 0 violaciones de B; B informativa en el 33 % de los casos.

**Variantes.**

| Variante | Cambios de decisión | Hipótesis respaldadas |
|---|---|---|
| δ = 0 | 115 | H1–H4 |
| δ = 0,002 | 24 | H1, H2 |
| δ = 0,01 | 0 | ninguna |
| δ = 0,02 | 0 | ninguna |
| α = 0,05 | 12 | H2 |
| α = 0,2 | 2 | H2 |
| Régimen *random* | 8 | H2 |

**Exploratorio (P2).**
- **Placebo:** la curva media de h es 0,020 / 0,017 / 0,013 / 0,008 / 0,0035 / 0, decreciente y cóncava. La PoI − ½ queda en ±0,0023.
- **Jerarquía:** h(0)−h(1) vale +0,020 para el placebo y +0,015 para la mezcla, mientras que PoI(0)−PoI(1) es ≈ 0 en ambos.
- **Mecanismo:** 6 de los 7 cambios de la mezcla coinciden con cambios del placebo. Todos los cambios van en la misma dirección que en P1 y P3.

**Por qué P2 no replica H1.** Es exploratorio; ver E6 en §7. Con HGB, el regret es mucho menor: la mediana del coste local es 0,004, frente a 0,009 en P1. La desviación de la diferencia del placebo queda por debajo de δ en el 96 % de los datasets. Con δ = 0,005, casi nunca se supera la tolerancia y no hay margen para cambios. El fenómeno sigue ahí por debajo de δ: con δ = 0 hay 115 cambios y con δ = 0,002 hay 24. La conclusión es que **la relevancia práctica depende de la razón entre la dispersión del regret y la tolerancia**, no del espacio de búsqueda en sí.

## 7. Moderador común: dispersión del regret frente a δ (exploratorio, E6)

Sea $s$ la desviación típica de $D=C_0(\eta_0)-C_0(\xi)$ del placebo con ρ = 0, en unidades de regret. $s$ predice el daño del placebo casi por completo:

| Panel | Mediana de $s$ | Datasets con $s<\delta$ | Spearman($s$, $h_0$ del placebo) | Cambios con $s<\delta$ | Cambios con $s\ge\delta$ |
|---|---:|---:|---:|---|---|
| P1 | 0,0025 | 75 % | 0,91 | 7/118 | **18/39 (46 %)** |
| P2 | 0,0011 | 96 % | 0,88 | 3/149 | **4/6** |
| P3 | 0,0046 | 55 % | 0,95 | 0/38 | **13/31 (42 %)** |
| Artificial | 0,0028 | 80 % | 0,82 | 0/16 | **2/4** |

En los cuatro paneles, cuando la tolerancia está por debajo de la dispersión del regret, entre el 42 % y el 67 % de los datasets cambia de decisión solo por el acoplamiento. Cuando está muy por encima, el fenómeno casi desaparece.

Esto da al paper una regla operativa: $s$ se puede estimar antes de evaluar, con episodios del placebo. Si $s\gtrsim\delta$, el acoplamiento debe fijarse y declararse. El análisis es post hoc y debe confirmarse en la fase 4.

## 8. Balance de la fase 3

| | P1 (primario) | P3 | P2 | Artificial |
|---|---|---|---|---|
| H1, relevancia | ✅ 15,9 % | ✅ 18,8 % | ✗ 4,5 % | ✗ 10 % (n = 20) |
| H2, mecanismo | ✅ 0,35 | ✅ 0,44 | ✅ 0,12 | ✅ 0,54 |
| H3, placebo ≥ 0,05 en la mayoría | ✗ 37 % | ✗ 55 % | ✗ 14 % | ✗ 30 % |
| H4, rango h > rango PoI | ✗ | ✗ | ✗ | ✗ |
| Sanidad | ✅ | ✅ | ✅ | ✅ |

- **Confirmatorio:** el panel primario respalda H1 y H2.
  - H2 se replica en todos los paneles.
  - H1 se replica en el dominio de regresión y no en HGB.
  - H3 y H4 no se respaldan en ningún panel.
- **Coherente con la teoría en todos los paneles:**
  - curva del placebo decreciente, y cóncava salvo en los controles con n = 20 **[FE-1: esto es empírico; la garantía teórica solo cubre δ = 0 o soportes con relación transitiva]**;
  - PoI del placebo = ½;
  - 0 violaciones de la cota B en 3.208 casos (dataset × régimen × brazo de transferencia).
  - Todos los cambios de decisión (25 + 13 + 7 + 2) van en la dirección predicha: con mundos independientes se rechaza; en el mismo mundo se acepta.
- **Lo que el paper debe decir con claridad:**
  1. El fenómeno es real y de magnitud apreciable cuando la tolerancia es comparable a la dispersión del regret, el caso de la «tasa de transferencia negativa» con δ = 0.
  2. Su tamaño depende de esa razón: en HGB, con δ = 0,005, es marginal.
  3. H3 se apoyó en un piloto demasiado pequeño.
  4. H4 tenía un estadístico mal diseñado; E3 explica el error, y la versión con signo es exploratoria.

## Fe de erratas y anexo (29-11-2026)

Origen: revisión de los resultados de la fase 3 sobre el commit `ce7e2f9`. Las hipótesis y los análisis congelados de la fase 3 no cambian. Este anexo corrige una afirmación interpretativa y añade dos recuentos **exploratorios** sobre los mismos episodios.

**FE-1. La forma del placebo con δ > 0 no es una predicción teórica.**
- *Qué decía:* en E1 (§2), en la lectura conjunta (§4) y en el balance (§8) se presentaba la curva decreciente y cóncava de $h_{0,005}$ del placebo como predicción de la teoría.
- *Por qué es incorrecto:*
  - El Teorema A.2(3) garantiza esa forma para la discrepancia $h_0=\tfrac12P[C(Y)\ne C(X)]$.
  - Con tolerancia positiva, la garantía para **toda** función de coste con valores en un soporte finito $S$ equivale a que la relación $a\sim b\iff|a-b|\le\delta$ sea transitiva en $S$.
  - Contraejemplo con tres bits: costes 0/2/1 y δ = 1,5 dan $h_\delta(\rho)=(1+\rho)^2(1-\rho)/64$, que crece cerca de 0 y tiene un máximo interior en ρ = 1/3.
  - Con costes casi continuos, como el regret medio, la relación no es transitiva, así que la forma observada es empírica.
- *Verificación propia:*
  - la enumeración exacta del contraejemplo de tres bits pasa;
  - una enumeración exacta independiente en 60 árboles adaptativos placebo (`phase4/verify_exact_identities.py`) da 0 violaciones de monotonía o concavidad con relación transitiva;
  - con relación no transitiva aparece un caso creciente.
  - Resultado: `results/phase4/verify_exact_identities.json`.
- *Consecuencia para el paper:* el criterio de transitividad se incorpora como proposición. La forma observada en P1, P2 y P3 se presenta como regularidad empírica. Se reporta también la excepción observada: en los controles artificiales la curva no es cóncava.

**A-1. Cambio de decisión con lados certificados (exploratorio).** Intervalos exactos de Clopper–Pearson unilaterales con cola 0,05/8 por límite (dos brazos × dos extremos × dos colas, por dataset), exigiendo $L(0)>0{,}10$ y $U(1)\le0{,}10$ en un mismo brazo:

| | P1 | P2 | P3 |
|---|---|---|---|
| Datasets | **10/157** | **1/155** | **7/69** |
| En la dirección contraria | 0 | 0 | 0 |

Es una pregunta distinta de la de H1: H1 certifica la *diferencia* h(1) − h(0); A-1 certifica de qué lado de α cae cada riesgo poblacional. H1 sigue siendo el resultado confirmatorio. A-1 da una cota inferior conservadora de los cambios.

**A-2. H2 es sobre todo una asociación entre brazos (exploratorio).** En P1, la correlación de Spearman entre solapamiento y h(0) − h(1) **dentro de cada brazo** vale:

| Brazo | Mezcla | ICM 0,5 | ICM 0,25 | ICM 0,1 |
|---|---:|---:|---:|---:|
| Spearman | −0,152 | 0,077 | 0,173 | 0,229 |

El soporte de H2 procede sobre todo de las diferencias entre brazos. El solapamiento no sirve para predecir la sensibilidad *dentro* de un brazo, en particular para la mezcla, cuyo solapamiento está casi en el techo. El paper debe presentar H2 como asociación entre mecanismos, no como predictor por dataset. La fase 4 incluye la versión dentro de cada brazo como resultado secundario y mide además el número de coordenadas compartidas y discordantes, M, del lema de M (G8).
