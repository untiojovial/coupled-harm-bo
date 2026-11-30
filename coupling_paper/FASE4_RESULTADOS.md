# Fase 4: resultados del estudio de generalización y confirmación

El protocolo [`PROTOCOL4.md`](PROTOCOL4.md) se congeló en el commit `f04aaa6` (29-11-2026). Antes de cada bloque se comprobaron las huellas de `phase4/FROZEN_CODE4.sha256` y de `study/FROZEN_CODE.sha256`. `DEVIATIONS.md` sigue sin desviaciones en la fase 4.

- **Datos:** `results/phase4/confirmatory/`.
- **Piloto** (excluido): `results/phase4/pilot/`.

Estado: **fase 4 completa** ✅. Suite (G1–G5), RGPE en P1 real (G6), partición global (G7), lema de M (G8) y reanálisis R1. Balance en §4.

## 1. Hipótesis confirmatorias (suite sintética, régimen *related*)

96 tareas (24 familias × 4 instancias), 200 episodios por tarea y nivel, acoplamiento OU. Los niveles congelados son σ = 0,001 / 0,01 / 0,1. Holm sobre G1–G5; los conglomerados son las familias.

| Hipótesis | Estadístico | p (Holm) | ¿Respaldada? |
|---|---|---|---|
| **G1.** Cambios de decisión en `mid` > 5 % | **76/96 = 79 %**, todos en la mezcla; ICM y RGPE: 0 | 1,1·10⁻¹¹ | **Sí** |
| **G2.** Solapamiento → sensibilidad | Spearman **0,52** (cota inferior 0,47) | < 2,5·10⁻⁴ | **Sí** |
| **G3.** Cambios en `mid` > en `low` | `low` **0 %** · `mid` **79 %** · `high` 16 % | 4,2·10⁻¹² | **Sí** |
| **G4.** Jerarquía corregida en la mezcla: $\hat\theta_h-\hat\theta_p>0$ | $\hat\theta_h$ = 0,0235 frente a $\hat\theta_p$ = −0,00002 | 1,5·10⁻⁹ | **Sí** |
| **G5.** El diagnóstico previo predice los cambios | AUC **0,61** (cota inferior 0,57) | < 2,5·10⁻⁴ | **Sí** (efecto modesto) |

En G2 y G5 la p bootstrap es 0/4.000.

**Sanidad.**
- Placebo idéntico con ρ = 1 en los 76.800 episodios.
- Oscilación de 𝔼D_ρ: mediana 0,005 y máximo 0,038. Medida en errores estándar (exploratorio) tiene mediana 0,39, percentil 95 de 1,5 y máximo 2,9 sobre 1.920 casos, compatible con el error Monte Carlo. Es mayor que en la fase 3 porque D tiene colas más pesadas.
- 0 violaciones de la cota B en 1.920 casos.

**Análisis secundarios preespecificados.**
- **G1 estricto** (lados certificados con Clopper–Pearson): 41/96, y 0 en la dirección contraria.
- **Predicción de U invertida** (`high` < `mid`): **se cumple**, 16 % frente a 79 %. Con σ = 0,1 el solapamiento mediano de la mezcla cae a 0,65 y deja de ensombrecer al GP local.
- **Dirección:** todos los cambios, en todos los brazos y niveles, son «rechazar con ρ = 0, aceptar con ρ = 1».
- **Régimen *unrelated*** (`mid`): 75/96 cambios, todos en la mezcla. El placebo tiene 74.
- **Sensibilidad a δ:** G1–G5 se respaldan con todo δ ∈ {0; 0,002; 0,01; 0,02}.

  | δ | 0 | 0,002 | 0,01 | 0,02 |
  |---|---|---|---|---|
  | Cambios en `mid` | 84 % | 83 % | 73 % | 55 % |

  A diferencia de P2, aquí la escala del regret supera holgadamente δ.
- **H2 dentro de cada brazo** (`mid`):

  | Brazo | Mezcla | ICM 0,5 | ICM 0,25 | ICM 0,1 | RGPE |
  |---|---:|---:|---:|---:|---:|
  | Spearman | 0,17 | 0,00 | −0,01 | 0,13 | 0,05 |

  Se confirma la limitación A-2 de la fase 3: H2 es sobre todo una asociación **entre** brazos.
- **Curva media del placebo** (`mid`): 0,156 / 0,144 / 0,128 / 0,102 / 0,073 / 0, decreciente y cóncava. Es una observación empírica (FE-1). La PoI − ½ queda en ±0,001.

**Por brazo, en `mid`:**

| Brazo | Solapamiento | h(0) mediano | h(0) − h(1) medio | PoI(0) − PoI(1) | Cambios |
|---|---:|---:|---:|---:|---:|
| placebo | 1,00 | 0,165 | +0,156 | −0,001 | 80 |
| mezcla | 0,99 | 0,172 | +0,143 | −0,001 | 76 |
| ICM 0,5 | 0,46 | 0,242 | −0,001 | +0,001 | 0 |
| ICM 0,25 | 0,51 | 0,220 | +0,001 | −0,002 | 0 |
| ICM 0,1 | 0,58 | 0,228 | +0,003 | −0,001 | 0 |
| RGPE | 0,45 | 0,215 | +0,002 | −0,000 | 0 |

## 2. Lectura

1. **El fenómeno central se replica con fuerza en un dominio y un acoplamiento nuevos** (OU en lugar de refresco discreto). En el régimen de ruido donde el daño del placebo supera α, el 79 % de las tareas cambia de decisión según el acoplamiento.
2. **El moderador queda confirmado experimentalmente, y con una forma más precisa que la exploratoria.**
   - Los cambios requieren dos cosas a la vez: (a) que el daño del placebo con mundos independientes supere α, y (b) que el brazo ensombrezca a la política local.
   - Con poco ruido falla (a): 0 %.
   - Con mucho ruido falla (b): el solapamiento de la mezcla cae y los cambios bajan al 16 %.
   - Es una U invertida, que se predijo antes de los datos confirmatorios a partir del piloto.
3. **Los brazos que no ensombrecen** (ICM y RGPE, con solapamiento ≈ 0,45–0,58) tienen un daño casi invariante al acoplamiento. Su h(0) − h(1) es ≈ 0 y nunca cambian de decisión. Hacen daño en *ambos* mundos (h ≈ 0,2), y esa conclusión no depende del diseño de evaluación.
4. **La jerarquía de métricas se confirma con el estadístico corregido.** En la mezcla, el desplazamiento cuadrático de h vale 0,023, mientras que el de la PoI es indistinguible de 0. Esto repara el fallo de diseño de H4.
5. **El diagnóstico previo predice mejor que el azar, pero poco** (AUC 0,61). Capta la condición (a), pero no la (b). Un diagnóstico útil en la práctica debería combinar el daño del placebo con el solapamiento del brazo con la política local.

## 3. Análisis secundarios sobre los datos reales de la fase 3 (G6–G8, R1)

Datos: `results/phase4/confirmatory/{real,global}/` y `analysis_real.json`. Estos análisis son secundarios y se reportan sin corrección por multiplicidad.

**Sanidad de la rama real.**
- Los episodios nuevos usan las semillas de la fase 3.
- En los 157 datasets, el coste del local A (c0) coincide **bit a bit** con el archivado en la fase 3.
- Los costes con ρ = 0 de los cuatro brazos de la fase 3, recalculados aquí para medir M, también coinciden exactamente.
- El placebo con ρ = 1 es idéntico en todos los episodios.

### G6. RGPE en P1 real

| | Valor |
|---|---|
| Cambios de RGPE | **1/157 = 0,6 %** (binomial frente a 0,05: p = 1,0) |
| Dirección | rechazar con ρ = 0, aceptar con ρ = 1 |
| Solapamiento mediano con el local | 0,48 (concordancia de trayectoria mediana 0) |
| h(0) mediano | 0,05 |
| h(0) − h(1) medio | +0,004 |
| PoI(0) − PoI(1) medio | +0,002 |
| Datasets con algún cambio entre mezcla, ICM y RGPE | 26 (en la fase 3, sin RGPE, eran 25) |
| H2 con RGPE en los brazos de gradiente | Spearman **0,38** (cota inferior 0,33; fase 3: 0,35) |
| Violaciones de la cota B | 0 |

**Lectura.** En los datos reales, RGPE se comporta como en la suite y como ICM. Su trayectoria se separa pronto de la del GP local, por lo que su daño apenas depende del acoplamiento y casi nunca cambia la decisión. Añadirlo no altera H1 ni H2. Refuerza H2, porque aporta un brazo de bajo solapamiento con desplazamiento casi nulo. Que el brazo estándar de la literatura sea robusto al diseño de evaluación es un resultado útil en sí: **la sensibilidad no es una propiedad de la transferencia, sino del ensombrecimiento**.

### G7. Mundo con partición global compartida (P1)

En este mundo hay una sola partición de validación r, compartida por todas las configuraciones. B ve el prefijo en r y la continuación en r (ρ = 1) o en una r′ independiente (ρ = 0). Con una sola coordenada refrescable, h(ρ) es exactamente lineal en ρ.

| | Mundo global (G7) | Mundo por configuración (fase 3) |
|---|---:|---:|
| Datasets con algún cambio (mezcla, ICM, RGPE) | **20/157 = 12,7 %** (binomial frente a 0,05: p = 1,2·10⁻⁴) | 25/157 = 15,9 % (sin RGPE) |
| Cambios estrictos (Clopper–Pearson) | **7**, y 0 en la dirección contraria | 10 |
| Daño medio del placebo h(0) | 0,049 | 0,052 |
| Spearman del h(0) del placebo entre mundos, emparejado por dataset | **0,92** | |

Por brazo, en el mundo global:

| Brazo | Solapamiento | h(0) medio | h(1) medio | Cambios | $\hat\theta_h$ | $\hat\theta_p$ |
|---|---:|---:|---:|---:|---:|---:|
| placebo | 1,00 | 0,049 | 0 | 21 | 0,0065 | 0,0001 |
| mezcla | 0,99 | 0,052 | 0,011 | 20 | 0,0046 | 0,0002 |
| ICM 0,5 | 0,58 | 0,068 | 0,061 | 1 | 0,0003 | 0,0002 |
| ICM 0,25 | 0,63 | 0,061 | 0,049 | 5 | 0,0006 | 0,0004 |
| ICM 0,1 | 0,70 | 0,058 | 0,043 | 8 | 0,0011 | 0,0006 |
| RGPE | 0,50 | 0,110 | 0,102 | 0 | 0,0003 | 0,00003 |

**Sanidad.**
- El placebo es idéntico con ρ = 1.
- La diferencia máxima de 𝔼D entre ρ = 0 y ρ = 1 es 0,004, compatible con el error Monte Carlo.
- Hay un único cambio en la dirección contraria: ICM 0,25 en openml-45022. Está justo en el umbral (h(0) = 0,10 = α, h(1) = 0,13) y no es estricto.

**Lectura.**
1. **El fenómeno no es un artefacto del refresco por configuración.** Con una partición compartida por todo el catálogo (la elección más habitual en la práctica), el 12,7 % de los datasets cambia de decisión, 7 de ellos de forma certificada.
2. **El daño del placebo es casi el mismo en los dos mundos** (Spearman 0,92 emparejado por dataset). El daño con mundos independientes es una propiedad del dataset y no del modelo de refresco.
3. **Se mantienen el gradiente por solapamiento** (ICM 0,5 → 0,25 → 0,1: 1 → 5 → 8 cambios) **y la jerarquía** $\hat\theta_h\gg\hat\theta_p$.
4. **Consecuencia para la fase 5.** En este mundo h es lineal, así que los dos extremos bastan para certificar toda la curva, y el punto de cruce es ρ* = (α − h(0)) / (h(1) − h(0)). La banda de Bernstein de grado 11 solo hace falta en el mundo por configuración.

### G8. Lema de M

Para cada brazo, en P1 y con ρ = 0, se cuenta M: coordenadas leídas por A (lecturas 4–14 sobre ξ) y por B (sobre η₀) cuyas observaciones difieren. La definición se fijó en el protocolo de la fase 4 (G8). Son 157 datasets × 5 valores de ρ > 0 = 785 casos por brazo.

| Brazo | 𝔼₀M medio | Violaciones (más allá de 2 EE) | Cota < 1 | Spearman(𝔼₀M, \|h(1) − h(0)\|) |
|---|---:|---:|---:|---:|
| local (placebo) | 5,3 | 0 (0) | 632 | −0,38 |
| mezcla | 5,3 | 0 (0) | 655 | −0,33 |
| ICM 0,5 | 4,2 | 0 (0) | 713 | −0,13 |
| ICM 0,25 | 4,4 | 0 (0) | 707 | −0,09 |
| ICM 0,1 | 4,7 | 0 (0) | 694 | −0,15 |
| RGPE | 3,6 | 0 (0) | 737 | −0,07 |

**Lectura.**
- **La cota se cumple siempre**, con 0 violaciones en 4.710 casos. Es coherente con la verificación exacta (`verify_exact_identities.json`).
- **Como diagnóstico no sirve, y la correlación dentro de cada brazo tiene el signo contrario al intuitivo.**
- El criterio para descartarlo se fijó antes de ver los datos: «que la cota rara vez sea menor que el margen, o que dentro de un mismo brazo apenas explique las variaciones». Ambas condiciones se dan (exploratorio):
  - P(M > 0) mediana es 0,99–1,00 en todos los brazos. La cota en ρ = 1 nunca es menor que el margen |h(0) − α| (0/157 en cada brazo), así que nunca certifica que no haya cambio.
  - Dentro de cada brazo, M se asocia negativamente con el desplazamiento.
- **Explicación (exploratoria).** M solo cuenta lecturas *comunes* a A y B. Donde el ruido mueve las decisiones, las dos ejecuciones se separan pronto y comparten pocas lecturas: M es bajo y el daño alto. Donde comparten muchas lecturas con valores distintos, el ruido no cambia lo que eligen.
- **Conclusión para el manuscrito.** El lema de M se presenta como resultado teórico correcto pero de poca utilidad empírica. No se usará como diagnóstico.

### R1. Jerarquía de métricas con el estadístico corregido, en los paneles de la fase 3

Es descriptivo: los datos ya se habían visto. Brazo de mezcla, régimen *nearest*.

| Panel | Datasets | $\hat\theta_h$ medio | $\hat\theta_p$ medio | p (t unilateral, $\hat\theta_h-\hat\theta_p>0$) |
|---|---:|---:|---:|---:|
| P1 | 157 | 0,0046 | 0,0001 | 9,5·10⁻⁶ |
| P2 | 155 | 0,0010 | 0,00002 | 0,0046 |
| P3 | 69 | 0,0099 | −0,00003 | 6,1·10⁻⁵ |
| Controles artificiales | 20 | 0,0023 | 0,0002 | 0,032 |

**Lectura.**
- En los cuatro paneles, el desplazamiento de h supera al de la PoI.
- El fallo de H4 en la fase 3 se debió al estadístico (el rango en ρ, sesgado por el error Monte Carlo y más ruidoso en la PoI), no al fenómeno.
- G4 lo confirmó de forma preregistrada en la suite; R1 muestra que el patrón ya estaba en los datos reales.

## 4. Balance de la fase 4

**Confirmatorio.** Las cinco hipótesis preregistradas (G1–G5) se respaldan con Holm, sin desviaciones del protocolo.

**Qué quedó confirmado de lo exploratorio de la fase 3.**
- **El moderador (E6)** pasa de asociación exploratoria a predicción confirmada, y con una forma más precisa.
  - El cambio de decisión necesita dos condiciones: daño del placebo con mundos independientes por encima de α, y un brazo que ensombrezca al local.
  - La U invertida en σ (0 % → 79 % → 16 %) se predijo con el piloto, antes de los datos.
- **La jerarquía de métricas.** El fallo de H4 era del estadístico. Con $\hat\theta$ corregido, h se desplaza y la PoI no:
  - en la suite (G4, confirmatorio);
  - en los cuatro paneles de la fase 3 (R1, descriptivo);
  - en el mundo global (G7).
- **La dirección.** En todos los mundos, brazos y niveles, los cambios van en la misma dirección: «rechazar con ρ = 0, aceptar con ρ = 1». No hay ningún cambio estricto en la dirección contraria.

**Qué no funcionó o quedó débil.**
- **El lema de M como diagnóstico** (G8). Es correcto, pero no informa sobre datos reales, y se descarta con el criterio fijado de antemano.
- **El diagnóstico previo** (G5). Supera al azar, pero con AUC 0,61: capta la condición (a) y no la (b).
- **H2 dentro de cada brazo** es débil (Spearman ≤ 0,17). La relación solapamiento → sensibilidad es sobre todo entre brazos.

**Qué queda para el manuscrito.**
1. **Afirmación central, replicada de forma independiente.** La decisión «¿la transferencia hace daño?» puede invertirse según cómo se acoplen los mundos de evaluación de A y B. Se observa en:
   - dos dominios HPO reales: P1 y P3, y P2 por debajo de δ;
   - una suite sintética de 24 familias;
   - dos acoplamientos: refresco discreto y OU;
   - dos modelos de refresco: por configuración y por partición global, con daño del placebo casi idéntico entre ambos (Spearman 0,92).
2. **Mecanismo.** La sensibilidad la produce el ensombrecimiento, no la transferencia en sí. Los métodos estándar que no ensombrecen (ICM, RGPE) dañan en los dos mundos, y esa conclusión no depende del diseño de evaluación.
3. **Recomendación práctica.** Al evaluar transferencia en BO, reportar:
   - h en los dos extremos del acoplamiento (o la curva completa);
   - el daño del placebo;
   - el solapamiento del brazo con la política local.
4. **Limitaciones nuevas que hay que declarar:**
   - la suite es una implementación propia de 24 familias, no el código oficial de COCO;
   - política local única y presupuesto de 15 evaluaciones;
   - la utilidad se mide con la misma tabla (banco independiente de particiones aplazado);
   - el diagnóstico previo tiene una capacidad predictiva modesta.

**Consecuencias para la fase 5.** La banda de Bernstein de grado 11 solo es necesaria en el mundo por configuración. En el mundo global, h es lineal y certificar los dos extremos basta. El resultado negativo de G8 no cambia la comparación planificada para la fase 5. Sus tres alternativas siguen siendo la banda de Bernstein, la malla directa con bandas ajustadas y la malla con protección $1-(1-|r-s|)^q$. Esta última usa la cota del número de revelaciones q, no M.

**Reproducción.** Desde `coupling_paper/`:

```bash
sha256sum -c phase4/FROZEN_CODE4.sha256
```

```bash
cd phase4 && bash run_phase4.sh
```

El script ejecuta, en orden, la suite, la rama real, el mundo global y los dos análisis. El análisis exploratorio de M se reproduce con:

```bash
python phase4/exploratory_m.py results/phase4/confirmatory/exploratory_m.json
```
