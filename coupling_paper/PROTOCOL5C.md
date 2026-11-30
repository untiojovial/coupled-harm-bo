# Protocolo congelado de la fase 5c: banco independiente, generalidad y transferencia segura publicada

**Congelado el 29-11-2026 en el commit que introduce `phase5c/FROZEN_CODE5C.sha256`**, antes de generar ningún dato confirmatorio de la fase 5c. Desde ese commit quedan congelados:
- el código de `phase5c/`: `tables_test.py`, `policies5c.py`, `episodes5c.py`, `band30.py`, `analysis5c.py` y `run_phase5c.sh`;
- sus huellas, en `phase5c/FROZEN_CODE5C.sha256`, junto con las del código de las fases 3 y 5 que se reutiliza.

Cualquier cambio posterior se registrará en `DEVIATIONS.md`. El piloto (§9) usó solo los datasets piloto de la fase 2, que quedan excluidos.

## 1. Propósito

Responde a las tres propuestas aprobadas por el investigador responsable tras la fase 5:

- **B1. Banco de evaluación independiente.** Hasta ahora el objetivo latente f era la media de las mismas 10 réplicas que el optimizador observa, de modo que cada observación aporta 1/10 de la verdad con la que se puntúa. ¿Siguen apareciendo los cambios de decisión cuando el coste se mide contra un objetivo construido con particiones nuevas e independientes?
- **B2. Generalidad.** ¿Dependen los resultados de GP-EI y del presupuesto 15? Se repite el estudio con GP-UCB y con presupuesto 30. Como secundario, se mide cómo escala la banda de Bernstein con q.
- **B3. Transferencia segura publicada.** ¿Es sensible al acoplamiento un método de transferencia segura diseñado por otros, en concreto πBO (Hvarfner et al., ICLR 2022), cuyo prior decae hasta el GP-EI local?

## 2. Base

- **Mundos y acoplamiento:** los de la fase 3 (`PROTOCOL.md` §4), con refresco discreto por configuración, prefijo común de 3 consultas y solo los extremos ρ ∈ {0, 1}.
- **Episodios:** 200 por dataset, con las semillas de la fase 3, `seed_of("episode", panel, objetivo, "nearest", m)`. Así cada mundo es idéntico al archivado.
- **Paneles:** P1 (SVC, 157 datasets, primario) y P3 (SVR, 69, réplica secundaria), en régimen *nearest*, con la fuente de la fase 3.
- **Constantes:** δ = 0,005 y α = 0,10.

## 3. B1: banco independiente (`phase5c/tables_test.py`)

- **Particiones nuevas:** por dataset, 10 particiones 70/30 nuevas (estratificadas en clasificación). Su semilla es `seed_of("splits-test", clave)`, independiente de `seed_of("splits", clave)`.
- **Ajuste:** cada configuración se ajusta y puntúa con la función congelada `study/tables.fit_score` y la misma regla de fallos.
- **Objetivo de prueba:** $f_{\text{test}}(x)$ es la media sobre las particiones nuevas.
- **Observaciones:** los optimizadores siguen observando la tabla de la fase 3, $U[x, r_x]$. Observación y objetivo de evaluación ya no comparten ninguna partición.
- **Doble puntuación:** cada trayectoria se puntúa con el coste congelado (media del *simple regret* de las consultas 4…B) frente a f («f», como en la fase 3) y frente a $f_{\text{test}}$ («ft», **primaria en todas las hipótesis de esta fase**).

## 4. Políticas (`phase5c/policies5c.py`)

| Condición | Presupuesto | A (y placebo) | Brazos B |
|---|---:|---|---|
| `ei15` | 15 | GP-EI local congelado | mezcla, ICM 0,5 y **πBO** |
| `ucb15` | 15 | GP-UCB local | mezcla-UCB e ICM-UCB |
| `ei30` | 30 | GP-EI local | mezcla, ICM 0,5 y πBO |

**GP-UCB** (κ = 2, fijado de antemano y sin ajustar en el piloto):
- los modelos archivados no cambian, solo la adquisición, que pasa a ser μ + κσ;
- local e ICM usan la predictiva del modelo;
- la mezcla usa Σ_j w_j(μ_j + κσ_j), la misma regla de mezcla que su EI archivado (Σ_j w_j EI_j).

**πBO** (valores por defecto del artículo):
- adquisición EI_local(x) · π(x)^{β/n};
- π es una gaussiana sobre la rejilla normalizada, centrada en la mejor configuración de la fuente (argmax de su tabla media), con desviación 0,25 por coordenada (25 % del dominio);
- β = N/10, con N el presupuesto, y n es el número de observaciones hechas (3 tras el prefijo);
- al crecer n, el prior se aplana y πBO tiende al GP-EI local.

**Comprobación obligatoria**, que aborta el dataset si falla: `ei15` con «f» reproduce exactamente c₀ y los costes archivados de la fase 3 para placebo, mezcla e ICM con ρ = 0 y ρ = 1 en los 200 episodios. Con ρ = 1, el placebo reproduce la trayectoria de A en todas las condiciones.

## 5. Episodios (`phase5c/episodes5c.py`)

Por dataset y condición:
- A sobre ξ;
- cada brazo sobre $\eta_\rho$, con ρ ∈ {0, 1};
- costes con «f» y con «ft», redondeados a 7 decimales como en la fase 3;
- solapamiento de consultas con A con ρ = 1.

## 6. Hipótesis confirmatorias (P1, puntuación «ft», Holm al 0,05 sobre K1–K5)

**Cambio de decisión:** la definición de la fase 3 (`study/analysis.py`). Hay cambio si las decisiones con ρ = 0 y ρ = 1 caen a lados distintos de α **y** el intervalo bootstrap pareado al 95 % de h(1) − h(0) excluye 0. El bootstrap usa 2.000 remuestreos de episodios con la semilla `seed_of("boot", panel, objetivo, "nearest")`.

| | Enunciado | Test |
|---|---|---|
| **K1** (B1) | `ei15`: la proporción de datasets con cambio en algún brazo primario (mezcla o ICM) es > 0,05 | binomial exacto unilateral |
| **K2** (B3) | `ei15`: la proporción de datasets con cambio de πBO es > 0,05 | binomial exacto unilateral |
| **K3** (B3) | `ei15`: la media de $h_{\pi BO}(0)-h_{\pi BO}(1)$ es > 0 | t unilateral sobre datasets |
| **K4** (B2) | `ucb15`: como K1 | binomial exacto unilateral |
| **K5** (B2) | `ei30`: como K1 | binomial exacto unilateral |

**Predicciones de la teoría** (fases 3–4): la sensibilidad al acoplamiento exige que el brazo ensombrezca al local.
- Se espera que K1, K4 y K5 se respalden a través de la mezcla, siempre que el daño del placebo con mundos independientes supere α en suficientes datasets.
- Para πBO, la predicción depende de su solapamiento con el local. En el piloto fue intermedio (≈ 0,3–0,85), así que K2 y K3 quedan abiertas.

Se publica el resultado sea cual sea.

## 7. Análisis secundarios preespecificados (sin corrección)

1. **Puntuación «f» y reproducción.**
   - K1–K5 con «f».
   - `ei15`/«f» debe reproducir el recuento de H1 de la fase 3 (25/157). Si no, hay un error.
2. **Concordancia «f» frente a «ft».** Cambios con cada puntuación y con ambas, acuerdo de decisiones por extremo, correlación de h(0), correlación entre f y $f_{\text{test}}$ y coincidencia del argmax.
3. **Por brazo y condición:**
   - cambios, y cuántos van «rechazar con ρ = 0, aceptar con ρ = 1»;
   - cambios estrictos (A-1 de la fase 3: Clopper–Pearson con cola 0,05/8) y cuántos en la dirección contraria;
   - medianas de h(0) y h(1), media de h(0) − h(1) y solapamiento mediano;
   - daño del placebo.
   - Orden previsto por el mecanismo: media de h(0) − h(1) mayor en la mezcla que en πBO.
4. **P3:** K1–K5 con p sin corregir, como réplica.
5. **Banda con presupuesto 30** (`phase5c/band30.py`, q = 26). Son 50 datasets de P1 elegidos con `seed_of("p5c-band30-subset")`, brazos mezcla e ICM, y mundos base con semilla `p5c-base`.
   - Bernstein con 27 estratos × 100 episodios (2.700 ejecuciones) y, a igual coste que la fase 5, con los primeros 44 episodios por estrato (1.188 ejecuciones).
   - Protegida-6 con 6 nodos × 200 y q = 26.
   - Se compara la longitud decidible con la de Bernstein de la fase 5 (q = 11, n_k = 100) en los mismos datasets.
   - **Techo de aceptación** de las mallas protegidas: $2(N-1)\,(1-(1-\alpha)^{1/q})$ con N nodos.
   - **Tamaño mínimo por estrato** para que la banda pueda aceptar algo: $n_k\ge\ln(\gamma/(2(q+1)))/\ln(1-\alpha)$, es decir, 59 con q = 11 y 67 con q = 26.
6. **Tiempos.**

## 8. Exclusiones

Las mismas reglas que en la fase 3. No hay datasets excluidos en P1 ni en P3 (*nearest*). Una tabla de prueba que no pueda generarse tras un reintento excluye el dataset, y se reporta.

## 9. Piloto

3 datasets piloto de P1 y 3 de P3 (fase 2), excluidos. Resultados en `results/phase5c/pilot/`.

**Comprobaciones:**
- la reproducción de la fase 3 pasa en los 6;
- el placebo con ρ = 1 es idéntico en todas las condiciones;
- el ejecutor cronológico de `band30` reproduce `Policies5c.run` con k = 0 y k = q.

**Banco independiente:**
- la correlación entre f y $f_{\text{test}}$ tiene mediana 0,9998 en P1 y 0,999 en P3;
- el argmax coincide en 1 de 3 datasets de P1 y en 3 de 3 de P3.

**Patrones** (sin valor inferencial):

| Brazo | Solapamiento con el local | Comportamiento |
|---|---|---|
| Mezcla | 1,00 en las tres condiciones | ensombrece al local |
| ICM | 0,45–0,81 | h(0) ≈ h(1) |
| πBO | ≈ 0,5 (P1) y ≈ 0,7 (P3) | h(0) − h(1) medio de 0,017 en P1 |

- Cambios de decisión en P1 con «ft»: `ei15` 2/3, `ucb15` 0/3, `ei30` 1/3.
- Con UCB y con presupuesto 30, el daño del placebo con ρ = 0 es menor (mediana 0,065 y 0,08 frente a 0,16 con EI-15).
- **Banda con q = 26** (3 datasets): con n_k = 100 decide 0,38, frente a 0,53 con q = 11. A igual coste (n_k = 44) decide 0, porque con x = 0 la cota de Clopper–Pearson con cola γ/54 ya vale 0,147 > α. Esto motivó añadir el tamaño mínimo por estrato a §7.5 como resultado secundario.

**Cambios decididos con el piloto, antes de congelar:**
- el tamaño mínimo por estrato (§7.5);
- el orden mezcla > πBO (§7.3).

No se tocaron κ, los parámetros de πBO, δ, α, ni las hipótesis K1–K5, que estaban fijadas antes del piloto.

**Tiempos con un proceso por dataset:** 70 s en episodios (las tres condiciones) y unos 200 s en `band30`.

**Previsión con 4 procesos:**

| Bloque | Tiempo |
|---|---|
| Tablas de prueba de P1 | ≈ 32 min |
| Tablas de prueba de P3 | ≈ 28 min (2,1 h y 1,8 h de CPU en la fase 3) |
| Episodios de P1 | ≈ 46 min |
| Episodios de P3 | ≈ 20 min |
| `band30` | ≈ 42 min |

## 10. Potencia

K1, K4 y K5 tienen la estructura de H1 (n = 157).

| Proporción real de cambios | 0,10 | 0,12 | 0,15 |
|---|---:|---:|---:|
| Potencia con α = 0,05 (valor crítico ≥ 14) | 0,71 | 0,91 | 0,99 |
| Potencia con el nivel de Holm más estricto, 0,01 (valor crítico ≥ 16) | 0,51 | 0,79 | 0,97 |

- En la fase 3, H1 dio 25/157 = 0,159 con «f».
- K2 y K3 no tienen una referencia previa fiable: el piloto tiene n = 3.
- En K3, con la desviación piloto (≈ 0,035), el error estándar es ≈ 0,003 y se detecta una media de ≈ 0,008.

## 11. Reproducción

Desde `coupling_paper/`:

```bash
sha256sum -c phase5c/FROZEN_CODE5C.sha256
```

```bash
bash phase5c/run_phase5c.sh <python> <caché-del-corpus>
```

El script ejecuta, en orden, las tablas de prueba, los episodios de P1 y P3, la banda con presupuesto 30 y el análisis. Salidas en `results/phase5c/confirmatory/`.
