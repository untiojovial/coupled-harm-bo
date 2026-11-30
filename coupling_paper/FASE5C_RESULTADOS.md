# Fase 5c: banco independiente, generalidad y transferencia segura publicada

El protocolo [`PROTOCOL5C.md`](PROTOCOL5C.md) se congeló en el commit `931b877` (29-11-2026). Antes de cada bloque se comprobaron las huellas de `phase5c/FROZEN_CODE5C.sha256` y de `study/FROZEN_CODE.sha256`. **No hay desviaciones** ([DEVIATIONS.md](DEVIATIONS.md)).

- **Datos:** `results/phase5c/confirmatory/`.
  - `tables_test/`: el banco independiente; P1 157 y P3 69 tablas, sin fallos.
  - `episodes/`: P1 y P3.
  - `band30/`: 50 datasets de P1.
- **Análisis final:** `analysis5c.json`.
- **Exploratorio:** `exploratory5c.json`, que genera `phase5c/exploratory5c.py`, fuera del código congelado (X1–X4).
- **Piloto** (excluido): `results/phase5c/pilot/`.

Notación:
- «ft» puntúa el coste con $f_{\text{test}}$, la media de 10 particiones nuevas. Es la puntuación primaria.
- «f» puntúa con la misma tabla que observa el optimizador, como en la fase 3.
- La «mezcla» es el brazo de transferencia adaptativa.
- El «placebo» es el GP local contra sí mismo; en las tablas por brazo figura como `local`.

Estado: **fase 5c completa** ✅. Balance en §8.

## 1. Hipótesis confirmatorias (P1, «ft», Holm sobre K1–K5)

| Hipótesis | Estadístico | p | p Holm | ¿Respaldada? |
|---|---|---:|---:|---|
| **K1** (B1). `ei15`: cambios de decisión en mezcla o ICM > 5 % | **23/157 = 14,6 %** | 3,9·10⁻⁶ | 1,6·10⁻⁵ | **Sí** |
| **K2** (B3). `ei15`: cambios de πBO > 5 % | 7/157 = 4,5 % | 0,67 | 0,67 | No |
| **K3** (B3). `ei15`: media de $h_{\pi BO}(0)-h_{\pi BO}(1)$ > 0 | **+0,0127** (sd 0,031) | 4,5·10⁻⁷ | 2,2·10⁻⁶ | **Sí** |
| **K4** (B2). `ucb15`: como K1 | **18/157 = 11,5 %** | 9,3·10⁻⁴ | 2,8·10⁻³ | **Sí** |
| **K5** (B2). `ei30`: como K1 | 13/157 = 8,3 % | 0,052 | 0,10 | No |

**Lectura.**
- **K1. El banco independiente no elimina el fenómeno.** Hay 23 cambios con «ft» frente a 25 con «f». Los cambios de la fase 3 no son un artefacto de puntuar con la misma tabla que observa el optimizador.
- **K4. Se mantiene con otra adquisición:** GP-UCB con κ = 2.
- **K5.** Con presupuesto 30 el efecto se debilita en P1 y no sobrevive a Holm. En P3 sí se replica (§5).
  - La predicción del protocolo (§6) llevaba una condición: que el daño del placebo con mundos independientes supere α en suficientes datasets.
  - Con presupuesto 30 el placebo supera α en 17/157, frente a 26 con presupuesto 15. Su daño medio baja de 0,053 a 0,036.
  - Con más presupuesto, el GP local converge mejor y la dispersión del regret entre mundos baja frente a δ. Es el mismo mecanismo que deja a P2 por debajo de δ.
- **K2 y K3. πBO es sensible al acoplamiento en media, pero rara vez cambia la decisión.**
  - Su desplazamiento medio es +0,013, unas tres veces menor que el de la mezcla (+0,043).
  - Sus cambios de decisión (4,5 %) no superan el 5 %.
  - Es lo que predice el mecanismo: con presupuesto 15, πBO comparte con el local una mediana del 58 % de sus consultas, frente al 98,5 % de la mezcla.

## 2. Sanidad

- **Reproducción de la fase 3.** `ei15`/«f» reproduce exactamente el c0 y los costes de la fase 3 de local, mezcla e ICM con ρ ∈ {0, 1}, en los 226 datasets. La comprobación es por episodio y, si falla, aborta la ejecución.
  - El recuento de K1 con «f» es **25/157**, el de H1 de la fase 3 (§7.1 del protocolo).
  - Por brazo salen 24 cambios en la mezcla y 3 en ICM.
- **Placebo con ρ = 1:** idéntico al local en todos los episodios y condiciones.
- **Banda con presupuesto 30:** el ejecutor cronológico reproduce la ejecución directa con k = 0 y k = q en las 100 curvas.
- **Banco independiente:** la correlación mediana entre f y $f_{\text{test}}$ por dataset es 0,998 en P1 y 0,999 en P3. El argmax coincide en 65/157 (P1) y 42/69 (P3). $f_{\text{test}}$ es, por tanto, el mismo objetivo con otra realización del ruido de partición, no otro problema.

## 3. Banco independiente (B1): «f» frente a «ft»

| P1 | Cambios «f» | Cambios «ft» | En ambos | Acuerdo de decisiones (por extremo) | corr h(0) |
|---|---:|---:|---:|---:|---:|
| `ei15` placebo | 25 | 26 | 19 | 0,959 | 0,87 |
| `ei15` mezcla | 24 | 22 | 16 | 0,952 | 0,86 |
| `ei15` ICM | 3 | 3 | 1 | 0,885 | 0,91 |
| `ei15` πBO | 7 | 7 | 4 | 0,892 | 0,85 |
| `ucb15` mezcla | 19 | 18 | 14 | 0,959 | 0,86 |
| `ei30` mezcla | 13 | 12 | 8 | 0,962 | 0,83 |
| `ei30` πBO | 4 | 7 | 2 | 0,904 | 0,85 |

En P3 (resto en `analysis5c.json`), la mezcla da 13 / 15 / 11 con `ei15` y el acuerdo es 0,957. Todas las combinaciones de brazo y condición quedan entre 0,906 y 0,978.

**Lectura.**
- El **recuento** de cambios es estable al cambiar de banco: 22–24 en la mezcla.
- Su **identidad** por dataset lo es menos: 16 de los 22–24 coinciden. Un cambio exige que h(0) esté por encima de α y h(1) por debajo, con un IC que excluya 0. Los datasets cerca del umbral entran y salen según la realización del ruido de evaluación.
- Por eso el artículo debe presentar los cambios como **frecuencia** en una población de problemas, no como etiqueta fiable de cada dataset.

## 4. Por brazo y condición («ft»)

**P1 (157 datasets)**

| Condición | Brazo | Solapamiento mediano | h(0) mediano | h(1) mediano | h(0) − h(1) medio | Cambios (rechazar en 0 → aceptar en 1) | Estrictos (A-1) | Estrictos inversos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ei15` | placebo | 1,00 | 0,020 | 0 | +0,053 | 26 (26) | 14 | 0 |
| | mezcla | 0,985 | 0,025 | 0 | **+0,043** | 22 (22) | 10 | 0 |
| | πBO | 0,58 | 0,035 | 0,025 | +0,013 | 7 (7) | 3 | 0 |
| | ICM | 0,56 | 0,025 | 0,025 | +0,005 | 3 (3) | 0 | 0 |
| `ucb15` | placebo | 1,00 | 0,015 | 0 | +0,043 | 20 (20) | 9 | 0 |
| | mezcla | 0,984 | 0,020 | 0 | **+0,035** | 18 (18) | 7 | 0 |
| | ICM | 0,57 | 0,025 | 0,020 | +0,004 | 1 (1) | 0 | 0 |
| `ei30` | placebo | 1,00 | 0,010 | 0 | +0,036 | 17 (17) | 10 | 0 |
| | mezcla | 0,994 | 0,010 | 0 | **+0,030** | 12 (12) | 7 | 0 |
| | πBO | 0,76 | 0,005 | 0,005 | +0,013 | 7 (7) | 1 | 0 |
| | ICM | 0,76 | 0,005 | 0,005 | +0,006 | 4 (4) | 0 | 0 |

**P3 (69 datasets)**

| Condición | Brazo | Solapamiento | h(0) − h(1) | Cambios | Estrictos | Inversos |
|---|---|---:|---:|---:|---:|---:|
| `ei15` | placebo / mezcla / πBO / ICM | 1,00 / 0,989 / 0,56 / 0,52 | +0,087 / **+0,069** / +0,013 / +0,004 | 20 / 15 / 5 / 0 | 14 / 7 / 0 / 0 | 0 |
| `ucb15` | placebo / mezcla / ICM | 1,00 / 0,990 / 0,51 | +0,074 / **+0,055** / +0,005 | 15 / 10 / 1 | 11 / 6 / 0 | 0 |
| `ei30` | placebo / mezcla / πBO / ICM | 1,00 / 0,994 / 0,76 / 0,77 | +0,064 / **+0,051** / +0,009 / +0,006 | 16 / 11 / 4 / 1 | 13 / 7 / 0 / 0 | 0 |

**Dirección.** En las 44 combinaciones de panel, condición, brazo y puntuación, **todos** los cambios van en la dirección «rechazar con ρ = 0, aceptar con ρ = 1». **No hay ningún cambio estricto inverso.** Medir el daño con mundos independientes nunca hace parecer segura una transferencia que con el mundo compartido se rechaza.

**Orden del mecanismo (secundario preespecificado): mezcla > πBO.** Se cumple en las seis combinaciones de panel y condición con πBO. *Exploratorio X1* (t pareado unilateral, sin corregir):

| | mezcla − πBO | p | datasets > / < | πBO − ICM | p |
|---|---:|---:|---|---:|---:|
| P1 `ei15` | +0,030 | 10⁻¹⁶ | 115 / 13 | +0,0075 | 5·10⁻⁶ |
| P1 `ei30` | +0,017 | 5·10⁻⁹ | 83 / 20 | +0,0067 | 3·10⁻⁵ |
| P3 `ei15` | +0,056 | 5·10⁻⁹ | 61 / 2 | +0,0086 | 0,005 |
| P3 `ei30` | +0,042 | 2·10⁻⁶ | 48 / 3 | +0,0031 | 0,10 |

El orden completo es mezcla > πBO > ICM, como el orden de solapamiento (salvo con `ei30`, donde πBO e ICM tienen el mismo).

*Exploratorio X2: solapamiento y desplazamiento.*
- **Entre brazos**, la relación se mantiene con el banco independiente. Agrupando mezcla, πBO e ICM, el Spearman es 0,41 en P1 y 0,52 en P3 con `ei15`, y 0,17 en ambos con `ei30`.
- Con `ei15`, el desplazamiento medio por tramo de solapamiento en P1 es:

  | Solapamiento | < 0,5 | 0,5–0,7 | 0,7–0,9 | 0,9–0,98 | ≥ 0,98 |
  |---|---:|---:|---:|---:|---:|
  | Desplazamiento | 0,001 | 0,009 | 0,030 | 0,042 | 0,033 |

- **Dentro de cada brazo** la relación es débil y de signo inestable:
  - mezcla: −0,15 a −0,18 en P1, con el solapamiento en el techo;
  - πBO: +0,34 y +0,30 con `ei15`, y −0,03 y −0,25 con `ei30`;
  - ICM: −0,34 a +0,28 entre los dos paneles.
- Esto confirma con un banco independiente lo que ya se vio en la fase 3 (A-2) y la fase 4: el solapamiento ordena **mecanismos**, pero no predice la sensibilidad de un dataset dentro de un método. Se mantiene la retirada de la lectura predictiva por dataset.

*Exploratorio X3: los cambios de la mezcla son los del placebo.*

| | Mezcla | πBO |
|---|---|---|
| P1 `ei15` | 19 de 22 coinciden con un cambio del placebo | 6 de 7 |
| P3 `ei15` | 15 de 15 | 3 de 5 |
| P1 `ei30` | 12 de 12 | 7 de 7 |
| P3 `ei30` | 11 de 11 | 2 de 4 |

Es la réplica, con banco independiente, de E5 de la fase 3: en esos datasets la transferencia es indistinguible del local en el mismo mundo. Lo que se mide con mundos independientes es el ruido de evaluación que ya tiene el placebo.

## 5. Réplica en P3 (p sin corregir)

| | «ft» | p | «f» | p |
|---|---|---:|---|---:|
| K1 `ei15` | **15/69 = 21,7 %** | 1,3·10⁻⁶ | 13/69 | 3,4·10⁻⁵ |
| K2 `ei15` πBO | 5/69 = 7,2 % | 0,26 | 3/69 | 0,68 |
| K3 `ei15` πBO | **+0,013** | 3,7·10⁻⁵ | +0,010 | 4,3·10⁻⁵ |
| K4 `ucb15` | **10/69 = 14,5 %** | 2,2·10⁻³ | 11/69 | 6,0·10⁻⁴ |
| K5 `ei30` | **11/69 = 15,9 %** | 6,0·10⁻⁴ | 10/69 | 2,2·10⁻³ |

P3 replica K1, K3 y K4 y, a diferencia de P1, también K5. K2 no se replica. Con «f», P3 da 13/69 en K1, el mismo recuento que H1 en la fase 3.

En P3 el placebo daña más (media 0,087 con `ei15`) y conserva un daño de 0,064 con presupuesto 30. Por eso los cambios persisten.

## 6. Banda con presupuesto 30 (q = 26)

50 datasets de P1 × 2 brazos (mezcla e ICM) = 100 curvas.

| Método | Ejecuciones de B por curva | ℓ «f» | ℓ «ft» | Aceptar / rechazar («ft») |
|---|---:|---:|---:|---|
| **Bernstein**, $n_k$ = 100 | 2.700 | **0,757** | **0,721** | 0,702 / 0,019 |
| Bernstein a igual coste que la fase 5, $n_k$ = 44 | 1.188 | 0 | 0,006 | **0** / 0,006 |
| Protegida-6, 6 × 200 | 1.200 | 0,022 | 0,022 | — |
| *Referencia:* Bernstein de la fase 5 (presupuesto 15, q = 11, $n_k$ = 100), mismos datasets y brazos | 1.200 | 0,615 | — | — |

**Techos de aceptación de las mallas protegidas** (Proposición 2):

| | 6 nodos | 12 nodos | 24 nodos |
|---|---:|---:|---:|
| q = 11 | 0,095 | 0,210 | 0,438 |
| q = 26 | 0,040 | 0,089 | 0,186 |

**Lectura.**
- **La Proposición 4 se cumple en los datos.** Con $n_k$ = 44 < $n_{\min}$ = 67, ninguna de las 100 curvas acepta nada, con ninguna puntuación. Solo una curva rechaza en algún tramo.
- **Pagando el tamaño mínimo** ($n_k$ = 100 ≥ 67), la banda vuelve a decidir la mayor parte de [0, 1]:
  - 63 curvas («ft») y 70 («f») se aceptan en todo el intervalo;
  - 14 no se deciden en ningún punto;
  - 3 rechazan en algún tramo.
- **La comparación con la fase 5 no es a igual coste ni sobre la misma curva**, porque el presupuesto 30 es otro problema con daños más bajos. Solo muestra que el escalado en q tiene un coste lineal, $(q+1)\,n_{\min}$, y que cumplido ese coste la banda sigue siendo informativa.
- **Protegida-6** se queda en 0,022, por debajo de su techo de 0,040. Con q = 26, las mallas protegidas son todavía menos útiles que con q = 11.
- **Cruces certificados:** 0 de 100 con q = 26. En esos mismos 100 casos, la fase 5 con q = 11 tampoco tenía ninguno (X4). La submuestra aleatoria no contiene ninguno de los 4 cruces de Bernstein que la fase 5 encontró en P1, así que esta sección no informa sobre cruces.

## 7. Tiempos

| | Segundos por dataset |
|---|---:|
| Episodios `ei15` (4 brazos × 2 extremos × 200) | 15,8 |
| Episodios `ucb15` (3 brazos) | 12,5 |
| Episodios `ei30` (4 brazos) | 36,0 |
| `band30` (Bernstein y Protegida-6, 2 brazos) | 204 |

En total, `band30` suma 2,8 h de CPU.

## 8. Balance de la fase 5c

1. **El resultado central sobrevive a la objeción de «la misma tabla».** Con un banco de evaluación independiente, P1 sigue teniendo un 14,6 % de cambios de decisión (P3, 21,7 %). Siguen concentrados en la mezcla y en la misma dirección.
2. **Generalidad.**
   - Se mantiene con GP-UCB (11,5 % y 14,5 %).
   - Con presupuesto 30 se debilita en P1 (8,3 %, no significativo tras Holm) y persiste en P3 (15,9 %).
   - Esto delimita el fenómeno: su tamaño sigue al daño del placebo, es decir, a la razón entre la dispersión del regret entre mundos y δ. El artículo debe decirlo así, junto con P2.
3. **πBO, el método «seguro» publicado:**
   - con estos presupuestos no ensombrece al local (solapamiento 0,58 con 15 consultas y 0,76 con 30);
   - su dependencia del acoplamiento es real pero pequeña: +0,013, alrededor de un tercio de la mezcla;
   - sus cambios de decisión no superan el 5 %.

   **Matiz del titular (A1):** lo que hace que una afirmación de transferencia segura dependa del acoplamiento es el **ensombrecimiento** con el presupuesto evaluado, no la etiqueta de «seguro». El orden mezcla > πBO > ICM se cumple en todos los paneles y condiciones.
4. **Ningún cambio inverso** en ninguna combinación: los mundos independientes sesgan siempre hacia «transferencia negativa».
5. **Banda con q grande:** la Proposición 4 se confirma con datos reales. A igual coste no se acepta nada; con $n_k \ge n_{\min}$ la banda vuelve a ser informativa. Hay que declararlo como coste del método.
6. **Solapamiento:** ordena mecanismos y no predice dentro de un método. Sin cambios respecto a la fase 3.

**Para la fase 6:**
- Figura 4 (solapamiento frente a desplazamiento por brazo, con πBO).
- Figura 5 («f» frente a «ft»).
- §6.4 del manuscrito, con las cifras de este informe.
