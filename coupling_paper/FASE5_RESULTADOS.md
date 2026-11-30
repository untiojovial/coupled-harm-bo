# Fase 5: resultados de las herramientas de certificación

El protocolo [`PROTOCOL5.md`](PROTOCOL5.md) se congeló en el commit `48f5ac2` (29-11-2026). Antes de cada bloque se comprobaron las huellas de `phase5/FROZEN_CODE5.sha256` y de `study/FROZEN_CODE.sha256`.

**Hay una desviación**, [D5-1](DEVIATIONS.md): en la validación exacta V1, la banda de Bernstein se construyó con una cola equivocada (γ/4.000 en lugar de γ/24). Se registró antes de generar los datos corregidos, se corrigió y la V1 se reejecutó. Los datos reales no están afectados, y se comprobó (§2.3).

- **Datos:** `results/phase5/confirmatory/`.
- **Análisis final:** `analysis5.json`, generado con el código corregido.
- **Salidas congeladas originales:** `trees_asfrozen.json` y `analysis5_asfrozen.json`.
- **Exploratorio:** `exploratory5.json`, que genera `phase5/exploratory5.py`, fuera del código congelado.
- **Piloto** (excluido): `results/phase5/pilot/`.

Estado: **fase 5 completa** ✅. Balance en §5.

## 1. Hipótesis confirmatorias

| Hipótesis | Estadístico | p | ¿Respaldada? |
|---|---|---|---|
| **V1.** Validez de la banda: ninguna descobertura > 0,05 (54 pruebas binomiales, Holm) | Descobertura máxima de la curva **0,035** (`high_3`, $n_k$ = 100) y de los coeficientes 0,048 | Holm mínima = 1 | **Sí** (no refutada) |
| **B2 (P1).** d medio > 0,05 (Holm sobre B2–B3) | d = **0,508** (IC 95 % [0,450; 0,560]), 157 datasets | 4,0·10⁻³⁵ | **Sí** |
| **B3 (P3).** Ídem | d = **0,404** (IC [0,330; 0,484]), 69 datasets | 5,2·10⁻¹³ | **Sí** |
| **R1 (PRG).** Razón de daños PRG-Bayes / siempre < 0,7, con ρ = 1 en P1 (Bonferroni) | **0,762** (cota superior al 97,5 %: 0,809) | — | **No** |
| **R2 (PRG).** Exceso de coste sobre la frontera siempre/nunca < 0 | −0,00013 (cota superior: +0,00004) | — | **No** |

Aquí d es, por dataset, la media sobre los dos brazos de ℓ_Bernstein − ℓ_mejor protegida. La longitud ℓ es la parte decidible de [0, 1].

**Regla de decisión del PLAN.** B2 se respalda, así que la banda de Bernstein pasa a ser contribución central.

**Regla de descarte de la compuerta PRG.** Se dispara, porque la razón puntual es 0,762 > 0,7. La PRG se abandona como contribución (§4).

**Sanidad.**
- El ejecutor cronológico reproduce `Policies.run` con k = 0 y k = q en las 452 curvas.
- La PRG reproduce el prefijo de la fase 3 en los 226 datasets.
- LP-12 es factible en todas las curvas.

## 2. Validez en mundos exactos (V1)

27 casos (3 ejemplos fijos del protocolo y 24 aleatorios por categoría, etiqueta `p5-trees-confirmatory`) × 2 tamaños de estrato × 2.000 experimentos completos. Cada método tiene el mismo presupuesto, (q + 1)·$n_k$.

### 2.1 V1 con la banda del protocolo (corregida, D5-1)

`trees.json`, código corregido.

| | $n_k$ = 30 | $n_k$ = 100 |
|---|---:|---:|
| Descobertura máxima de la curva (γ = 0,05) | 0,028 | 0,035 |
| Descobertura máxima de los coeficientes | 0,040 | 0,048 |
| Error de decisión máximo | 0,0095 | 0,0090 |
| ℓ media, Bernstein | **0,192** | **0,425** |
| ℓ media, mejor protegida por caso | 0,077 | 0,142 |
| ℓ media, LP-12 (50 experimentos) | — | 0,210 |

- **Validez.**
  - Ninguna de las 54 pruebas binomiales rechaza (p de Holm = 1 en todas).
  - La descobertura de los coeficientes se acerca a γ (máximo 0,048 en `interior_1`): la cota de unión es casi ajustada en los coeficientes.
  - La de la curva es menor, porque basta con cubrir la combinación convexa.
  - Los errores de decisión son siempre ≤ que la descobertura, como debe ser.
- **Utilidad por categoría** ($n_k$ = 100, ℓ de Bernstein frente a la mejor protegida):

  | Categoría | Bernstein | Mejor protegida |
  |---|---|---|
  | *high* y *deep* | 0,99–1 | 0,09–1 |
  | *low* | 0,94–0,98 | ≤ 0,065 (LP-12: 0) |
  | *crossing* | 0,02–0,53 | ≤ 0,02 |
  | árbol adaptativo fijo del protocolo | 0,74 | 0,12 (LP-12: 0,40) |

  En los casos *interior* y *hugging* ningún método decide (ℓ ≤ 0,02). Es lo esperado: α está en el nivel que la curva roza.
- **LP-12 en los árboles.** Aquí la distancia con LP-12 es mayor que en los datos reales. Con q entre 2 y 8, repartir (q + 1)·$n_k$ entre 12 nodos deja muy pocos episodios por nodo.

### 2.2 V1 con el código congelado original (banda con cola γ/4.000)

`trees_asfrozen.json`. Es la misma prueba sobre una banda mucho más ancha que la del protocolo.
- Descobertura máxima de la curva: 0,0005; 0 errores de decisión.
- ℓ media: Bernstein 0,165 frente a 0,110 de la mejor protegida.
- En los casos *low* (h < 0,03 con α = 0,10), Bernstein tenía ℓ = 0. Esa anomalía delató el error.

Esta salida solo prueba que una banda más conservadora también es válida. No informa sobre la banda usada en los datos reales.

### 2.3 Mallas protegidas y LP-12 (no afectadas por D5-1)

- **Mallas protegidas:** error de decisión ≤ 0,015 en los 54 (caso, $n_k$).
- **LP-12** (50 experimentos con $n_k$ = 100): error ≤ 0,02 salvo en `interior_3`, con 0,08 (4/50).
  - *Diagnóstico exploratorio (E3):* los 4 errores ocurren en los 4 experimentos de esa submuestra en que los intervalos de los 12 nodos no cubren el h exacto. LP-12 solo garantiza decisiones correctas cuando los nodos cubren, lo que ocurre con probabilidad ≥ 0,95; la descobertura de nodos en los 2.000 experimentos es 0,0255.
  - Es compatible con su garantía. No es un fallo del programa lineal.

**Comprobación de D5-1 en los datos reales.** El análisis con el código corregido (`analysis5.json`) es idéntico campo a campo al congelado (`analysis5_asfrozen.json`) en todo lo que no es V1: los resúmenes de P1 y P3, R1, R2, la PRG y los registros de las 452 curvas. Solo cambia la sección V1.

## 3. Utilidad en datos reales (B2, B3 y secundarios)

Hay 157 datasets en P1 (SVC) y 69 en P3 (SVR), con dos brazos cada uno: mezcla e ICM 0,5. Cada método tiene 1.200 ejecuciones de B por curva.

### 3.1 Longitud decidible media

| Método | P1: ℓ | P1: aceptar / rechazar | P3: ℓ | P3: aceptar / rechazar |
|---|---:|---:|---:|---:|
| **Bernstein** (1.000 trozos) | **0,558** | 0,506 / 0,052 | **0,471** | 0,330 / 0,141 |
| Bernstein (200 trozos) | 0,558 | 0,505 / 0,052 | 0,470 | 0,329 / 0,141 |
| LP-12 (secundaria) | 0,493 | 0,453 / 0,040 | 0,426 | 0,291 / 0,135 |
| Protegida-6 | 0,042 | 0,034 / 0,008 | 0,041 | 0,023 / 0,017 |
| Protegida-12 | 0,040 | 0,031 / 0,009 | 0,048 | 0,019 / 0,029 |
| Protegida-24 | 0,010 | 0 / 0,010 | 0,036 | 0 / 0,036 |
| Mejor protegida por curva | 0,051 | — | 0,067 | — |
| DKW (secundaria) | 0,026 | 0 / 0,026 | 0,076 | 0 / 0,076 |

**Por brazo** (ℓ de Bernstein): P1, mezcla 0,584 e ICM 0,533; P3, mezcla 0,494 e ICM 0,447.

**Bernstein frente a cada malla** (d por malla, con IC 95 %):

| | Protegida-6 | Protegida-12 | Protegida-24 |
|---|---|---|---|
| P1 | 0,517 [0,461; 0,573] | 0,518 [0,463; 0,573] | 0,549 [0,490; 0,609] |
| P3 | 0,430 [0,350; 0,512] | 0,423 [0,344; 0,503] | 0,435 [0,354; 0,520] |

**Por qué fracasan las mallas protegidas.** La protección $1-(1-|r-s|)^{q}$ con q = 11 es muy pronunciada. Un nodo con cota superior U certifica como mucho $1-(1-(\alpha-U))^{1/q}$ a cada lado.
- Incluso con U = 0, eso es 0,0095.
- La longitud máxima posible **de aceptación** es, por tanto, ≈ 0,10 con 6 nodos, ≈ 0,21 con 12 y ≈ 0,44 con 24 (Proposición 10 del manuscrito, `manuscript/jmlr/`).
- Para rechazar, el techo es más holgado: hasta $1-\alpha^{1/q}$ ≈ 0,19 a cada lado de un nodo con L = 1.
- En la práctica, el intervalo de Clopper–Pearson con 50–200 episodios por nodo deja márgenes mucho menores. Protegida-24, con 50 episodios por nodo, no puede aceptar nunca: necesitaría al menos 66 por nodo (Proposición 4).
- Como casi todo lo que decide Bernstein es aceptación (0,51 de 0,56 en P1), la cota entre nodos, que es correcta, resulta inútil a esta escala de q.

### 3.2 S1: Bernstein frente a LP-12 (TOST, margen ±0,05)

| Panel | ℓ_Bernstein − ℓ_LP-12 | IC 95 % | p TOST | ¿Equivalentes? |
|---|---:|---|---:|---|
| P1 | +0,065 | [0,044; 0,090] | 0,90 | No |
| P3 | +0,045 | [0,010; 0,092] | 0,40 | No |

El resultado cae **entre** dos de las interpretaciones fijadas de antemano (§7 del protocolo).
- No hay equivalencia.
- Tampoco se demuestra que Bernstein supere a LP-12 por más del margen: el IC contiene 0,05 en los dos paneles.
- Lo que sí se establece es una ventaja positiva del diseño por estratos, porque el IC excluye 0 en ambos paneles.

**Atribución para el manuscrito.**
- La mayor parte de la ganancia frente a las mallas protegidas se debe a la **restricción estructural de grado q**: LP-12, con los mismos datos que Protegida-12, alcanza el 88 % de la longitud de Bernstein en P1 y el 90 % en P3.
- El muestreo por estratos añade un incremento menor (0,045–0,065), real pero no mayor que el margen demostrado.
- En la práctica, quien ya tenga una malla directa puede recuperar casi toda la ganancia con el LP.

### 3.3 Cruces certificados

Un cruce certificado es un dataset en el que la banda acepta en algún trozo de [0, 1] y rechaza en otro.

| Método | P1 (157) | P3 (69) |
|---|---:|---:|
| Bernstein | 4 | 3 |
| Protegida-6 | 7 | 6 |
| Protegida-12 | 5 | 4 |
| LP-12 | 5 | 3 |
| Protegida-24 y DKW | 0 | 0 |
| Fase 3, A-1 (cambios estrictos entre extremos) | 10 | 7 |

*Exploratorio (E1).*
- **Solapamiento con la fase 3.** Los cruces de la fase 5 se obtienen con mundos base nuevos (semilla `p5-base`), independientes de los de la fase 3. Aun así, caen dentro de los cambios estrictos de la fase 3:
  - Bernstein: 4/4 en P1 y 3/3 en P3;
  - Protegida-6: 7/7 en P1 y 5/6 en P3;
  - LP-12: 5/5 en P1 y 3/3 en P3.
  
  Es una réplica independiente de A-1.
- **Dirección y umbral.** Los 7 cruces de Bernstein son del brazo de mezcla y tienen la misma forma: se **rechaza** en [0, ρ₁] con ρ₁ entre 0,09 y 0,81, y se **acepta** solo en [ρ₂, 1] con ρ₂ entre 0,92 y 0,98. La banda certifica que la transferencia es aceptable únicamente si el mundo de evaluación se comparte casi por completo.

**Por qué Protegida-6 detecta más cruces que Bernstein.** Concentra 200 episodios en cada extremo, y el cruce de estos datos se juega en los extremos. A la pregunta «¿cambia la decisión entre ρ = 0 y ρ = 1?» responde mejor la malla directa. A la pregunta «¿en qué parte de [0, 1] se puede decidir?» responde mucho mejor Bernstein.

### 3.4 Otros secundarios

- **DKW frente a Clopper–Pearson.**
  - Con δ = 0,005, DKW decide 0,026 (P1) y 0,076 (P3), y solo rechaza: su anchura con 100 episodios por estrato (≈ 0,18) nunca deja la cota superior por debajo de α.
  - Su área decidible media en (ρ, δ) ∈ [0, 1] × [0, 0,02] es 0,039 (P1) y 0,076 (P3).
  - La simultaneidad en δ cuesta casi toda la potencia.
- **Precisión puntual en los nodos directos.**

  | Nodo ρ | 0 | 0,25 | 0,5 | 0,75 | 0,9 | 1 |
  |---|---:|---:|---:|---:|---:|---:|
  | P1, Bernstein | 0,125 | 0,122 | 0,118 | 0,111 | 0,104 | 0,099 |
  | P1, directo (Protegida-6) | 0,077 | 0,075 | 0,071 | 0,067 | 0,063 | 0,057 |
  | P3, Bernstein | 0,158 | 0,154 | 0,149 | 0,140 | 0,132 | 0,123 |
  | P3, directo | 0,099 | 0,096 | 0,093 | 0,088 | 0,081 | 0,074 |

  - La banda de Bernstein es un 60–70 % más ancha que el intervalo directo en cada nodo.
  - El piloto lo había subestimado (35–40 %).
  - Es el precio de cubrir todo [0, 1] de forma simultánea.
- **Validez en datos reales** (puntos ocultos ρ ∈ {0,15; 0,4; 0,65; 0,95}, con 400 mundos independientes cada uno):

  | | P1 | P3 |
  |---|---:|---:|
  | Puntos | 1.256 | 552 |
  | Banda disjunta del IC 99 % de la referencia | 0 | 0 |
  | Puntos en un trozo certificado | 715 | 270 |
  | Decisión certificada contradicha por la referencia | 0 | 0 |
  | RMSE puntual: Bernstein / interp. 6 nodos / interp. 12 nodos | 0,019 / 0,016 / 0,020 | 0,026 / 0,022 / 0,028 |

  Como estimador puntual, la interpolación de Protegida-6 es la más precisa, por los 200 episodios por nodo. Bernstein queda en medio.
- **Coste.**
  - Todos los métodos usan 1.200 ejecuciones de B por curva, y comparten las 200 de A.
  - Simulación: ≈ 13 s por método y curva en P1 y ≈ 14,5 s en P3, iguales entre métodos.
  - Certificación: inmediata para Bernstein y las mallas. LP-12 tarda del orden de segundos por curva y domina el tiempo del análisis.

## 4. Compuerta PRG (secundaria)

Decisión en t = 3, en los episodios m = 0..49 de la fase 3. Hay dos modelos del mundo: GP local e ICM 0,5 con el archivo de la fuente, con S = 16 rollouts por modelo. Daño y coste medio de C_compuerta − C_A se agregan sobre los dos brazos.

| Panel, ρ | Razón de daños (cota sup. 97,5 %) | Exceso sobre la frontera (cota sup. 97,5 %; cota inf. 95 %) |
|---|---|---|
| **P1, ρ = 1 (confirmatorio)** | **0,762** (0,809) | **−0,00013** (+0,00004; −0,00028) |
| P1, ρ = 0 | 0,945 (0,987) | −0,00039 (+0,0005; −0,0020) |
| P3, ρ = 1 | 0,599 (0,671) | −0,00087 (−0,00022; −0,00156) |
| P3, ρ = 0 | 0,885 (0,933) | −0,00138 (−0,00024; −0,00403) |

**Por brazo, con ρ = 1** (daño de *siempre* → daño de PRG-Bayes, y fracción de episodios en que transfiere):

| Brazo | P1 | P3 |
|---|---|---|
| Mezcla | 0,013 → 0,010 (97 %) | 0,026 → 0,013 (93 %) |
| ICM 0,5 | 0,063 → 0,048 (70 %) | 0,115 → 0,072 (64 %) |

**Lectura.**
- **Confirmatorio (P1).** R1 y R2 no se respaldan, y la regla de descarte se dispara. La PRG casi siempre elige la mezcla, cuyo daño ya es bajo. En ICM solo filtra una cuarta parte del daño.
- **P3 (secundario).** Ahí sí se cumplirían los dos criterios: razón 0,60 con cota 0,67, y un exceso negativo significativo. No se reinterpreta como éxito, porque el panel confirmatorio fijado era P1. El manuscrito lo reporta como heterogeneidad entre dominios.
- **Con ρ = 0**, la razón se acerca a 1 en los dos paneles, porque *nunca* (el local) ya tiene daño 0,051 en P1 y 0,082 en P3 frente a sí mismo en un mundo independiente. El daño de la compuerta también depende del acoplamiento.
- **PRG-robusta** (secundario; frontera exploratoria, E2).
  - Reduce el daño mucho más: razón 0,25 en P1 y 0,21 en P3.
  - Pero cae **sobre** la frontera aleatorizada siempre/nunca: exceso +0,00005 en P1 y −0,00001 en P3.
  - Renuncia al beneficio en la misma proporción en que evita el daño. No mejora a aleatorizar.

## 5. Balance de la fase 5

**Confirmatorio.**
- V1 se mantiene con la banda del protocolo: descobertura máxima 0,035 < 0,05, ninguna prueba rechazada y error de decisión ≤ 0,0095.
- B2 y B3 se respaldan con márgenes amplios: la banda de Bernstein decide 7–11 veces más de [0, 1] que la mejor malla válida a igual coste.
- R1 y R2 no se respaldan. La PRG se descarta con la regla fijada de antemano.

**Qué pasa a ser contribución central.**
1. **Banda de Bernstein simultánea en ρ.**
   - Es válida en mundos exactos con experimentos completos (V1 corregida).
   - En datos reales, ninguna contradicción en 1.808 puntos ocultos.
   - Útil: decide en promedio el 56 % (P1) y el 47 % (P3) de [0, 1], frente al 5–7 % de las mallas protegidas.
2. **Atribución honesta (S1).** Casi toda la ganancia proviene del teorema de grado q por revelaciones (Teorema 4 del manuscrito), no del diseño de muestreo. LP-12 la recupera en un 88–90 % con datos de malla directa. El diseño por estratos añade 0,045–0,065.
3. **Umbral de acoplamiento certificado.** Donde la decisión cambia, la banda localiza el cambio. La mezcla solo es aceptable con ρ ≳ 0,92–0,98, y se rechaza en una parte sustancial de [0, 1]. Los datasets coinciden con los cambios estrictos de la fase 3 en mundos base independientes. Es la versión cuantitativa de la tesis del paper: la conclusión sobre la transferencia depende de cuánto se comparte el mundo de evaluación.

**Qué no funcionó o quedó débil.**
- **Mallas protegidas.** Con q = 11, la cota entre nodos es demasiado pronunciada. Como alternativa son casi inútiles, y eso hay que decirlo: es la comparación natural que haría un revisor.
- **Puntos concretos.** En un ρ concreto, en particular en los extremos, la malla directa es más precisa (bandas un 60–70 % más estrechas) y detecta más cambios entre extremos (7 frente a 4 en P1). Bernstein no sustituye a la evaluación directa en los extremos; la complementa.
- **DKW.** La simultaneidad en δ con 100 episodios por estrato no deja aceptar nunca.
- **PRG.** Descartada en el panel confirmatorio. Funciona en P3 y la versión robusta cae sobre la frontera. En el manuscrito aparece, como mucho, como resultado negativo o como ilustración en el suplemento.
- **D5-1.** Un error de forma de matriz en el código congelado invalidó la primera V1. Se detectó por una anomalía en los resultados, se registró antes de corregirlo, y se comprobó que los datos reales no estaban afectados. Se declara en el manuscrito como parte del registro de desviaciones.

**Consecuencias para las fases 6–7.**
- El manuscrito incorpora la banda de Bernstein como contribución central (C3 ampliada), con la atribución de S1 y la recomendación práctica: Bernstein para el intervalo; malla directa, o LP sobre la malla, para los extremos.
- Teoría que hay que redactar:
  - representación de Bernstein de grado q;
  - cobertura simultánea por cota de unión y restricción de de Casteljau;
  - techo de la protección entre nodos (§3.1);
  - por qué LP-12 hereda la estructura.
- La PRG sale del cuerpo principal.
- Las fases 6 y 7 requieren el visto bueno del investigador responsable.

**Reproducción.** Desde `coupling_paper/`:

```bash
sha256sum -c phase5/FROZEN_CODE5.sha256
```

```bash
cd phase5 && bash run_phase5.sh
```

El script ejecuta, en orden, la V1, los episodios de P1 (dos bloques) y P3, la PRG de P1 y P3, y el análisis. Con `band.py` corregido (D5-1) reproduce `trees.json` y `analysis5.json`. Los análisis exploratorios se reproducen desde `phase5/` con:

```bash
python exploratory5.py ../results/phase5/confirmatory/analysis5.json ../results/phase5/confirmatory/exploratory5.json
```
