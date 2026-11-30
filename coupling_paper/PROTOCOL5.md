# Protocolo congelado de la fase 5: herramientas de certificación

**Congelado el 29-11-2026 en el commit que introduce `phase5/FROZEN_CODE5.sha256`**, antes de generar ningún dato confirmatorio de la fase 5. Desde ese commit quedan congelados:
- el código de `phase5/`: `band.py`, `trees.py`, `validate_trees.py`, `episodes5.py`, `prg.py`, `analysis5.py` y `run_phase5.sh`;
- sus huellas, en `phase5/FROZEN_CODE5.sha256`.

Cualquier cambio posterior se registrará en `DEVIATIONS.md`. El piloto (§9) usó solo los datasets piloto de la fase 2 y casos de árboles de desarrollo, que quedan excluidos.

## 1. Propósito

La pregunta editorial es la del comité F3: «¿en qué condiciones de evaluación sigue siendo aceptable transferir?», respondida con incertidumbre cuantificada.

1. **Validar** que una banda de Bernstein cubre la curva de daño h(ρ) **simultáneamente en todo ρ ∈ [0, 1]**. La validación repite experimentos completos en mundos con verdad exacta, incluidos casos adversarios.
2. **Comparar a igual coste** cuánto de [0, 1] permite decidir (aceptar o rechazar la transferencia), frente a las alternativas válidas basadas en simulación directa con malla.
3. **Secundaria (PLAN, fase 5b):** probar la compuerta PRG del borrador C sobre los paneles reales, con el criterio de descarte que fijó el propio borrador.

## 2. Base teórica

- **Mundo y acoplamiento:** los de la fase 3, con refresco discreto por configuración. El prefijo de 3 consultas y sus observaciones se comparten.
- **q = 11 revelaciones influyentes:** las lecturas 4–14. La observación de la lectura 15 ya no cambia las selecciones ni el coste.
- **Representación** (comité F3, §3):
  $$h_\delta(\rho)=\sum_{k=0}^{q}\binom qk\rho^k(1-\rho)^{q-k}a_k,\qquad a_k\in[0,1].$$
  Aquí $a_k$ es la probabilidad de daño cuando exactamente k de las q revelaciones cronológicas de B conservan el valor del mundo de A, con máscara uniforme entre las palabras de peso k.
- **Cota entre nodos:** $|h(r)-h(s)|\le1-(1-|r-s|)^q$, por monedas comunes en las q revelaciones.
- **Fuera de alcance:** OU y el mundo con partición global (G7, donde h es lineal) no usan esta banda.

## 3. Métodos comparados (`phase5/band.py`)

γ = 0,05 de cobertura familiar por curva, δ = 0,005 y α = 0,10. Cada curva es un (dataset, brazo).

| Método | Datos | Banda |
|---|---|---|
| **Bernstein** | 12 estratos k = 0..11 × 100 episodios | Clopper–Pearson unilateral por coeficiente con cola γ/24. Los polinomios con los coeficientes inferiores y superiores cubren la curva para todo ρ (cota de unión). |
| **Protegida-6** | 6 nodos (0; 0,25; 0,5; 0,75; 0,9; 1) × 200 | Clopper–Pearson por nodo con cola γ/12, extendido con la cota entre nodos; mejor envolvente de los nodos. |
| **Protegida-12** | 12 nodos j/11 × 100 | Igual, con cola γ/24. |
| **Protegida-24** | 24 nodos j/23 × 50 | Igual, con cola γ/48. |
| **LP-12** (secundaria) | los datos de Protegida-12 | Se añade la restricción estructural de que h es un polinomio de Bernstein de grado q con coeficientes en [0, 1]. Las cotas se obtienen por programación lineal. |
| **DKW** (secundaria) | los datos de Bernstein | Banda DKW bilateral por estrato, simultánea en δ. |

**Coste igual.** Cada método usa **1.200 ejecuciones de B por curva**, que es el coste del diseño directo de la fase 3 (6 ρ × 200). Las ejecuciones de A (200 mundos base) se comparten entre métodos y brazos.

**Decisión y longitud decidible.**
- En un conjunto I se acepta si la cota superior es ≤ α en todo I, se rechaza si la inferior es > α en todo I, y en otro caso se abstiene.
- La **longitud decidible** ℓ es la medida de la parte certificada de [0, 1].
- **Bernstein y DKW:** partición uniforme en 1.000 trozos. En cada trozo, los coeficientes restringidos por de Casteljau acotan el polinomio.
- **LP-12:** 200 trozos, con 12 programas lineales por trozo certificable. Como referencia de resolución se reporta también Bernstein con 200 trozos.
- **Protegidas:** conjuntos exactos, como uniones de intervalos.
- **Margen numérico:** 10⁻⁹ hacia fuera en todas las comparaciones.
- **Cruce certificado:** la banda acepta en algún trozo y rechaza en otro.

## 4. Datos reales y generador (`phase5/episodes5.py`)

**Paneles.**
- P1: SVC, 157 datasets.
- P3: SVR, 69 datasets, de otra familia de datos.

En ambos se usa el régimen *nearest*, con la fuente de la fase 3. Los brazos B son `transfer` (mezcla) e `icm` (ICM 0,5), y A es el GP-EI local. Las políticas, las tablas y la estandarización son las congeladas de la fase 3. No hay exclusiones: ningún dataset tiene objetivo constante.

**Mundos base** i = 0..199, con semilla `p5-base`: prefijo, campo de referencia x, campo fresco z y uniformes u por configuración.

**Por método:**

| Método | Mundos base | Construcción |
|---|---|---|
| Bernstein | 0..99 | En el estrato k, máscara uniforme de k entre las q ranuras cronológicas (semilla `p5-mask`). La ranura s conserva x en la s-ésima revelación nueva de B; si no, toma z. |
| Mallas | Protegida-12: 0..99 · Protegida-24: 0..49 · Protegida-6: 0..199 | η = x donde u < ρ y z en el resto (generador de la fase 3). |
| Puntos ocultos | 400 mundos independientes (semilla `p5-hidden`) | ρ ∈ {0,15; 0,4; 0,65; 0,95}, que no son nodos de ningún método. Sirven de referencia de alta precisión. |

**Se guardan:**
- D = C_B − C_A sin redondear;
- D7, con los costes redondeados a 7 decimales como en la fase 3. El daño es D7 > δ;
- tiempos y número de ejecuciones por método.

**Comprobación.** En el mundo base 0 de cada brazo, el ejecutor cronológico con k = 0 y con k = q reproduce `Policies.run` congelado sobre los campos correspondientes. Si falla, se aborta el dataset.

## 5. Validación exacta (V1, `phase5/trees.py`, `phase5/validate_trees.py`)

**Mundos.** n coordenadas uniformes en {0..R−1}, y A y B árboles de decisión adaptativos. El refresco y la máscara cronológica son los del §4, y q es la profundidad de B. Los coeficientes $a_k$ y h(ρ) se calculan por enumeración exacta; la identidad de Bernstein se comprueba contra el generador por coordenadas.

### 5.1 Casos

**Tres ejemplos fijos del comité:**
- máximo interior $(1+\rho)^2(1-\rho)/64$, con α = 1/60;
- curva convexa $(1-\rho)^2/16$, con α = 1/32;
- árbol adaptativo de coeficientes (3/8, 1/4, 0).

**Pares aleatorios.** Se generan con la semilla de `make_cases(1, "p5-trees-confirmatory")` y se clasifican **por su curva exacta**, sin usar datos, en estas categorías:

| Categoría | Casos | Criterio |
|---|---:|---|
| *interior* | 4 | máximo > max(h(0), h(1)) + 0,015; α del caso a medio camino, para que los dos extremos sean admisibles y el interior no |
| *crossing* | 4 | h(0) y h(1) a lados distintos de 0,10, con margen 0,03 |
| *hugging* | 4 | \|h − 0,10\| < 0,03 en todo [0, 1] |
| *low* | 3 | máximo < 0,03 |
| *high* | 3 | mínimo > 0,3 |
| *random* | 4 | el resto |
| *deep* | 2 | q = 7 |

### 5.2 Experimentos

- Por caso y por $n_k$ ∈ {30, 100}: **2.000 experimentos completos** de cada método, a igual presupuesto (q+1)·$n_k$.
- LP-12: solo en los primeros 50 experimentos con $n_k$ = 100.
- **Se miden:**
  - descobertura de la curva (en 2.001 puntos) y de los coeficientes;
  - error de decisión: aceptar un trozo cuyo máximo exacto supera α, o rechazar uno cuyo mínimo no lo supera;
  - longitud media.

**V1 (validez).** Para la banda de Bernstein, en cada (caso, $n_k$) se hace una prueba binomial exacta unilateral de H0: descobertura ≤ 0,05, con Holm sobre las 54 pruebas (27 casos × 2 tamaños).
- **La validez queda refutada** si alguna se rechaza.
- Las demás bandas se reportan con el mismo formato, sin prueba.

## 6. Hipótesis confirmatorias de utilidad (Holm sobre B2–B3)

Para cada dataset, d = media sobre los dos brazos de ($\ell_{\text{Bernstein}}-\ell_{\text{mejor protegida}}$). La mejor protegida es, **para cada curva**, la mejor de Protegida-6, -12 y -24. Esta elección por oráculo favorece a la competidora, así que el contraste es conservador para Bernstein.

- **B2 (P1).** La media de d es mayor que **0,05**, el margen de utilidad. Prueba t unilateral sobre los 157 valores de d. IC bootstrap por dataset.
- **B3 (P3).** Lo mismo en los 69 datasets de P3, como réplica en una familia de datos externa.

**Regla de decisión del PLAN.** La banda pasa a contribución central solo si B2 se respalda. Si no, se reporta como límite.

## 7. Análisis secundarios preespecificados (sin corrección)

1. **S1. Equivalencia de Bernstein y LP-12** (TOST con margen ±0,05 sobre la media de d_LP; añadida antes de congelar, a la vista del piloto, §9). Separa el valor del muestreo por estratos del valor del teorema estructural, que LP-12 también usa. Interpretación fijada de antemano:
   - si hay equivalencia, la ganancia frente a las mallas protegidas se debe al teorema de grado q y no al diseño por estratos, y el manuscrito la atribuye así;
   - si Bernstein supera a LP-12 por más del margen, el diseño por estratos aporta por sí mismo;
   - si LP-12 supera a Bernstein, se recomienda la malla con la restricción estructural.
2. Bernstein frente a cada malla protegida; longitudes de aceptación y de rechazo; longitud media por brazo.
3. **Cruces certificados.** Datasets (con algún brazo) y curvas, por método. Se comparan con los 10/157 cambios estrictos de los extremos en la fase 3.
4. **DKW frente a Clopper–Pearson** con δ = 0,005, y área decidible en (ρ, δ) ∈ [0, 1] × [0, 0,02] para DKW.
5. **Precisión puntual en los nodos directos.** Anchura de banda de Bernstein frente al intervalo directo de Protegida-6.
6. **Validez en datos reales, en los puntos ocultos:**
   - banda de Bernstein disjunta del IC al 99 % de la referencia;
   - decisión certificada contradicha por la referencia;
   - RMSE de la estimación puntual (Bernstein frente a interpolación lineal de las mallas de 6 y 12 nodos).
7. **Coste:** ejecuciones de A y B y segundos por método.
8. **V1** para las mallas protegidas y LP-12.

## 8. Compuerta PRG (fase 5b, secundaria; `phase5/prg.py`)

**Decisión.** Se toma en t = 3, tras el prefijo común, en los episodios m = 0..49 de la fase 3. Las semillas son las mismas, así que se reproducen el prefijo y sus observaciones; se comprueba.

**Modelos del mundo** (los de los propios brazos, en escala estandarizada):
- W0: GP local condicionado al prefijo;
- W1: ICM fijo (0,5) condicionado al archivo de la fuente y al prefijo.

Los pesos salen de la verosimilitud marginal exacta del prefijo.

**Rollouts.** S = 16 por modelo. Local, mezcla e ICM continúan desde su estado real tras el prefijo sobre el **mismo** mundo simulado, con acoplamiento por trayectorias. D es la diferencia de coste latente.

**Compuertas** (transferir significa ejecutar el brazo B; si no, se ejecuta el local):
- *nunca*;
- *siempre*;
- **PRG-Bayes:** transferir ⇔ Σ w_j m_j ≤ 0;
- **PRG-robusta:** transferir ⇔ max_j m_j ≤ 0.

**Evaluación.** El coste de la compuerta en cada ρ es el coste archivado en la fase 3 del brazo elegido en ese episodio. El daño es la fracción de episodios con C_compuerta − C_A > δ.

**Hipótesis** (Bonferroni sobre R1 y R2; P1, con los dos brazos agregados y ρ = 1, el acoplamiento del axioma de placebo):
- **R1.** Razón de daños PRG-Bayes / siempre < 0,7. Se respalda si la cota superior bootstrap unilateral al 97,5 % es < 0,7.
- **R2.** Exceso de coste medio de PRG-Bayes sobre la frontera aleatorizada siempre/nunca con el mismo daño < 0. Se respalda si la cota superior al 97,5 % es < 0.

**Regla de descarte del borrador C.** Se abandona la PRG si la razón puntual es > 0,7 o si el exceso es significativamente positivo (cota inferior al 95 % > 0).

**Secundarios:** por brazo, ρ = 0 (dependencia del acoplamiento del daño de la compuerta), P3 y la PRG-robusta. La compuerta por discrepancia del borrador B no se incluye, porque requiere una cohorte de entrenamiento.

## 9. Piloto

El piloto usó los 3 datasets piloto de P1 y los 3 de P3 de la fase 2, excluidos del corpus confirmatorio, y los árboles con la etiqueta `p5-trees-dev`, distinta de la confirmatoria. Ningún dato del piloto entra en el análisis confirmatorio. Resultados en `results/phase5/pilot/`.

| Panel piloto | ℓ Bernstein | ℓ mejor protegida | ℓ LP-12 | ℓ DKW | d medio (DE) |
|---|---:|---:|---:|---:|---:|
| P1 (3 datasets) | 0,53 | 0,05 | 0,51 | 0,08 | 0,48 (0,44) |
| P3 (3 datasets) | 0,70 | 0,06 | 0,71 | 0,03 | 0,64 (0,39) |

**Datos reales:**
- Las comprobaciones del ejecutor cronológico pasan en las 12 curvas.
- Puntos ocultos: 0 de 48 con la banda disjunta de la referencia y 0 decisiones certificadas contradichas.
- En los nodos directos, la banda de Bernstein es un 35–40 % más ancha que el intervalo directo de Protegida-6, que concentra 200 episodios por nodo. Es el precio de cubrir todo el intervalo.

**Árboles de desarrollo** (27 casos × 2 tamaños × 2.000 experimentos):
- Bernstein: descobertura máxima 0,0005 y 0 errores de decisión.
- Mallas protegidas: errores de decisión ≤ 0,017.
- LP-12: errores de decisión ≤ 0,02, con 50 experimentos.

**PRG** (3 + 3 datasets):
- Con ρ = 1, en P1, la razón de daños es 0,63 y el exceso de coste −0,001.
- Con ρ = 0 la razón es 0,95, porque el propio local (*nunca*) ya tiene un daño de 0,12.
- La mezcla tiene D = 0 en todas las simulaciones: ensombrece al local, y la PRG siempre la elige.

**Cambios de diseño decididos con el piloto, antes de congelar:**
- S1 se añade como equivalencia (§7), porque LP-12 empata con Bernstein en el piloto.
- La validación de LP-12 se limita a 50 experimentos por caso por su coste (unos 2 s por experimento).
- El margen de B2–B3 (0,05), el tamaño de estrato y las mallas no cambian.

**Tiempos:** 134–143 s por dataset con un proceso. Son unos 90 min para P1 con 4 procesos (en dos bloques) y unos 40 min para P3. La PRG tarda unos 45 s por dataset.

## 10. Potencia

Se toma como desviación de d la del piloto, 0,44, que es casi la máxima posible.

| Hipótesis | n | Error estándar | Potencia |
|---|---:|---:|---|
| B2 | 157 | 0,035 | 0,99 si la media real de d es 0,2 (cola 0,025, peor caso de Holm) |
| B3 | 69 | 0,053 | 0,81 con media real 0,2 y ≈ 1 con 0,48 |

**S1.** La desviación piloto de d_LP es ≈ 0,04; con 157 datasets el error estándar es ≈ 0,003. La equivalencia es detectable si |media| ≤ 0,04.

**V1.** Con 2.000 experimentos, una descobertura real de 0,08 se detecta con potencia > 0,99 en cada caso, incluso tras Holm.

## 11. Exclusiones

- Datasets con objetivo constante: no hay ninguno en P1 ni en P3.
- Un dataset cuya comprobación del §4 falle se excluye y se reporta.
- Un LP-12 infactible (bandas incompatibles con todo polinomio) no certifica nada y se cuenta.

## 12. Reproducción y coste

Desde `coupling_paper/`:

```bash
bash phase5/run_phase5.sh
```

El script comprueba las huellas de `phase5/` y de `study/` y ejecuta los bloques en orden. Cada bloque dura menos de unos 1,5 h con 4 procesos y se puede reanudar.

**Coste estimado:** unas 2 h 10 min para los episodios reales, unos 45 min para la PRG y unos 25 min para la validación exacta.
