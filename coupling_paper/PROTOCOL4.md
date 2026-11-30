# Protocolo congelado de la fase 4: generalización y confirmación

**Congelado el 29-11-2026 en el commit que introduce `phase4/FROZEN_CODE4.sha256`**, antes de generar ningún dato confirmatorio de la fase 4. Desde ese commit quedan congelados:
- el código de `phase4/`: `suite.py`, `episodes4.py`, `study_episodes_policies.py`, `analysis4.py` y `analysis_real.py`;
- sus huellas, en `phase4/FROZEN_CODE4.sha256`.

Cualquier cambio posterior se registrará en `DEVIATIONS.md`. El piloto (§4) usó solo las instancias piloto, que quedan excluidas.

## 1. Propósito

1. **Replicar las hipótesis H1 y H2 de la fase 3** en un dominio nuevo, con un acoplamiento distinto y un método estándar adicional.
2. **Someter a prueba confirmatoria lo que en la fase 3 fue exploratorio o falló por diseño:**
   - el moderador de la fase 3 (E6), ahora **manipulado experimentalmente** mediante el nivel de ruido. El nivel se calibra con el daño del placebo, no con la dispersión $s$ (§4);
   - la jerarquía de métricas, con un estadístico insesgado en lugar del rango;
   - un diagnóstico previo calculado solo con ejecuciones locales.
3. **Incorporar lo aceptado del comité F3**, como análisis secundarios:
   - un mundo con partición de validación global;
   - el lema de M;
   - cambios de decisión con lados certificados;
   - H2 dentro de cada brazo.

## 2. Dominio sintético (`phase4/suite.py`)

**Familias.** 24 funciones 2-D clásicas en sus cajas habituales. Es una implementación propia en numpy, no el código oficial de COCO/BBOB.

**Instancias.** Rotación θ ~ U(−π/6, π/6) y desplazamiento t ~ U(−0,1; 0,1)², aplicados en el cuadrado unidad, con semilla derivada de (familia, instancia). En cada familia:
- la instancia 0 es piloto;
- la 1 es fuente;
- las 2–5 son objetivos confirmatorios, lo que da **96 tareas**.

**Utilidad latente.** En la rejilla 8 × 8 de la fase 3 se define $u=1-g/\max g$, con $g=\log_{10}(1+f-\min f)$. Así $u\in[0,1]$ y el óptimo de la rejilla vale 1. El coste es el *simple regret* medio de u en las consultas 4–15, igual que en la fase 3.

## 3. Mundos, acoplamiento, políticas y episodios (`phase4/episodes4.py`)

**Mundo.** Un campo gaussiano estándar ξ sobre las 64 configuraciones; la observación es u(x) + σ ξ_x.

**Acoplamiento OU (Mehler).**
- $\eta_\rho=\rho\xi+\sqrt{1-\rho^2}\zeta$, con ζ común a todos los ρ ∈ {0; 0,25; 0,5; 0,75; 0,9; 1}.
- El prefijo de 3 consultas y su ruido se comparten.

**Regímenes de fuente.**
- *related* (primario): instancia 1 de la misma familia.
- *unrelated* (secundario, solo en el nivel `mid`): instancia 1 de otra familia, elegida con semilla fija.

**Brazos.**
- A: GP-EI local.
- B: `local` (placebo), `transfer` (mezcla archivada) e `icm`, `icm_0.25`, `icm_0.1` (`FixedICMnd`, la clase congelada de la fase 3).
- B: `rgpe`, el RGPE archivado al estilo del tutorial de BoTorch. Su único cambio es un `observe` n-dimensional. Su semilla interna es común a los dos mundos y a todos los ρ.
- Estandarización: con la media y la desviación de la utilidad latente de la fuente. La varianza de ruido del GP es (σ/sd)², con suelo 10⁻⁴; el kernel, la longitud de escala, el suelo de la mezcla y k son los de la fase 3.

**Episodios.**
- 200 por (tarea, nivel, régimen), con semillas `seed_of("p4-episode", tarea, σ, régimen, m)`.
- Diagnóstico previo: 100 pares de ejecuciones locales que comparten solo el prefijo y su ruido, con semillas `seed_of("p4-diag", ...)` disjuntas de las de evaluación. Se calcula $\hat d=\Pr(C'-C>\delta)$.

## 4. Piloto y regla de niveles (`phase4/pilot_summary.py`)

**Piloto.** Instancia 0 de cada familia, régimen *related* y 100 episodios. Hubo dos rondas, las dos anteriores a la congelación:
- ronda 1: σ ∈ {0,003; 0,01; 0,03; 0,1; 0,3};
- ronda 2: σ ∈ {0,0003; 0,001}.

**Primera regla (descartada antes de congelar).** Elegir los candidatos cuya mediana de $s/\delta$ quede más cerca de 0,5, 2 y 8, siendo $s$ la desviación de $D$ del placebo con ρ = 0. **Falló**: incluso con σ = 0,003 la mediana de $s/\delta$ era 5,0. El motivo es que $D$ tiene un átomo en 0 (en el 84 % de los episodios con σ = 0,003) y colas largas. La desviación $s$ mide las colas, no la frecuencia de daño, que es lo que decide (E6 de la fase 3 usaba $s$ de forma exploratoria). Se reporta su elección, que era degenerada: `low` = `mid`.

**Regla congelada.** Para cada σ candidato se calcula la **mediana entre tareas piloto del daño del placebo** $h_0$. Los niveles `low`, `mid` y `high` son los candidatos cuya mediana queda más cerca, en razón logarítmica, de 0,03, 0,15 y 0,35, es decir, por debajo de α, ≈ 1,5α y cerca de la saturación. Los empates se resuelven a favor del σ menor. El daño del placebo es lo que el diagnóstico de G5 estima a partir de ejecuciones locales, de modo que un evaluador puede calcularlo antes de comparar.

**Resultado del piloto:** `results/phase4/pilot/pilot_summary.json` (24 tareas piloto por σ, 100 episodios):

| σ | 0,0003 | 0,001 | 0,003 | 0,01 | 0,03 | 0,1 | 0,3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mediana de $s/\delta$ | 0,32 | 2,94 | 5,03 | 8,38 | 13,8 | 18,8 | 27,3 |
| Mediana del daño del placebo $h_0$ | 0,010 | 0,020 | 0,060 | 0,165 | 0,250 | 0,370 | 0,405 |
| Tareas con cambio de decisión (brazos primarios) | 0 | 0 | 2 | 18 | 12 | 6 | 2 |
| Solapamiento mediano de la mezcla | 1,00 | 1,00 | 1,00 | 0,99 | 0,88 | 0,66 | 0,56 |

En el piloto, todos los cambios de decisión salvo 3 son de la mezcla. ICM y RGPE tienen h(1) ≈ 0,15–0,28: también dañan en el mismo mundo, así que casi nunca cambian de decisión.

**Niveles congelados** (regla congelada): `low` = **0,001**, `mid` = **0,01** y `high` = **0,1**. La primera regla habría elegido 0,0003 / 0,001 / 0,01.

## 5. Estadísticos por tarea (`phase4/analysis4.py`)

**Los de la fase 3,** con δ = 0,005 y α = 0,10:
- h(ρ), PoI(ρ), 𝔼D_ρ;
- intervalo bootstrap pareado de h(1) − h(0);
- regla de cambio de decisión;
- solapamiento, concordancia y cota B.

**Nuevos.**
- *Desplazamientos cuadráticos insesgados:* $\hat\theta_h=\bar d_h^2-s^2_{d_h}/n$, con $d_h=\mathbf 1\{D_1>\delta\}-\mathbf 1\{D_0>\delta\}$. $\hat\theta_p$ se define igual, con $d_p=\kappa(D_0)-\kappa(D_1)$ y $\kappa(D)=\mathbf 1\{D<0\}+\tfrac12\mathbf 1\{D=0\}$.
- *Cambio estricto:* $L(0)>\alpha$ y $U(1)\le\alpha$ con Clopper–Pearson, cola 0,05/12 por límite (3 brazos primarios × 2 extremos × 2 colas).

## 6. Hipótesis confirmatorias

Suite, régimen *related*. Hay **24 conglomerados (familias)**. Corrección de Holm al 0,05 sobre G1–G5.

| | Enunciado | Test |
|---|---|---|
| **G1** | Proporción de tareas con cambio de decisión en algún brazo primario (`transfer`, `icm`, `rgpe`) en el nivel `mid` > 0,05 | t unilateral sobre las 24 medias por familia frente a 0,05 |
| **G2** | Spearman(solapamiento, h(0) − h(1)) > 0 sobre tarea × {transfer, icm, icm_0.25, icm_0.1, rgpe} en `mid` | bootstrap por familias (4.000), unilateral |
| **G3** | Proporción de cambios en `mid` > en `low` (moderador manipulado) | t pareado unilateral sobre medias por familia |
| **G4** | En la mezcla, en `mid`: $\hat\theta_h-\hat\theta_p>0$ (jerarquía corregida) | t unilateral sobre medias por familia |
| **G5** | El diagnóstico previo $\hat d$ predice el cambio de decisión: AUC > 0,5 sobre tarea × nivel | bootstrap por familias (4.000), unilateral |

Una hipótesis se respalda si su p de Holm es < 0,05. Se publican todas, se respalden o no.

**Comprobaciones de sanidad**, que invalidan el análisis si fallan:
- con ρ = 1, el placebo reproduce la trayectoria local en todos los episodios;
- se reporta la oscilación de 𝔼D_ρ en ρ;
- en la rama real, el coste local recalculado coincide **exactamente** con el de la fase 3, y los costes con ρ = 0 de los brazos de la fase 3 se reproducen.

## 7. Análisis secundarios preespecificados (sin corrección)

- **Suite:**
  - nivel `high`, con una predicción direccional secundaria que el piloto sugiere: **menos cambios en `high` que en `mid`**. Con mucho ruido la mezcla deja de ensombrecer al GP local (el solapamiento cae), así que h(1) sube y desaparece el cambio. Es una U invertida, no un efecto monótono;
  - régimen *unrelated*;
  - δ ∈ {0; 0,002; 0,01; 0,02};
  - cambios estrictos (G1-estricto);
  - H2 dentro de cada brazo;
  - curvas medias del placebo de h y de PoI − ½.
- **G6. RGPE sobre P1 real.** Episodios nuevos emparejados con los de la fase 3 (mismas semillas y mundos), con los brazos `local` y `rgpe`:
  - cambios de RGPE, con binomial exacto frente a 0,05;
  - H2 con RGPE añadido;
  - cambios con RGPE como tercer brazo primario.
- **G7. Mundo con partición global en P1** (comité F3, punto 5). Una sola partición r de validación, compartida por todas las configuraciones. B observa el prefijo en r y la continuación en r (ρ = 1) o en una r′ independiente (ρ = 0). Con una sola coordenada refrescable, h(ρ) es **exactamente lineal**. Se reportan:
  - cambios estrictos y por la regla de la fase 3;
  - daño del placebo frente al del mundo por configuración, emparejado por dataset;
  - $\hat\theta_h$ frente a $\hat\theta_p$.
- **G8. Lema de M** (comité F3, §5). En la rama real, para los seis brazos, se calcula M en ρ = 0: lecturas 4–14 que hacen A y B con observaciones distintas. Se reportan:
  - violaciones de $|h(\rho)-h(0)|\le\mathbb E_0[1-(1-\rho)^M]$, en total y más allá de 2 errores estándar;
  - la fracción de casos en que la cota es < 1;
  - Spearman dentro de cada brazo entre 𝔼₀M y \|h(1)−h(0)\|.

  En los cuatro brazos de la fase 3, los desplazamientos de h ya se habían observado; el predictor M es nuevo.
- **R1.** Reanálisis descriptivo de los paneles de la fase 3 con $\hat\theta$. Son datos ya vistos y no es confirmatorio.

## 8. Potencia

G1, G3 y G4 usan medias por familia con 24 conglomerados. Potencia exacta de G1 (t no central, 23 g.l.), con α = 0,05 / α de Holm más estricto = 0,01:

| Tasa real de cambios en `mid` | Desviación entre familias 0,10 | 0,15 | 0,20 |
|---|---|---|---|
| 0,10 | 0,77 / 0,49 | 0,48 / 0,22 | 0,32 / 0,12 |
| 0,15 | 1,00 / 0,99 | 0,94 / 0,77 | 0,77 / 0,49 |
| 0,20 | 1,00 / 1,00 | 1,00 / 0,99 | 0,97 / 0,87 |

Si la tasa real es ≈ 0,10, G1 tiene poca potencia. Es un riesgo declarado: no se aumenta el tamaño después de ver los datos.

El piloto, con una tarea por familia, informa de la tasa pero no de la variación entre familias. En el piloto, los cambios de decisión en `mid` fueron 18/24 y en `low` 0/24. Si se mantienen aunque sea a la mitad, G1 y G3 tienen potencia ≈ 1. No hay base piloto para G4 ni G5 más allá de su dirección esperada.

## 9. Exclusiones

- Una tarea se excluye solo si su utilidad latente es constante en la rejilla. Por construcción no ocurre.
- No se excluye ninguna tarea ni ningún dataset por sus resultados.

## 10. Reproducción y coste

Desde `coupling_paper/phase4/`, con los mismos hilos que en la fase 3:

```bash
python episodes4.py confirmatory --out ../results/phase4/confirmatory/episodes --chunk K --nchunks 4
```

```bash
python episodes4.py real --out ../results/phase4/confirmatory/real
```

```bash
python episodes4.py global --out ../results/phase4/confirmatory/global
```

```bash
python analysis4.py ../results/phase4/confirmatory/episodes --out ../results/phase4/confirmatory/analysis4.json --stage confirmatory
```

```bash
python analysis_real.py --rgpe ../results/phase4/confirmatory/real --global-split ../results/phase4/confirmatory/global --out ../results/phase4/confirmatory/analysis_real.json
```

Coste estimado:
- suite: ≈ 150 s de CPU por trabajo y 384 trabajos, ≈ 4 h de reloj en 4 núcleos;
- rama real: ≈ 1 h;
- partición global: ≈ 0,5 h.

Se ejecuta en bloques de menos de 2 h. Los resultados son deterministas dadas las semillas, y cada trabajo se escribe de forma atómica.
