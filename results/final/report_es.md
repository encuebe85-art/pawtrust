# PawTrust - calificacion de confianza final

Escenario base, 6% de fraude, seis tipos. 5 semillas; validacion cruzada agrupada por rescatista. Promedio y [minimo - maximo].

| Modelo | PR-AUC | Fraude capturado en el 5% | Honestos marcados: nuevos / establecidos | Honestos marcados: individuales / refugios |
|---|---|---|---|---|
| Lista de verificacion | 0.710 [0.685 - 0.728] | 61% | 6.7% / 1.0% | 1.3% / 1.6% |
| Regresion logistica (todas las senales) | 0.814 [0.768 - 0.846] | 70% | 11.0% / 0.1% | 1.4% / 0.0% |
| Regresion logistica sin antiguedad de cuenta ni datos del animal | 0.770 [0.731 - 0.795] | 66% | 2.2% / 1.0% | 1.7% / 0.2% |
| LightGBM (todas las senales) | 0.811 [0.764 - 0.841] | 70% | 10.1% / 0.1% | 1.3% / 0.1% |

LightGBM supera a la regresion logistica en el 40% de las semillas.

Fraude capturado en el 5% revisado, por tipo:

| Tipo | Lista de verificacion | Regresion logistica (todas las senales) | Regresion logistica sin antiguedad de cuenta ni datos del animal | LightGBM (todas las senales) |
|---|---|---|---|---|
| account_change | 25% | 44% | 35% | 26% |
| inflated_goal | 89% | 83% | 86% | 95% |
| ngo_impersonation | 91% | 92% | 92% | 95% |
| no_closing_docs | 52% | 63% | 50% | 61% |
| recycled_photo | 71% | 86% | 86% | 87% |
| sophisticated | 8% | 32% | 32% | 26% |

## Modelo elegido: regresion logistica sin antiguedad de cuenta ni datos del animal

Senales con mas peso (promedio del valor absoluto de su aporte):

| Senal | Peso |
|---|---|
| individual rescuer or shelter | 1.595 |
| name resembles an established shelter | 1.375 |
| donations go to the clinic or a verified account | 0.537 |
| completeness of the case file | 0.447 |
| rescuer's identity verified | 0.277 |
| share of the goal raised in the first week | 0.268 |
| goal compared with this clinic's typical price | 0.219 |
| goal compared with what this clinic charges for this treatment | 0.216 |
| vet diagnosis provided | 0.203 |
| photo already used by another rescuer | 0.161 |
| where donations are paid | 0.129 |
| rescuer statement provided | 0.092 |

Razones que veria el moderador en los casos de mayor riesgo:

- Caso K01469 (calificacion 0/100; tipo real: recycled_photo): photo already used by another rescuer; case file only 50% complete; donations go to a personal account
- Caso K02849 (calificacion 0/100; tipo real: recycled_photo): photo already used by another rescuer; donations go to a personal account; individual rescuer, not a shelter
- Caso K01455 (calificacion 0/100; tipo real: recycled_photo): photo already used by another rescuer; case file only 50% complete; donations go to a personal account
- El rescatista nuevo honesto con mayor riesgo (caso K02474) obtiene 4/100.

Honestos marcados: porcentaje de casos legitimos que caen en el 5% revisado.
Calificacion: 100 menos el percentil de riesgo del caso entre todas las campanas.
Limite: los fraudes son simulados.
