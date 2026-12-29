# PawTrust - LightGBM justo contra la regresion logistica justa (ocho tipos de fraude)

5 semillas, 6% de fraude, validacion agrupada por rescatista. Datos de Adoption: reales.

## Dia 0 (antes de publicar)

| Modelo | PR-AUC [min-max] | Fraude capturado en el 5% | Gana a la elegida | Honestos marcados: nuevos / establecidos | individuales / refugios |
|---|---|---|---|---|---|
| Regresion logistica justa (elegida) | 0.625 [0.587-0.658] | 53% | - | 2.8% / 1.8% | 2.8% / 0.5% |
| LightGBM justo | 0.604 [0.562-0.632] | 51% | 1 de 5 | 3.5% / 1.9% | 3.0% / 0.5% |
| LightGBM justo, arboles chicos | 0.559 [0.547-0.589] | 49% | 0 de 5 | 3.1% / 2.1% | 3.3% / 0.4% |
| Mezcla logistica + LightGBM chico | 0.588 [0.566-0.628] | 51% | 0 de 5 | 3.5% / 2.0% | 3.2% / 0.2% |
| LightGBM con todas las senales (referencia) | 0.691 [0.668-0.728] | 60% | 5 de 5 | 14.5% / 0.5% | 2.3% / 0.3% |

Fraude capturado por tipo:

| Tipo | Regresion logistica justa | LightGBM justo | LightGBM justo, arboles chicos | Mezcla logistica + LightGBM chico | LightGBM con todas las senales |
|---|---|---|---|---|---|
| account_change | 10% | 9% | 11% | 11% | 31% |
| clinic_collusion | 39% | 41% | 35% | 28% | 40% |
| inflated_goal | 78% | 89% | 90% | 88% | 95% |
| ngo_impersonation | 92% | 66% | 61% | 78% | 84% |
| no_closing_docs | 39% | 50% | 59% | 52% | 67% |
| overdiagnosis | 25% | 19% | 11% | 19% | 10% |
| recycled_photo | 80% | 66% | 54% | 68% | 73% |
| sophisticated | 38% | 28% | 20% | 15% | 25% |

## Dia 7 (primera revision)

| Modelo | PR-AUC [min-max] | Fraude capturado en el 5% | Gana a la elegida | Honestos marcados: nuevos / establecidos | individuales / refugios |
|---|---|---|---|---|---|
| Regresion logistica justa (elegida) | 0.627 [0.602-0.663] | 53% | - | 2.1% / 1.9% | 2.7% / 0.5% |
| LightGBM justo | 0.614 [0.576-0.649] | 53% | 2 de 5 | 2.5% / 1.9% | 2.9% / 0.5% |
| LightGBM justo, arboles chicos | 0.564 [0.544-0.600] | 48% | 0 de 5 | 2.8% / 2.2% | 3.3% / 0.4% |
| Mezcla logistica + LightGBM chico | 0.599 [0.570-0.651] | 51% | 0 de 5 | 2.9% / 2.0% | 3.1% / 0.3% |
| LightGBM con todas las senales (referencia) | 0.697 [0.667-0.729] | 59% | 5 de 5 | 14.1% / 0.5% | 2.4% / 0.2% |

Fraude capturado por tipo:

| Tipo | Regresion logistica justa | LightGBM justo | LightGBM justo, arboles chicos | Mezcla logistica + LightGBM chico | LightGBM con todas las senales |
|---|---|---|---|---|---|
| account_change | 16% | 10% | 12% | 16% | 32% |
| clinic_collusion | 37% | 43% | 35% | 24% | 41% |
| inflated_goal | 78% | 90% | 91% | 87% | 94% |
| ngo_impersonation | 91% | 68% | 62% | 76% | 82% |
| no_closing_docs | 40% | 53% | 59% | 57% | 67% |
| overdiagnosis | 22% | 15% | 12% | 24% | 8% |
| recycled_photo | 82% | 68% | 51% | 70% | 73% |
| sophisticated | 36% | 24% | 14% | 8% | 22% |

Lectura: para cambiar de modelo, LightGBM justo (o la mezcla) tendria que ganar en casi todas las semillas, por un margen mayor que la variacion entre semillas, sin marcar a mas honestos nuevos.
LightGBM con todas las senales es solo referencia: usa la antiguedad de la cuenta.
Limite: los fraudes son simulados.
