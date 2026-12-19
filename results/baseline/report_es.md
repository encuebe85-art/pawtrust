# PawTrust - modelos base (calificacion de confianza por caso)

Revision del moderador al dia 7 de la campana. Casos: 3,000; fraudes: 180 (prevalencia 6.0%, que es el PR-AUC de un modelo al azar).

## Validacion cruzada agrupada por rescatista (5 particiones)

| Modelo | PR-AUC | ROC-AUC | Fraude capturado en el 5% revisado | Precision en ese 5% |
|---|---|---|---|---|
| Lista de verificacion | 0.714 | 0.927 | 61% | 73% |
| Regresion logistica | 0.834 | 0.940 | 72% | 87% |

Revisar el 5% equivale a 150 de 3,000 casos.

Fraude capturado en el 5% por tipo:

| Tipo | Lista | Logistica |
|---|---|---|
| account_change | 29% | 52% |
| inflated_goal | 85% | 88% |
| ngo_impersonation | 85% | 93% |
| no_closing_docs | 51% | 63% |
| recycled_photo | 66% | 78% |
| sophisticated | 21% | 42% |

## Prueba temporal (entrena antes de 2026-06-01, prueba despues)

| Modelo | PR-AUC | ROC-AUC | Fraude capturado en el 5% revisado | Precision en ese 5% |
|---|---|---|---|---|
| Lista de verificacion | 0.588 | 0.875 | 55% | 58% |
| Regresion logistica | 0.728 | 0.896 | 70% | 74% |

## Variables con mas peso en la regresion logistica

| Variable | Coeficiente |
|---|---|
| name_lookalike_shelter | +0.903 |
| el_safe_destination | -0.851 |
| goal_vs_clinic_mid | +0.850 |
| photo_seen_other_rescuer | +0.840 |
| rescuer_new_account_90d | +0.787 |
| rescuer_type_shelter | -0.777 |
| rescuer_type_individual | +0.760 |
| rescuer_verified | +0.572 |
| case_file_completeness | -0.479 |
| age_months | -0.465 |
| payout_changed_by_asof | +0.425 |
| payout_initial_rescuer_verified_account | -0.366 |

Limite: los fraudes son simulados. Estas cifras prueban que el sistema detecta los patrones que el simulador inyecta, no su desempeno contra estafadores reales.
