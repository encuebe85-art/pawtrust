# PawTrust - modelos base (calificacion de confianza por caso)

Revision del moderador al dia 7 de la campana. Casos: 3,000; fraudes: 180 (prevalencia 6.0%, que es el PR-AUC de un modelo al azar).

## Validacion cruzada agrupada por rescatista (5 particiones)

| Modelo | PR-AUC | ROC-AUC | Fraude capturado en el 5% revisado | Precision en ese 5% |
|---|---|---|---|---|
| Lista de verificacion | 0.759 | 0.932 | 66% | 79% |
| Regresion logistica | 0.805 | 0.950 | 66% | 79% |

Revisar el 5% equivale a 150 de 3,000 casos.

Fraude capturado en el 5% por tipo:

| Tipo | Lista | Logistica |
|---|---|---|
| account_change | 34% | 43% |
| inflated_goal | 92% | 79% |
| no_closing_docs | 46% | 43% |
| recycled_photo | 80% | 87% |

## Prueba temporal (entrena antes de 2026-06-01, prueba despues)

| Modelo | PR-AUC | ROC-AUC | Fraude capturado en el 5% revisado | Precision en ese 5% |
|---|---|---|---|---|
| Lista de verificacion | 0.755 | 0.901 | 65% | 81% |
| Regresion logistica | 0.758 | 0.909 | 65% | 81% |

## Variables con mas peso en la regresion logistica

| Variable | Coeficiente |
|---|---|
| rescuer_new_account_90d | +1.039 |
| photo_seen_other_rescuer | +0.871 |
| goal_vs_clinic_mid | +0.748 |
| log_goal_rm | -0.727 |
| raised_share_asof | -0.724 |
| severity_minor | -0.600 |
| severity_severe | +0.597 |
| el_safe_destination | -0.590 |
| el_photo | +0.477 |
| payout_changed_by_asof | +0.420 |
| el_identity_match | -0.405 |
| case_file_completeness | -0.403 |

Limite: los fraudes son simulados. Estas cifras prueban que el sistema detecta los patrones que el simulador inyecta, no su desempeno contra estafadores reales.
