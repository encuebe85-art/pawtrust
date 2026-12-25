# PawTrust - semana 5: colusion con la clinica y sobrediagnostico

5 semillas, 6% de fraude, regresion logistica elegida (sin antiguedad de cuenta ni datos del animal), validacion cruzada agrupada por rescatista. Datos de Adoption: reales.

| Escenario | PR-AUC | Lista de verificacion | Fraude capturado en el 5% | Honestos marcados: nuevos / establecidos | individuales / refugios |
|---|---|---|---|---|---|
| A0. Seis tipos, modelo de la semana 4 | 0.747 [0.716 - 0.775] | 0.689 | 63% | 1.7% / 1.2% | 1.8% / 0.3% |
| A. Seis tipos, modelo con senales nuevas | 0.736 [0.699 - 0.764] | 0.689 | 63% | 1.9% / 1.3% | 1.9% / 0.4% |
| B. Ocho tipos, modelo de la semana 4 | 0.640 [0.611 - 0.672] | 0.631 | 55% | 3.2% / 1.7% | 2.6% / 0.5% |
| C. Ocho tipos, modelo con senales nuevas | 0.672 [0.634 - 0.698] | 0.631 | 57% | 2.7% / 1.6% | 2.2% / 0.8% |

Fraude capturado en el 5% revisado, por tipo:

| Tipo | A0 | A | B | C |
|---|---|---|---|---|
| account_change | 33% | 33% | 37% | 37% |
| clinic_collusion | - | - | 3% | 32% |
| inflated_goal | 77% | 76% | 86% | 85% |
| ngo_impersonation | 92% | 92% | 93% | 89% |
| no_closing_docs | 45% | 45% | 48% | 42% |
| overdiagnosis | - | - | 5% | 12% |
| recycled_photo | 88% | 86% | 86% | 85% |
| sophisticated | 33% | 33% | 37% | 37% |

Controles aparte de la cola (escenario C, ocho tipos): corren sobre todos los casos.

| Control | Fraudes del tipo que detecta | Casos honestos que activa |
|---|---|---|
| Alerta de pareja rescatista-clinica: 40% o mas de sus facturas igualan lo recaudado | 46% de clinic_collusion | 4 de 2,820 |
| Retencion: tratamiento grave sin radiografia ni notas del veterinario | 64% de overdiagnosis | 85 de 2,820 |
| Revision: el perfil dice lesion menor y se declara un tratamiento grave | 10% de overdiagnosis | 48 de 2,820 |

Lectura: A0 contra A dice si las senales nuevas danan lo que ya funcionaba; B contra C dice cuanto recuperan de la colusion y el sobrediagnostico.
La colusion solo se ve cuando la pareja rescatista-clinica ya tiene casos cerrados: los primeros casos de cada pareja son invisibles por diseno.
Limite: los fraudes son simulados.
