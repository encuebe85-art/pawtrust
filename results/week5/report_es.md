# PawTrust - semana 5: colusion con la clinica y sobrediagnostico

5 semillas, 6% de fraude, regresion logistica elegida (sin antiguedad de cuenta ni datos del animal), validacion cruzada agrupada por rescatista. Datos de Adoption: reales.

| Escenario | PR-AUC | Lista de verificacion | Fraude capturado en el 5% | Honestos marcados: nuevos / establecidos | individuales / refugios |
|---|---|---|---|---|---|
| A0. Seis tipos, modelo de la semana 4 | 0.696 [0.677 - 0.734] | 0.649 | 59% | 2.8% / 1.5% | 2.3% / 0.3% |
| A. Seis tipos, modelo con senales nuevas | 0.684 [0.654 - 0.715] | 0.649 | 58% | 2.4% / 1.6% | 2.2% / 0.7% |
| B. Ocho tipos, modelo de la semana 4 | 0.597 [0.538 - 0.653] | 0.608 | 52% | 2.4% / 2.0% | 2.9% / 0.6% |
| C. Ocho tipos, modelo con senales nuevas | 0.627 [0.602 - 0.663] | 0.608 | 53% | 2.1% / 1.9% | 2.7% / 0.5% |

Fraude capturado en el 5% revisado, por tipo:

| Tipo | A0 | A | B | C |
|---|---|---|---|---|
| account_change | 12% | 10% | 17% | 16% |
| clinic_collusion | - | - | 5% | 37% |
| inflated_goal | 79% | 78% | 83% | 78% |
| ngo_impersonation | 92% | 93% | 91% | 91% |
| no_closing_docs | 45% | 42% | 50% | 40% |
| overdiagnosis | - | - | 8% | 22% |
| recycled_photo | 79% | 80% | 84% | 82% |
| sophisticated | 25% | 24% | 32% | 36% |

Controles aparte de la cola (escenario C, ocho tipos): corren sobre todos los casos.

| Control | Fraudes del tipo que detecta | Casos honestos que activa |
|---|---|---|
| Alerta de pareja rescatista-clinica: 40% o mas de sus facturas igualan lo recaudado | 42% de clinic_collusion | 4 de 2,820 |
| Retencion: tratamiento grave sin radiografia ni notas del veterinario | 76% de overdiagnosis | 79 de 2,820 |
| Revision: el perfil dice lesion menor y se declara un tratamiento grave | 10% de overdiagnosis | 48 de 2,820 |

Lectura: A0 contra A dice si las senales nuevas danan lo que ya funcionaba; B contra C dice cuanto recuperan de la colusion y el sobrediagnostico.
La colusion solo se ve cuando la pareja rescatista-clinica ya tiene casos cerrados: los primeros casos de cada pareja son invisibles por diseno.
Limite: los fraudes son simulados.
