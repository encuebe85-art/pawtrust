# PawTrust - semana 5: colusion con la clinica y sobrediagnostico

5 semillas, 6% de fraude, regresion logistica elegida (sin antiguedad de cuenta ni datos del animal), validacion cruzada agrupada por rescatista. Datos de Adoption: reales.

| Escenario | PR-AUC | Lista de verificacion | Fraude capturado en el 5% | Honestos marcados: nuevos / establecidos | individuales / refugios |
|---|---|---|---|---|---|
| A0. Seis tipos, modelo de la semana 4 | 0.723 [0.675 - 0.750] | 0.678 | 62% | 2.2% / 1.3% | 2.0% / 0.4% |
| A. Seis tipos, modelo con senales nuevas | 0.715 [0.659 - 0.742] | 0.678 | 61% | 2.2% / 1.4% | 2.0% / 0.4% |
| B. Ocho tipos, modelo de la semana 4 | 0.607 [0.547 - 0.637] | 0.618 | 52% | 2.2% / 2.0% | 3.0% / 0.3% |
| C. Ocho tipos, modelo con senales nuevas | 0.638 [0.580 - 0.660] | 0.618 | 54% | 2.0% / 1.9% | 2.6% / 0.7% |

Fraude capturado en el 5% revisado, por tipo:

| Tipo | A0 | A | B | C |
|---|---|---|---|---|
| account_change | 21% | 20% | 26% | 22% |
| clinic_collusion | - | - | 7% | 41% |
| inflated_goal | 80% | 79% | 83% | 74% |
| ngo_impersonation | 91% | 90% | 94% | 89% |
| no_closing_docs | 46% | 45% | 43% | 38% |
| overdiagnosis | - | - | 9% | 22% |
| recycled_photo | 84% | 84% | 84% | 85% |
| sophisticated | 28% | 30% | 26% | 27% |

Controles aparte de la cola (escenario C, ocho tipos): corren sobre todos los casos.

| Control | Fraudes del tipo que detecta | Casos honestos que activa |
|---|---|---|
| Alerta de pareja rescatista-clinica: 40% o mas de sus facturas igualan lo recaudado | 41% de clinic_collusion | 3 de 2,820 |
| Retencion: tratamiento grave sin radiografia ni notas del veterinario | 74% de overdiagnosis | 83 de 2,820 |
| Revision: el perfil dice lesion menor y se declara un tratamiento grave | 10% de overdiagnosis | 48 de 2,820 |

Lectura: A0 contra A dice si las senales nuevas danan lo que ya funcionaba; B contra C dice cuanto recuperan de la colusion y el sobrediagnostico.
La colusion solo se ve cuando la pareja rescatista-clinica ya tiene casos cerrados: los primeros casos de cada pareja son invisibles por diseno.
Limite: los fraudes son simulados.
