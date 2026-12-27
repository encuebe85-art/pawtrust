# PawTrust - semana 5: tres momentos de revision y cuenta de cobro congelada

5 semillas, 6% de fraude, ocho tipos, regresion logistica justa en cada momento, validacion agrupada por rescatista. Cada momento revisa su propio 5%. Datos de Adoption: reales.

| Momento | PR-AUC | Fraude capturado en su 5% | Fraudes detectados por primera vez aqui |
|---|---|---|---|
| Dia 0 (al crear la campana) | 0.625 [0.587 - 0.658] | 53% | 96 de 180 |
| Dia 7 (primera revision) | 0.627 [0.602 - 0.663] | 53% | 5 de 180 |
| Cierre (fecha comprometida) | 0.770 [0.745 - 0.803] | 64% | 26 de 180 |
| En cualquiera de los tres | - | 71% | - |

Honestos marcados en al menos un momento: 3.2%.

**Dinero protegido:** si la campana se pausa al detectarla, deja de llegar el 61% del dinero donado a campanas fraudulentas (promedio por corrida: RM 228,481). Lo que se detecta al cierre ya se pago: sirve para recuperar, bloquear al rescatista y avisar a los donantes.

Fraude capturado por tipo:

| Tipo | Dia 0 | Dia 7 | Cierre | Cualquiera |
|---|---|---|---|---|
| account_change | 10% | 16% | 52% | 54% |
| clinic_collusion | 39% | 37% | 36% | 50% |
| inflated_goal | 78% | 78% | 84% | 90% |
| ngo_impersonation | 92% | 91% | 83% | 93% |
| no_closing_docs | 39% | 40% | 66% | 68% |
| overdiagnosis | 25% | 22% | 40% | 51% |
| recycled_photo | 80% | 82% | 85% | 89% |
| sophisticated | 38% | 36% | 32% | 43% |

## Cuenta de cobro congelada

| Medida | Sin el control | Con el control |
|---|---|---|
| Dinero que llega a la cuenta nueva del defraudador (RM, promedio por corrida) | 2,667 | 51 |

El control bloquea el 98% del dinero desviado en los 22 casos de cambio de cuenta. Sin el control se desvia el 16% de lo que recaudan esos casos; el resto llego antes del cambio a un destino seguro.
Costo para los honestos: 85 campanas cambian de cuenta por buenas razones; durante la verificacion se pausan RM 4,487 en donativos (0.18% de todo lo donado a campanas honestas). Se retrasan, no se pierden.

Limite: los fraudes son simulados; el cierre usa la fecha que el propio rescatista comprometio.
