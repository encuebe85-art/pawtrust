# PawTrust - semana 5: tres momentos de revision y cuenta de cobro congelada

5 semillas, 6% de fraude, ocho tipos, regresion logistica justa en cada momento, validacion agrupada por rescatista. Cada momento revisa su propio 5%. Datos de Adoption: reales.

| Momento | PR-AUC | Fraude capturado en su 5% | Fraudes detectados por primera vez aqui |
|---|---|---|---|
| Dia 0 (al crear la campana) | 0.628 [0.552 - 0.659] | 53% | 96 de 180 |
| Dia 7 (primera revision) | 0.638 [0.580 - 0.660] | 54% | 6 de 180 |
| Cierre (fecha comprometida) | 0.774 [0.722 - 0.809] | 65% | 23 de 180 |
| En cualquiera de los tres | - | 69% | - |

Honestos marcados en al menos un momento: 3.0%.

**Dinero protegido:** si la campana se pausa al detectarla, deja de llegar el 60% del dinero donado a campanas fraudulentas (promedio por corrida: RM 215,873). Lo que se detecta al cierre ya se pago: sirve para recuperar, bloquear al rescatista y avisar a los donantes.

Fraude capturado por tipo:

| Tipo | Dia 0 | Dia 7 | Cierre | Cualquiera |
|---|---|---|---|---|
| account_change | 10% | 22% | 55% | 59% |
| clinic_collusion | 42% | 41% | 42% | 49% |
| inflated_goal | 78% | 74% | 87% | 91% |
| ngo_impersonation | 95% | 89% | 82% | 95% |
| no_closing_docs | 39% | 38% | 62% | 66% |
| overdiagnosis | 24% | 22% | 30% | 37% |
| recycled_photo | 85% | 85% | 90% | 92% |
| sophisticated | 27% | 27% | 25% | 28% |

## Cuenta de cobro congelada

| Medida | Sin el control | Con el control |
|---|---|---|
| Dinero que llega a la cuenta nueva del defraudador (RM, promedio por corrida) | 2,807 | 184 |

El control bloquea el 93% del dinero desviado en los 22 casos de cambio de cuenta. Sin el control se desvia el 17% de lo que recaudan esos casos; el resto llego antes del cambio a un destino seguro.
Costo para los honestos: 86 campanas cambian de cuenta por buenas razones; durante la verificacion se pausan RM 4,595 en donativos (0.18% de todo lo donado a campanas honestas). Se retrasan, no se pierden.

Limite: los fraudes son simulados; el cierre usa la fecha que el propio rescatista comprometio.
