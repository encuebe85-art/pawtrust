# PawTrust - sensibilidad de los modelos base

Cada combinacion se corrio con 5 semillas. Se reporta el promedio y, entre corchetes, el valor minimo y maximo.

Escenario base: 60% de los fraudes desde cuentas nuevas y 85% con cobro en cuenta personal.
Escenario conservador: 30% y 50%.

| Escenario | Tasa de fraude | Fraudes | Modelo | PR-AUC | Veces mejor que el azar | Fraude capturado en el 5% | Gana la regresion |
|---|---|---|---|---|---|---|---|
| base | 2% | 60 | Lista de verificacion | 0.595 [0.555 - 0.650] | 29.7 | 69% [63% - 75%] |  |
| base | 2% | 60 | Regresion logistica | 0.646 [0.607 - 0.698] | 32.3 | 74% [68% - 78%] | 100% de las semillas |
| base | 6% | 180 | Lista de verificacion | 0.710 [0.685 - 0.728] | 11.8 | 61% [56% - 66%] |  |
| base | 6% | 180 | Regresion logistica | 0.814 [0.768 - 0.846] | 13.6 | 70% [66% - 72%] | 100% de las semillas |
| base | 10% | 300 | Lista de verificacion | 0.784 [0.751 - 0.804] | 7.8 | 47% [45% - 48%] |  |
| base | 10% | 300 | Regresion logistica | 0.860 [0.836 - 0.879] | 8.6 | 49% [49% - 50%] | 100% de las semillas |
| conservative | 2% | 60 | Lista de verificacion | 0.428 [0.371 - 0.509] | 21.4 | 55% [47% - 62%] |  |
| conservative | 2% | 60 | Regresion logistica | 0.532 [0.506 - 0.543] | 26.7 | 61% [57% - 67%] | 100% de las semillas |
| conservative | 6% | 180 | Lista de verificacion | 0.600 [0.556 - 0.643] | 10.0 | 51% [49% - 56%] |  |
| conservative | 6% | 180 | Regresion logistica | 0.726 [0.700 - 0.745] | 12.1 | 63% [57% - 66%] | 100% de las semillas |
| conservative | 10% | 300 | Lista de verificacion | 0.660 [0.632 - 0.690] | 6.6 | 44% [42% - 45%] |  |
| conservative | 10% | 300 | Regresion logistica | 0.760 [0.743 - 0.782] | 7.6 | 48% [47% - 49%] | 100% de las semillas |

Limite: los fraudes son simulados; el rango mide la variacion del muestreo, no el desempeno contra estafadores reales.
