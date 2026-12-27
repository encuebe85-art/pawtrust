# PawTrust - semana 5: estimador de meta

5 semillas, 6% de fraude, ocho tipos. Datos de Adoption: reales.

El estimador arranca con los rangos publicados y aprende de las facturas ya recibidas (regresion cuantilica P10, P50, P90; se reajusta cada mes, sin mirar al futuro).

- Casos con rango aprendido (no el publicado): 87%
- Costos honestos dentro de P10-P90: 75% (lo esperado es cerca de 80%)
- Ancho del rango (P90 / P10): 2.61 veces

Regla sola, sobre todos los casos:

| Regla | Honestos marcados | Meta inflada | Sofisticado | Colusion | Sobrediagnostico |
|---|---|---|---|---|---|
| Meta mayor a 1.15 x P90 | 5.7% | 87% | 14% | 41% | 7% |
| Meta mayor a 1.5 x P90 | 0.2% | 73% | 4% | 12% | 1% |

Modelo elegido con el precio de lista regalado (oraculo) contra el estimador aprendido:

| Momento | Senal de meta | PR-AUC | Fraude capturado en el 5% | Meta inflada capturada |
|---|---|---|---|---|
| Dia 0 | Precio de lista (oraculo) | 0.625 [0.587 - 0.658] | 53% | 78% |
| Dia 0 | Estimador aprendido | 0.621 [0.578 - 0.651] | 53% | 80% |
| Dia 7 | Precio de lista (oraculo) | 0.627 [0.602 - 0.663] | 53% | 78% |
| Dia 7 | Estimador aprendido | 0.625 [0.600 - 0.657] | 53% | 78% |

Lectura: el oraculo es un techo; lo que cuenta es cuanto se acerca el estimador, que si existe en la vida real.
Limite: los costos son simulados a partir de rangos publicados y supuestos.
