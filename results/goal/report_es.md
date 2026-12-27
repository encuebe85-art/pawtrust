# PawTrust - semana 5: estimador de meta

5 semillas, 6% de fraude, ocho tipos. Datos de Adoption: reales.

El estimador arranca con los rangos publicados y aprende de las facturas ya recibidas (regresion cuantilica P10, P50, P90; se reajusta cada mes, sin mirar al futuro).

- Casos con rango aprendido (no el publicado): 88%
- Costos honestos dentro de P10-P90: 76% (lo esperado es cerca de 80%)
- Ancho del rango (P90 / P10): 2.64 veces

Regla sola, sobre todos los casos:

| Regla | Honestos marcados | Meta inflada | Sofisticado | Colusion | Sobrediagnostico |
|---|---|---|---|---|---|
| Meta mayor a 1.15 x P90 | 6.2% | 84% | 10% | 41% | 3% |
| Meta mayor a 1.5 x P90 | 0.3% | 71% | 2% | 18% | 1% |

Modelo elegido con el precio de lista regalado (oraculo) contra el estimador aprendido:

| Momento | Senal de meta | PR-AUC | Fraude capturado en el 5% | Meta inflada capturada |
|---|---|---|---|---|
| Dia 0 | Precio de lista (oraculo) | 0.628 [0.552 - 0.659] | 53% | 78% |
| Dia 0 | Estimador aprendido | 0.622 [0.547 - 0.657] | 54% | 79% |
| Dia 7 | Precio de lista (oraculo) | 0.638 [0.580 - 0.660] | 54% | 74% |
| Dia 7 | Estimador aprendido | 0.634 [0.578 - 0.655] | 53% | 74% |

Lectura: el oraculo es un techo; lo que cuenta es cuanto se acerca el estimador, que si existe en la vida real.
Limite: los costos son simulados a partir de rangos publicados y supuestos.
