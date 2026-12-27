# PawTrust - semana 5: filtro de donaciones anomalas (prueba de tarjetas robadas)

5 semillas. Se evaluan los meses despues de un calentamiento de 6 meses. Datos de Adoption: reales.
Realismo: los bots usan identificadores normales y varios dispositivos; a los honestos tambien les rechazan la tarjeta (3%), tambien donan RM1-5 y hay campanas virales con avalanchas de donantes reales.

| Filtro | Intentos de bots retenidos | Cobros de bots evitados | Donaciones honestas retenidas | En avalanchas virales | Intentos antes de frenar un ataque (mediana) | Ataques frenados en 5 intentos o menos |
|---|---|---|---|---|---|---|
| Reglas de velocidad | 92% | 92% | 0.00% (1 de 41,000) | 0% | 5 | 52% |
| Isolation Forest (retiene 5%) | 46% | 46% | 0.02% (7 de 41,000) | 1% | 12 | 11% |
| Reglas + Isolation Forest 5% (recomendado) | 92% | 92% | 0.02% (9 de 41,000) | 1% | 5 | 54% |
| Reglas + Isolation Forest 10% | 96% | 96% | 0.67% (277 de 41,000) | 16% | 3 | 95% |

El 10% atrapa casi todo, pero retiene muchas donaciones de las campanas virales: por eso se recomienda el 5%.

Ataques evaluados por corrida: 60. Una donacion retenida no se rechaza: se pide una verificacion extra (3-D Secure o CAPTCHA). Un donante honesto la pasa en segundos; un script se detiene.
Limite: los ataques son simulados.
