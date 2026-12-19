# PawTrust - detector de fotos recicladas

Fotos de data/raw/petfinder-pawpularity-score/train. Galeria de 3,000 fotos ya usadas; 1,000 de ellas alteradas de 9 formas (9,000 copias); 1,000 fotos nuevas como control.
Umbral fijado para marcar como maximo 1% de las fotos nuevas, y medido en una mitad aparte.

| Alteracion | Huella perceptual (pHash) | Comparacion visual (MobileNet) | Cualquiera de los dos |
|---|---|---|---|
| Recorte al 80% | 1% | 84% | 84% |
| Recorte al 60% | 0% | 7% | 7% |
| Espejo | 100% | 100% | 100% |
| Filtro de color | 100% | 100% | 100% |
| Compresion JPEG fuerte | 100% | 96% | 100% |
| Reduccion a un tercio | 100% | 80% | 100% |
| Texto encima | 77% | 99% | 100% |
| Rotacion leve | 60% | 100% | 100% |
| Combinacion (recorte, espejo, color, texto y compresion) | 0% | 15% | 16% |
| **Todas las alteraciones** | **60%** | **76%** | **78%** |
| Fotos nuevas marcadas por error | 0.3% | 0.2% | 0.5% |

Pares casi identicos encontrados dentro de la galeria (fotos reales repetidas en Pawpularity): 2.
- 67e97de8ec7ddcda59a58b027263cdcc.jpg y 5ef7ba98fc97917aec56ded5d5c2b099.jpg (diferencia de 0 bits)
- 2b737750362ef6b31068c4a4194909ed.jpg y 41c85c2c974cc15ca77f5ababb652f84.jpg (diferencia de 2 bits)

Tiempo total: 169 s.
