"""
Särdrag:

Katigorisera ord mha POS-tagger, bygga egen eller köra existerande bibliotek

Kodning av senaste (icke-namn) substantivet:
- Ändelse
    prev_noun_suf1 = "en" (boken, bilen) ger stark signal för den.
    prev_noun_suf2 = "et" (huset, bordet) ger stark signal för det.
    prev_noun_suf3 = "rna" (hundarna, bilarna) ger stark signal för de/dem.
- Random indexing vektorn för senaste substantivet
    Varje dimension är ett eget särdrag, 100-200 dimensioner
- Skala alla ovan med avstånd till substantivet
    Prev_noun_dist = 1 / (1 + 0.1 * d)

Kodning av senaste namn:
- Vanlig namnlista från typ SCB, skapa binärdrag med distans-vikt
    prev_propn_is_male 1 / (1 + 0.1 * d) eller 0
    prev_propn_is_female 1 / (1 + 0.1 * d) eller 0
    prev_propn_other 1 / (1 + 0.1 * d) eller 0

Kodning av senaste pronomen:
- Ett särdrag för varje senaste möjliga pronomen och grupperat särdrag för person/genus
    Avtagande vikt beroende på hur långt från ordet det senaste pronomet är:
    prev_pron_honom = 1 / (1 + 0.1 * d) eller 0 (enskilt)
    prev_pron_group_HAN = 1 / (1 + 0.1 * d) eller 0 (grupp)
    Crossed_quote = OM TRUE, halvera vikterna ovan (finns bindesträck, talstreck eller citat-tecken mellan senaste pronomen eller ej)

Kodning av två senaste ord och två ord som följer (viktigt!!!):
    Sätta alla personliga pronomen till "<gap>" i träningen för att det kommer vara luckor i praktiken
- One-hot särdrag för varje ord av de 2000 vanligaste orden, ett för varje av de 4 positionerna
- One-hot särdrag för ordklass av de fyra rundomkringliggande orden, (ordklass fås av POS-tagger)

Dra igenom allt genom ett Softmax-lager för att hitta det pronomen som har högst sannolikhet!
"""

import spacy
from collections import defaultdict
