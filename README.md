Försöker gissa personliga pronomen i svensk literatur mha logistisk regression och neuralt nätverk.
Skickade med ett antal olika modeller till neurala nätverket så prova gärna dessa.
Notera att interaktivt demo endast finns till neuralt_natverk.py.

# Användning i terminalen:

## Förutsättning:

Ladda ner SpaCy och språkmodellen sv_core_news_md med följande kommandon:

pip install numpy scipy spacy
python -m spacy download sv_core_news_md

## Använding av koden:

### logistisk_regression.py

Träna en ny modell:

python logistisk_regression.py

Ladda sparad modell:

python logistisk_regression.py --load

FLAGGOR
Flagga          Standardvärde    Beskrivning
--data-dir      data             Mapp med .txt-filer för träning
--test-dir      test_data        Mapp med .txt-filer för utvärdering
--model         modell.pkl       Sökväg för att spara eller ladda modellfilen
--load          (av)             Laddar sparad modell i stället för att träna om

#### Exempel

python logistisk_regression.py --data-dir ../bibliotek --model modell_nn_test.pkl
python logistisk_regression.py --model modell_nn_test.pkl --load

### neuralt_natverk.py

Träna en ny modell:

python neuralt_natverk.py

Ladda sparad modell:

python neuralt_natverk.py --load

Köra demo:

python neuralt_natverk.py --demo

FLAGGOR
Flagga          Standardvärde    Beskrivning
--data-dir      data             Mapp med .txt-filer för träning
--test-dir      test_data        Mapp med .txt-filer för utvärdering
--model         modell.pkl       Sökväg för att spara eller ladda modellfilen
--iterations    100 000          Definierar antalet iterationer en modell tränas på
--load          (av)             Laddar sparad modell i stället för att träna om
--demo          (av)             Laddar sparad modell och startar interaktivt demo

#### Exempel

python neuralt_natverk.py --data-dir mina_bocker --model modell_nn_test.pkl
python neuralt_natverk.py --model modell_nn_test.pkl --demo