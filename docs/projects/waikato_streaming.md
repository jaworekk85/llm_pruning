# Waikato — klasyfikacja strumienia tekstu z opóźnionymi etykietami

Robocza propozycja na rozmowę z Albertem Bifetem. Trzymiesięczny staż w 2028 r. jest założeniem planistycznym. Termin, zakres współpracy i dane partnerskie wymagają uzgodnienia.

## Pytanie badawcze

Jak podzielić ograniczoną pamięć i czas obliczeń między reprezentację tekstu a przechowanie przykładów oczekujących na etykietę? System ma przewidywać w terminie przy zadanym tempie napływu i aktualizować klasyfikator tylko na podstawie dostępnych etykiet. Projekt mierzy jakość odpowiedzi w terminie oraz jakość w okresie po zmianie strumienia.

Pamięć bufora zależy jednocześnie od tempa napływu, rozkładu czasu oczekiwania na etykietę, liczby bajtów na reprezentację oraz narzutu metadanych. Przy stabilnym ruchu bez odrzuceń i z etykietą dla każdego zdarzenia średnia liczba oczekujących przykładów wynosi w przybliżeniu tempo napływu razy średni czas oczekiwania. Skoki ruchu i opóźnione partie etykiet wymagają niezależnych scenariuszy. Oszczędności na wagach można przeznaczyć na bufor, jeśli oba zajmują tę samą pulę pamięci i oszczędność dotyczy pamięci rezydentnej.

## Pilot lokalny — grudzień 2026

Nagłówki [HuffPost News Category](https://arxiv.org/abs/2209.11429), sześć kategorii, chronologiczne podpróbki po 16 tys. rekordów i około 1,7 tys. późniejszych rekordów walidacyjnych w przebiegu. Kolejność wewnątrz dnia ustala seed. Opóźnienia etykiet są symulowane w jednostkach napływających zdarzeń. Porównanie buforów używa haszowania słów, przyrostowej regresji softmax i identycznej kolejności dostarczania etykiet w obrębie przebiegu. Prosty punkt odniesienia przewiduje najczęstszą spośród ostatnich 512 nadejściowych etykiet.

Przy 128 KiB **ładunku wektorów** bufor FP32 mieścił 64 przykłady, a FP16 128. W trzech podpróbkach z jednego korpusu udział wykorzystanych etykiet wzrósł z 17,7–18,0% do 35,1–37,7%. Trafność wzrosła o 1,6–2,9 p.p., a makrośrednia czułość o 0,8–4,3 p.p. Kontrola FP16 przy 64 miejscach odtworzyła wyniki FP32 przy 64 miejscach po zaokrągleniu w raporcie. Bufor 512 miejsc wykorzystał wszystkie dostarczone etykiety, w tym etykiety dostarczone po ostatniej predykcji. Próby współdzielą źródło danych i część nagłówków. Wyniki mają charakter eksploracyjny. Budżet 128 KiB obejmuje same wektory, osobno od metadanych i pamięci procesu.

Odtworzenie po pobraniu [danych z rewizji `304a05a`](https://huggingface.co/datasets/heegyu/news-category-dataset/tree/304a05a) do lokalnego pliku:

```text
python experiments/waikato_streaming/buffer_pilot.py --dataset <plik-jsonl> --seed 20261217 --out results/<nowa-nazwa>
```

Zakres lokalnych artefaktów `results/waikato_huffpost_buffer_pilot_005` do `007`. Rewizja korpusu, seed, parametry i odciski plików są w manifestach. Kolejność predykcji i aktualizacji oraz odrzucanie najstarszej reprezentacji sprawdzono na małym, deterministycznym przykładzie.

Osobny przesiew CPU wykorzystał 6 tys. nagłówków i 647 późniejszych przykładów walidacyjnych. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf) z dynamiczną kwantyzacją warstw liniowych osiągnął 86,2% trafności wobec 85,6% dla FP32. Przy jednym wątku na Intel Core i7-14700HX mediana kodowania jednego nagłówka wyniosła 5,66 ms wobec 7,38 ms, a rozmiar zapisu stanu enkodera 55,9 MiB wobec 86,7 MiB. Haszowanie słów osiągnęło 63,4% trafności. To pojedynczy przesiew. Różnicy trafności między wariantami MiniLM nie zweryfikowano statystycznie. Pomiar obejmuje kodowanie i tokenizację. Przepustowość całego systemu, kolejka i szczytowa pamięć procesu pozostają do pomiaru.

Odtworzenie po pobraniu plików konfiguracji, tokenizera i wag `model.safetensors` z rewizji MiniLM podanej wyżej:

```text
python experiments/waikato_streaming/encoder_pilot.py --dataset <plik-jsonl> --encoder <katalog-minilm> --out results/<nowa-nazwa>
```

Lokalny artefakt to `results/waikato_huffpost_encoder_pilot_001`.

## Powrót do tematu w lutym 2027

Prace nad Waikato wstrzymane do lutego 2027. Punktem wyjścia są zapisane wyżej wyniki z grudnia 2026.

1. Odświeżyć literaturę o klasyfikacji strumieni tekstu, opóźnionych etykietach i kompresji buforów. Doprecyzować pytanie badawcze wobec najbliższych nowych prac.
2. Wykonać ulepszony pilot łączący kompresję enkodera z pojemnością bufora przy wspólnym budżecie pamięci. Zmierzyć kolejkę i odsetek poprawnych odpowiedzi dostarczonych w terminie przy kontrolowanym napływie oraz porównać wykorzystanie opóźnionych etykiet. Zachować rozdział chronologicznych danych rozwojowych i zamrożonego testu.
3. Przygotować krótkie podsumowanie i napisać do Alberta Bifeta w pierwszym kwartale 2027. Zaproponować rozpoczęcie współpracy badawczej od razu, zapytać o przypadek użycia i dane oraz omówić możliwość trzymiesięcznego pobytu w 2028 r. Jeśli wspólne wyniki złożą się na artykuł wcześniej, przygotować publikację przed wyjazdem.
4. Po ogłoszeniu naboru Bekker NAWA 2027 sprawdzić termin składania, dopuszczalne daty rozpoczęcia pobytu i zasady zaproszenia. NAWA zapowiedziała nabór wiosną 2027. W edycji 2026 formalne zaproszenie musiało być wystawione w trakcie naboru, więc wcześniej warto uzgodnić z Waikato wstępną gotowość. [Zapowiedź NAWA](https://www.nawa.gov.pl/naukowcy/program-imienia-bekkera/ogloszenie) · [Zasady edycji 2026](https://www.nawa.gov.pl/images/Bekker/Bekker-2026/00-Ogloszenie-Bekker-2026.pdf)

Szczegółowy plan trzech miesięcy uzgodnić bliżej wyjazdu na podstawie wspólnych wyników, aktualnej literatury i dostępnych danych. Publicznym zapasem na drugie źródło jest [Wild-Time arXiv](https://wild-time.github.io/).

## Roboczy podział dwunastu tygodni stażu

| Tygodnie | Praca i rezultat |
|---|---|
| 1–3 | Uzgodnić i zamrozić protokół. Odtworzyć pilot w Waikato. Zmierzyć stałe i skokowe tempo napływu, opóźnione i grupowe nadejścia etykiet, pamięć procesu, obsługę kolejki i jakość w terminie. Dopilnować porównywalnego budżetu metod. |
| 4–6 | Zmierzyć osobno wpływ kompresji enkodera, precyzji wektorów i liczby przechowanych przykładów. Porównać FIFO i bufor o stałej niższej precyzji z jedną polityką adaptacyjną, która wybiera precyzję lub odrzucenie według obciążenia i prawdopodobieństwa użytecznej aktualizacji. Porównać także mniejszy gotowy enkoder i mocną metodę strumieniową. |
| 7–9 | Zweryfikować zamrożoną konfigurację na drugim źródle i drugim enkoderze. Rozdzielić nagłą, stopniową i powracającą zmianę oraz przypadki bez zmiany. Sprawdzić kontrolę o tej samej liczbie miejsc i kontrolę przy tej samej liczbie bajtów. Oszacować niepewność z uwzględnieniem zależności czasowej. |
| 10–12 | Porównać krzywe jakości i kosztu, opisać porażki, przygotować odtwarzalne artefakty i pełny szkic artykułu, a następnie uzgodnić miejsce złożenia i autorstwo. |

## Publikacja i trwałość pytania

Wersje enkoderów i prosta kombinacja kwantyzacji z klasyfikacją online mogą się zestarzeć przed 2028 r. Kandydat na wkład to wynik pokazujący, kiedy opłaca się wydać bajty na lepszą reprezentację, a kiedy na więcej dostępnych aktualizacji pod realnym limitem opóźnienia. Metoda adaptacyjna ma sens, jeśli poprawia jakość względem najlepszych stałych polityk przy tym samym budżecie i przenosi się na nowe źródło. Alternatywny artykuł empiryczny wymaga powtarzalnej, ilościowej reguły wyboru, która daje użyteczną decyzję na niezależnym strumieniu.

Punkty odniesienia do aktualizacji to [benchmark ekstrakcji cech dla strumieni tekstu](https://www.ppgia.pucpr.br/~jean.barddal/assets/pdf/2023_IJCNN_THUMA.pdf), [ewaluacja przy opóźnionych etykietach](https://link.springer.com/article/10.1007/s10618-019-00654-y), [uczenie ciągłe z opóźnionym nadzorem](https://papers.nips.cc/paper/2024/hash/d8f5f134febb4bd74d8f79e338de382c-Abstract-Conference.html), [skompresowany replay cech](https://www.sciencedirect.com/science/article/pii/S0167865521002312) oraz [modele tabelaryczne na strumieniach](https://arxiv.org/abs/2610.05352). Zakres nowości trzeba ocenić na podstawie tych prac i badań dostępnych przed stażem.
