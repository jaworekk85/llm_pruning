# Co można zbadać z wykorzystaniem tego repo?

Stan na 29 listopada 2026 r. Przewodnik po możliwościach. Aktualne priorytety ma
[strategia badawcza](research_strategy.md), bieżący krok — [STATUS](../STATUS.md),
kolejność uruchomień na serwerze — [instrukcja serwerowa](server_handoff.md).

## 1. Do czego to służy?

Repo jest ogólnym laboratorium do badania, **które części LLM wspierają określone
zadania i co dzieje się z tymi zadaniami po ingerencji w model**, w tym po przycięciu.
Obecne pytanie badawcze (kompozycja pod pruningiem) to jedno z zastosowań.

Trzy rodzaje pytań:

- **Organizacja:** czy dziedziny, języki lub umiejętności korzystają z podobnych
  komponentów? Czy ich wsparcie jest skupione, rozproszone i stabilne?
- **Przyczynowość:** czy wyłączenie wskazanych komponentów szkodzi danej umiejętności
  bardziej niż innym i bardziej niż porównywalna losowa ingerencja?
- **Kompresja:** jak mocno można przyciąć model, zachowując wybraną jakość? Czy wiedza
  o organizacji modelu pomaga przewidzieć lub poprawić wynik?

„Mapa wiedzy” oznacza pomiary zależne od zadań i interwencji, nie katalog lokalizacji faktów.

## 2. Co jest gotowe?

**Gotowe w kodzie nie oznacza potwierdzone badawczo.** Testy działają offline na
małych, losowych modelach; nie mamy jeszcze wyników z modelu pretrained.

| Możliwość | Stan |
|---|---|
| Budowa i kontrola zadań kompozycyjnych, z pokrętłami trudności (`items`, `filler`) | Gotowe; CPU |
| Audyt promptów samym tokenizerem (długości, kontekst, granice odpowiedzi) | Gotowe; CPU, wykonany dla Qwen2.5-3B/7B |
| Analiza zapisanych pomiarów i niepewności | Gotowe; CPU |
| Aktywacje i wyłączanie głów / grup MLP (pytania wielokrotnego wyboru) | Gotowe w kodzie; wymaga inferencji |
| Wanda i jakość przy różnych budżetach wag | Gotowe w kodzie; wymaga modelu pretrained |
| Kompozycja przed i po przycięciu, z kontrolami | Gotowe w kodzie; czeka na GPU |
| Ochrona wybranych komponentów przy przycinaniu (ten sam budżet, losowe kontrole), wybór komponentów na discovery i screen na validation | Gotowe w kodzie ([opis](protected_pruning.md)); czeka na GPU |
| Kompozycja faktów z pamięci modelu (SOCRATES) | Tylko projekt ([opis](factual_composition_design.md)) |
| Eksperymenty wielojęzyczne, strumieniowe, fizyczna kompresja | Kierunki rozwoju |

Dane dzielimy na **discovery** (wybór komponentów, kalibracja), **validation**
(decyzje) i **test** (końcowa ocena po zamrożeniu decyzji). Tego samego przykładu
nie używamy do wyboru i do potwierdzenia.

## 3. Konkretne eksperymenty dostępne obecnie

### A. Profil umiejętności modelu

Czy model radzi sobie z zadaniem na tyle, by badać jego utratę? Jakość według
etykiet dziedziny, języka, umiejętności lub zadania, np. kilka dziedzin MMLU.
Kod: `experiments/icml2027/run_target_baseline.py`.

### B. Mapa aktywności i podobieństwa między zadaniami

Które głowy i grupy MLP wyróżniają się dla danego celu? Selektywność, koncentracja,
nakładanie się komponentów między celami i stabilność rankingu. To **opis aktywności**,
nie dowód przechowywania wiedzy. Narzędzia: `collect_component_activations.py`,
`analyze_component_organization.py`; [pomiary organizacji](pruning_and_organization.md).

### C. Test przyczynowy: co się stanie po wyłączeniu komponentów?

Wyłączyć pojedynczy komponent lub zestaw wybrany na discovery i zmierzyć szkody na
osobnych danych, wobec losowych masek dopasowanych warstwą i kosztem. Efekty nie
muszą się sumować; model może mieć ścieżki zastępcze. Narzędzia:
`probe_component_importance.py`, `evaluate_component_masks.py`;
[ewaluacja przyczynowa](component_causal_evaluation.md).

### D. Specjalista: ile wag można wyzerować bez dużej utraty jakości?

Wanda kalibrowana na wybranym celu, kilka budżetów wag, jakość celu i pozostałych
zadań. Wynik to krzywa jakości względem liczby niezerowych wag. Zera nadal zajmują
miejsce w gęstych tensorach: brak dowodu mniejszego pliku, VRAM czy przyspieszenia.
Narzędzie: `run_compression_frontier.py`.

### E. Kompozycja: czy model zachowuje części umiejętności, ale traci ich połączenie?

Czy przycinanie szkodzi zadaniu A→B bardziej, niż wynikałoby z uszkodzenia A i B?
Dwie rodziny zadań z faktami w kontekście: odczyt → odczyt oraz odczyt → dodawanie.
Mierzymy A, B, całe A→B, wersję krokową z rzeczywistym wynikiem A i wersję
z podanym wynikiem pośrednim. Kontrole zmieniają fakt istotny, dystraktory,
kolejność i nazwy. Pokrętła trudności dodają podobne encje i nieistotne fakty,
na tych samych przypadkach. Fakty są w kontekście, więc badamy ich wykorzystanie,
nie przechowywanie w wagach. Narzędzia: `run_composition_screen.py`,
`run_protected_composition_screen.py`; [projekt zadań](composition_benchmark_design.md).

### F. Jak wiarygodny jest wynik i ile losowych masek potrzeba?

Przedziały niepewności i liczba masek potrzebna do zadanej precyzji, bez ponownego
ładowania modelu. Kompozycja ma osobne grupowanie i planowanie liczebności.
Narzędzie: `analyze_mask_uncertainty.py`; [niepewność masek](mask_uncertainty.md),
[plan walidacji kompozycji](composition_validation_plan.md).

## 4. Kolejność po uzyskaniu GPU

Kolejne kroki zależą od wyników, nie od założenia, że hipoteza się potwierdzi:

1. **Kompetencja modelu gęstego:** 8 grup (40 epizodów z kontrolami), parser,
   reakcja na zmiany danych, koszt. Lokalnie najpierw pilot 3B, docelowo 7–8B.
2. **Większa walidacja i mała seria przycinania** przy kilku budżetach Wandy.
3. **Ochrona komponentów:** wybór na discovery, screen na validation wobec losowych
   kontroli o tym samym koszcie.
4. **Przenoszenie:** wyższe poziomy trudności, drugi model, inna metoda kompresji,
   ścieżka faktów z pamięci modelu.

Jeśli pilot zawiedzie, wynik pomoże poprawić benchmark lub pytanie; narzędzia A–D
pozostają użyteczne w innych badaniach.

## 5. Kierunki do uzgodnienia z partnerami

Współpraca z UCT jest od 2026-11-28 wstrzymana (nie zamknięta); Waikato to osobny projekt.

| Kierunek | Eksperyment | Co trzeba dodać |
|---|---|---|
| UCT: organizacja języków | Wspólne i specyficzne wsparcie kilku języków | Dane, audyt porównywalności, ocena kompetencji językowej |
| UCT: specjalista językowy | Przycinanie kalibrowane na jednym języku | Uzgodnione benchmarki, pomiar jakości modelowania języka |
| Waikato: dezaktualizacja specjalisty | Zmienne w czasie zapotrzebowanie na dziedziny | Strumień danych i ocena zgodna z kolejnością napływu |
| Waikato: reakcja na zmianę | Stały specjalista vs model ogólny vs rekalibracja | Mechanizm decyzji, opóźnione etykiety, koszt adaptacji |

## 6. Dalsze możliwości wymagające osobnego projektu

- **Wiedza zapisana w wagach:** projekt ścieżki SOCRATES jest gotowy
  ([opis](factual_composition_design.md)); import i ocena tekstowa czekają.
- **Wsparcie zastępcze i interakcje:** rola komponentu po uszkodzeniu innej części modelu.
- **Fizycznie mniejszy lub szybszy model:** przycinanie strukturalne, kwantyzacja,
  pomiar rozmiaru, VRAM i czasu.
- **Odzyskiwanie jakości:** dostrajanie, destylacja, porównanie z małym modelem od zera.

## 7. Zasoby

Dane, konfiguracje i analizy działają na CPU. Lokalny laptop (RTX 4070, 8 GB)
mieści model 3B w bf16; 7–8B wymaga serwera z 24–48 GB. Wanda potrzebuje też RAM
na kopie wag. Nie obsługujemy dowolnych architektur, modeli MoE, rozproszonych ani
już skwantyzowanych. Najpierw mały przebieg, z niego szacujemy większą serię.
