# RAG Onboarding Assistant

Chatbot koji odgovara na pitanja o internoj dokumentaciji (PDF-ovi, na srpskom)
i uz svaki odgovor navodi izvor — fajl i stranu. Kad odgovora nema u
dokumentaciji, kaže to umesto da nagađa.

```text
> Koju bazu podataka koristi SkillAtlas?

SkillAtlas koristi Neo4j bazu podataka [1][3].

Izvor: SkillAtlas_Dokumentacija_za_praktikante (1).pdf, str. 1
(1.3 s)

> Koliki je budzet za marketing?

Odgovor nije u dokumentaciji.
```

Chunking, pretraga i sastavljanje prompta su ručno pisani — bez `langchain` i
`llamaindex`. Sve osim LLM-a radi lokalno.

---

## Šta ima

- **Ingest** — PDF-ovi u vektorsku bazu, idempotentno (ponovno pokretanje ne pravi duplikate)
- **Pretraga bez LLM-a** — zaseban put, da se vidi da li greši pretraga ili model
- **Odgovori sa citatima** — svaka tvrdnja nosi `[n]`, koji se prevodi u `Izvor: fajl, str. N`
- **Odbijanje umesto halucinacije** — mereno na golden setu, 4/4 zamke odbijene
- **Evaluacija** — `eval.py` daje brojeve, ne utiske
- **Web UI** — chat, izbor top-k, režim „samo retrieval", pregled indeksa
- **CLI** — sve isto radi i iz terminala

---

## Brzi start

Python 3.11+ i besplatan Gemini API ključ.

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Napravi `.env` u korenu:

```text
GOOGLE_API_KEY=tvoj_kljuc
```

`.env` je u `.gitignore` i nikad ne ide u repo.

Stavi svoje PDF-ove u `docs/` — taj folder je git-ignorisan, pa u ovom repou
nema dokumenata. Pa indeksiraj:

```bash
./.venv/Scripts/python.exe ingest.py ./docs
```

Prvi put ovo traje dvaput:

```text
skidanje embedding modela   4.3 GB u ~/.cache/huggingface   zavisi od veze
indeksiranje 94 chunka      322 s                           model vec kesiran
```

Svako sledeće pokretanje plaća samo drugi red — i broj chunkova ostaje isti,
jer je ingest idempotentan.

Onda ili terminal:

```bash
./.venv/Scripts/python.exe chat.py
```

ili web:

```bash
./.venv/Scripts/python.exe -m uvicorn server:app --port 8000
```

---

## Web UI

`http://localhost:8000` — jedan proces servira i stranicu i API, pa nema
odvojenog frontend servera ni CORS podešavanja.

Leva strana je razgovor. Desna strana pokazuje šta sistem zaista radi:

| Panel | Šta pokazuje |
|---|---|
| **Retrieval** | izbor top-k (3 / 5 / 8) i prekidač „samo retrieval, bez LLM-a" |
| **Indeksirano** | svaki indeksirani dokument sa brojem strana i chunkova |
| **Pipeline** | embedding model, vektorska baza, LLM — čitano iz `config.py` |

Ispod svakog odgovora stoji razvučiva lista **odlomaka koji su stvarno poslati
modelu**, sa procentom sličnosti. To je isti podatak koji vidi i `search.py`, i
razlog zbog kog se odbijanje može razlikovati od promašaja pretrage.

Font (Inter) stoji u `web/fonts/` — stranica radi i bez interneta.

### API

| Ruta | Šta radi |
|---|---|
| `POST /api/ask` | `{question, k, retrieval_only}` → odgovor, izvori, odlomci |
| `GET /api/index` | broj chunkova, spisak dokumenata, opis pipeline-a |

Greške (429, loš ključ, nema mreže) vraćaju se kao `{"error": "<recenica>"}` sa
statusom 200, pa klijent ima jednu granu za prikaz umesto dve.

---

## Komande

| Komanda | Šta radi |
|---|---|
| `ingest.py ./docs` | PDF-ovi → chunkovi → ChromaDB |
| `ingest.py --reset` | briše kolekciju pre indeksiranja |
| `ingest.py --inspect 5` | ispiše 5 nasumičnih chunkova sa metapodacima |
| `search.py "pitanje"` | samo pretraga, bez LLM-a, sa skorovima |
| `search.py "pitanje" --expand --full` | plus susedni chunkovi, plus ceo tekst |
| `chat.py` | interaktivna petlja u terminalu |
| `chat.py --context` | uz odgovor ispiše koji odlomci su poslati modelu |
| `eval.py --check` | proveri golden set naspram indeksa (4 s, 0 API poziva) |
| `eval.py --retrieval-only` | samo kvalitet pretrage (46 s, 0 API poziva) |
| `eval.py` | pun izveštaj (3 min, 22 API poziva) |
| `python -m uvicorn server:app --port 8000` | web UI |

`search.py` postoji odvojeno od `chat.py` namerno: kad odgovor nije dobar, prvo
pitanje je da li je pogrešila **pretraga** ili **model**, a to se odgovara samo
ako pretraga može da se pokrene bez modela.

---

## Kako radi

```text
docs/*.pdf
    |  pdf_loader.py     pymupdf -> [(strana, tekst)]
    v
  chunker.py             900 znakova, 150 preklapanja, stabilan ID
    |                    f"{fajl}:{strana}:{indeks}"
    v
  embedder.py            BAAI/bge-m3, lokalno
    |
    v
  store.py               ChromaDB, ./chroma_db        <- jedini modul koji zna za chromadb
    ^
    |  retriever.py      pitanje -> top-k + susedi
    |
    +--- generator.py    Gemini, grounding prompt -> odgovor + citati
             ^
             |
   chat.py  search.py  eval.py  server.py             <- ulazne tacke
```

`src/rag/config.py` drži **svaku** podesivu konstantu. Promena tamo menja
ponašanje celog sistema; nigde drugde nema magičnih brojeva.

Nekoliko odluka koje objašnjavaju ponašanje:

**Nema praga sličnosti.** Izmerena skala za bge-m3 na srpskom: identičan tekst
1.00, parafraza 0.51, ista tema 0.46, nepovezano 0.35. Prag „0.6 = relevantno"
bi odbacio ispravnu parafrazu. Rangira se po skoru, a odluku „ovoga nema u
dokumentaciji" donosi grounding prompt.

**Susedni chunkovi.** Posle pretrage se dovlače i chunkovi neposredno pre i
posle pogotka, da misao presečena na granici ostane cela. Sused nema skor — nikad
nije rangiran protiv pitanja — i u UI-ju se vidi kao takav.

**Dijakritika se ne skida.** Izmereno: „Šta je ER dijagram?" i „Sta je ER
dijagram?" imaju sličnost 0.990, pa je vektorska pretraga već neosetljiva.
Skidanje `č/ć/š/ž/đ` bi trebalo tek uz keyword/BM25 put.

**Rečenica odbijanja je konstanta.** `NO_ANSWER` iz `config.py` čitaju i
sistemski prompt i `eval.py` i web UI. Da je literal na tri mesta, prvo
prepravljanje prompta bi tiho oborilo metriku na 0%.

---

## Evaluacija

Bez merenja se ne zna da li je izmena poboljšanje. `eval.py` pušta golden set od
**22 pitanja (18 običnih + 4 zamke)** i daje brojeve.

Metrike su razdvojene po ceni, ne po temi:

```text
--check            provera seta naspram indeksa      4 s,   0 API poziva
--retrieval-only   kvalitet pretrage                46 s,   0 API poziva
(bez zastavice)    + kvalitet odgovora               3 min, 22 API poziva
```

Zato se `--retrieval-only` pušta posle svake izmene chunkinga, za pola minuta i
bez trošenja kvote.

Trenutni rezultati:

```text
hit rate (strana)   @5    14/18   77.8%
hit rate (strana)   @10   16/18   88.9%
hit rate (dokument) @5    18/18  100.0%

zamke odbijene:         4/4  100.0%
lazna odbijanja:        0/18    0.0%
odgovori sa izvorom:   15/18   83.3%
```

**„Lažna odbijanja"** je metrika koju vredi objasniti: broji slučajeve u kojima
je tačna strana bila u promptu, a model svejedno rekao da odgovora nema. Bez nje
se promašaj pretrage ne razlikuje od prestrogog prompta.

Meri se na nivou **strane**, ne dokumenta — nad PDF-om od 14 strana „dokument je
dohvaćen" ne znači da je odgovor bio pred modelom.

Temperatura je `0.0` da bi run bio ponovljiv: ista izmena mora da da isti broj.

---

## Izmereno

```text
indeksiranje 94 chunka       322 s        model vec kesiran
pretraga po pitanju          1.1 s
ceo odgovor                  1.3 - 4.3 s
ucitavanje modela            12 - 27 s    jednom po procesu, ne po pitanju
```

Web server učitava embedding model na startu, ne po zahtevu. U endpointu bi
svako pitanje plaćalo tih 12–27 s.

---

## Ograničenja

**Dokument-metrika je zasićena na malom korpusu.** Sa 4 dokumenta i `k=5`,
„da li je tačan dokument među prvih pet" je skoro uvek DA. Testirano na deset
namerno teških parafraza — svih deset je dalo rank 1 ili 2. Odluke se donose po
metrici na nivou strane.

**15% chunkova ima naslove razmaknute slovo po slovu.** PDF stilizuje okvire kao
`N A J B O L J E   P I T A N J E`, a embedder to vidi kao pojedinačna slova
umesto reči. 14 od 94 chunka je pogođeno. Popravka je normalizacija u
`pdf_loader.py`, ali ide tek posle merenja pre i posle.

**Jedan uvicorn worker.** Model se učitava po procesu; `--workers 2` znači dva
puta RAM i dva puta 12–27 s starta.

---

## Trošak

$0. Embeddings i vektorska baza rade lokalno; LLM ide kroz Gemini free tier
(~5–15 zahteva u minuti). `eval.py` zato pauzira između pitanja, a obrada HTTP
429 živi u `generator.py` — dakle važi i za CLI i za web UI.

**Napomena o privatnosti:** besplatni API nivoi, Gemini uključen, smeju da
koriste poslate podatke za treniranje. Ako to nije prihvatljivo, potpuno lokalna
alternativa je Ollama.
