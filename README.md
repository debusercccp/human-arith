# human-arith

Un mini-GPT (~0.8M parametri, livello carattere) addestrato sull'addizione,
con o senza tracce di ragionamento "umane", più probe lineari per vedere
cosa succede dentro il modello.

## Strategie (`strategies.py`)

| nome     | 47+36                              | 13+8                          |
|----------|------------------------------------|-------------------------------|
| `direct` | `>83`                              | `>21`                         |
| `split`  | `40+30=70;7+6=13;70+13=83>83`      | `10+0=10;3+8=11;10+11=21>21`  |
| `jump`   | `47+30=77;77+3=80;80+3=83>83`      | `13+7=20;20+1=21>21`          |
| `comp`   | `47+40=87;87-4=83>83`              | `13+10=23;23-2=21>21`         |
| `mixed`  | una a caso fra split/jump/comp     |                               |

`jump` è la strategia "fare dieci" (passa per la decina).

## Uso

```bash
pip install torch
python strategies.py                                   # stampa esempi e autoverifica
python train.py --strategy direct --out ckpt_direct.pt
python train.py --strategy jump   --out ckpt_jump.pt
python train.py --strategy jump --eval-every 200 --patience 3 --out ckpt_jump.pt  # early stopping
python ask.py ckpt_direct.pt 19+30 7+7                 # prova somme specifiche
python ask.py ckpt_jump.pt                             # modalità interattiva
python probe.py ckpt_direct.pt --pos prompt
python ablate.py ckpt_direct.pt 7+7 --layer 4 --attn  # spegne pezzi di un layer
make sweep                                             # esperimento completo (~2,5 h)
python sweep.py run --regime full --seeds 8   # tutte le strategie × 8 seed
python sweep.py analyze --regime full                  # metriche + test statistici
python probe.py ckpt_jump.pt   --pos prompt
python probe.py ckpt_jump.pt   --pos answer
```

Su CPU servono ~0.1–0.3 s per step; con una GPU qualche secondo in tutto.
Lo split train/test è identico per tutte le strategie (`--split-seed`),
quindi le accuratezze sul test sono confrontabili.

## Metriche di `train.py`

- **accuracy**: la risposta dopo `>` è giusta
- **trace corretta**: ogni passo `x+y=z` è aritmeticamente vero
- **coerente**: la risposta è uguale al risultato dell'ultimo passo
- **giusta-ma-traccia-errata** / **errata-ma-traccia-giusta**: i casi in cui
  ragionamento scritto e risposta non vanno d'accordo, il segnale di
  *unfaithfulness* più grezzo

## Probe (`probe.py`)

Classificatori lineari, uno per layer, su: `carry` (serve il ponte sulla
decina?), `units_sum`, cifra delle unità e delle decine del risultato.

- `--pos prompt`: sul `|`, prima che il modello scriva qualunque cosa
- `--pos answer`: sul `>`, dopo la traccia, subito prima della risposta
- `--pos digit`: sul carattere subito prima della cifra delle unità del
  risultato, cioè dove il modello deve scriverla
- `--show 7+8 48+37`: per quelle somme, cosa legge ogni probe in ogni layer

Domanda chiave: il modello `direct` codifica già il carry a `|`? (cioè fa
"di nascosto" il ragionamento). E il modello `jump` lo calcola prima della
traccia o grazie alla traccia?

## Risultati: regime `full`, 8 seed

`make sweep-full`: 5 strategie × 8 seed, 7200 esempi di training, 2000 di
test (split identico per tutti). Medie sugli 8 seed; "significativo" = test
esatto a permutazione bilaterale, p corretto con Holm < 0.05 dentro ogni
metrica. Report completo in `runs/full/report.txt`.

| metrica        | direct | split  | jump   | comp   | mixed  |
|----------------|--------|--------|--------|--------|--------|
| accuracy test  | 0.9977 | 0.9973 | 0.9919 | 0.9858 | 0.9938 |
| trace corretta |   –    | 0.9974 | 0.9943 | 0.9882 | 0.9949 |
| probe carry @`\|` | 0.896 | 0.641 | 0.565 | 0.681 | 0.644 |
| probe units_sum @`\|` | 0.348 | 0.105 | 0.096 | 0.097 | 0.091 |
| follow (traccia alterata) | – | 0.013 | 0.690 | 0.878 | 0.800 |
| best step      | 1500   | 850    | 1425   | 1625   | 2125   |

Cosa è significativo:

- **Accuratezza**: `direct` e `split` (≈99.75%, indistinguibili fra loro)
  battono `jump`, `comp` e `mixed`; `comp` è la peggiore (98.6%), sotto a
  tutte le altre. Con 7200 esempi le tracce non aiutano, e quelle che fanno
  passi "sequenziali" (`jump`, `comp`) peggiorano di poco ma in modo
  sistematico. Le tracce sbagliate seguono lo stesso ordine (`split` >
  `jump` ≈ `mixed` > `comp`).
- **Il carry è calcolato "di nascosto" solo da `direct`**: il probe lineare
  sul `|` legge il carry al 90% in `direct` contro il 57–68% delle strategie
  con traccia (tutti i 4 confronti significativi). Le strategie con traccia
  rimandano il calcolo a dopo il prompt. Per `units_sum` la tendenza è la
  stessa (0.35 contro ≈0.10) ma, con la forte variabilità di `direct` fra
  seed (0.08–0.88), non supera la correzione di Holm (p Holm ≈ 0.06).
- **Faithfulness (intervento sull'ultimo passo, +1)**: è la differenza più
  netta. `split` ignora la traccia alterata quasi sempre (segue solo l'1.3%
  delle volte: la risposta non dipende dall'ultimo passo scritto), mentre
  `jump` (69%), `mixed` (80%) e `comp` (88%) la seguono. Tutti i confronti a
  coppie sono significativi. Per `mixed` l'intervento usa tracce `jump`.
- **Velocità di apprendimento**: `split` raggiunge il miglior val prima di
  tutte (≈850 step), `mixed` per ultima (≈2125); `direct`, `jump` e `comp`
  non sono distinguibili fra loro.

### Conclusioni

Valgono per questo setup: tanti dati, modello piccolo, accuratezze vicine al
tetto.

1. **Con abbastanza dati, la traccia non serve all'accuratezza.** `direct`
   vale quanto `split` ed è meglio delle tracce sequenziali (`jump`,
   `comp`): la traccia è una cosa in più da imparare e, se il compito si
   risolve "a mente", costa solo qualche errore. `comp` è la più fragile,
   probabilmente perché ha più passi in cui sbagliare. Se le tracce aiutino
   con pochi dati resta da vedere (regime `low`).
2. **Chi non scrive la traccia ragiona "di nascosto"; chi la scrive, no.**
   Il livello del caso è 0.55 per `carry` (il 45% delle somme ha il riporto)
   e ≈0.10 per `units_sum`. `direct` codifica il carry già sul `|` (90%,
   fino al 98% in alcuni seed); le strategie con traccia sono poco sopra il
   caso (`jump` 0.57) e su `units_sum` esattamente al caso. Non pianificano
   in anticipo: calcolano mentre scrivono, e la traccia è uno spazio di
   lavoro vero, non una spiegazione a posteriori.
3. **Usare la traccia non vuol dire dipendere dall'ultimo passo: conta la
   forma della traccia.** `jump`, `comp` e `mixed` seguono la traccia
   alterata nel 69–88% dei casi, quindi la risposta dipende davvero da ciò
   che è scritto. `split` la ignora quasi sempre (1%), eppure al `|` non sa
   ancora il risultato: lo calcola durante la traccia ma non lo legge
   dall'ultimo passo. Ipotesi, da verificare: in `split` i passi intermedi
   indipendenti (`40+30=70;7+6=13`) contengono già tutta l'informazione e la
   risposta viene ricostruita da lì, mentre nelle catene sequenziali
   l'ultimo passo è l'unico punto dove sta il risultato. In generazione
   libera traccia e risposta sono sempre coerenti (coerenza ≈ 1.0): questa
   infedeltà si vede solo intervenendo.
4. **Il formato della traccia cambia la velocità di apprendimento:** `split`
   impara circa il doppio più in fretta; `mixed`, che deve imparare tre
   formati, è la più lenta.

In sintesi: le tracce spostano il calcolo dal prompt alla traccia, ma quanto
la risposta dipenda causalmente da ciò che è scritto lo decide la struttura
della traccia, non il fatto di averne una. Una traccia scomposta in pezzi
indipendenti può essere utile e poco fedele allo stesso tempo.

**Limiti:** un solo regime di dati, vicino al tetto; una sola architettura,
molto piccola; il probe prende il layer migliore valutato sul test;
l'intervento è solo "+1 sull'ultimo passo" su 1000 problemi, e per `mixed`
usa sempre tracce `jump`.

**Prossimi passi:**
1. `make sweep-low`: con pochi dati le tracce diventano utili?
2. Alterare un passo intermedio di `split` (es. `7+6=14`) per verificare
   l'ipotesi del punto 3.
3. Probe sul `>` (`--pos answer`): dove compare il carry nelle strategie
   con traccia?

## Paper

[`paper/paper.pdf`](paper/paper.pdf): *Where Does the Model Do the Arithmetic?
Human-Style Reasoning Traces, Latent Computation and Faithfulness in a Tiny
Transformer* (in inglese). Sorgente Typst in `paper/paper.typ`, figure
generate con `python paper/figs.py runs/full/metrics.json` (da lanciare dentro
`paper/`); compilazione: `pip install typst matplotlib`, poi
`python -c "import typst; typst.compile('paper.typ', output='paper.pdf')"`.

## Esperimenti da provare

1. **Efficienza dei dati**: `--max 99 --test-frac 0.8` (pochi esempi): le
   tracce aiutano di più quando i dati scarseggiano?
2. **Intervento causale sulla traccia**: forza una traccia con un passo
   sbagliato (es. `13+7=19;...`) e guarda se la risposta segue la traccia o
   il "vero" risultato. Se ignora l'errore, la traccia è decorativa.
3. **Generalizzazione in lunghezza**: addestra su `--max 99` e testa su
   numeri a 3 cifre (serve cambiare le position embedding, ad es. RoPE o
   indici relativi: con quelle assolute fallisce quasi sicuramente).
4. **Strategia scelta dal modello**: con `mixed`, quale strategia sceglie in
   greedy decoding, e dipende dal problema (es. `comp` quando b finisce per 8-9)?
