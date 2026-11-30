# 02 — Scelta del modello

## Criteri

1. **Intelligenza** (prima di tutto): ragionamento, codice, istruzioni, italiano.
2. **Memoria**: tutto quello che viene letto *a ogni token* deve stare in RAM. Budget ≤ ~8,5 GB.
3. **Byte letti per token**, che fissano la velocità di decode (~90 GB/s effettivi).
4. **FLOP per token**, che fissano la velocità di prefill: conta per prompt e documenti lunghi.
5. **KV cache piccola** a 32k di contesto.
6. Licenza aperta e lavoro pesante (quantizzazione/addestramento) **già fatto da altri**.

## Candidati principali (novembre 2026)

| | **A. Ternary Bonsai 2.5 27B** | **B. Gemma 4 26B-A4B** | C. Qwen3.5-9B (riserva) |
|---|---|---|---|
| Base | Qwen3.8-27B, denso ibrido (75% attenzione lineare) | MoE 128 esperti, top-8, SWA 5:1 | denso ibrido DeltaNet 3:1 |
| Param. tot / attivi | 27,4B / ~25,6B | 25,2B / 3,8B | 9B / 9B |
| Peso su disco | **5,93 GB** (1,76 bpw, PTQ1_0) · 7,67 GB (Q2_0) | ~14 GB @Q4 · ~10 GB @3 bpw · ~8 GB con REAP 25% | ~5,5 GB @Q4 |
| GPQA-Diamond | **87,7** (FP16: 90,5) | 82,3 (non quantizzato) | 81,7 |
| LiveCodeBench v6 | **83,0** (FP16: 87,6) | 77,1 | 65,6 |
| AIME 2026 | **94,2** | 88,3 | — |
| IFEval | 90,8 | — | 91,5 |
| Media 16 bench | 82,12 contro 84,32 FP16 (**97,4%**) | — | — |
| Byte/token (decode) | ~5,6 GB | ~1,7–2,6 GB | ~4,7 GB |
| Decode stimato (kernel nostro, prima di MTP) | ~15–17 t/s | ~35–45 t/s | ~19 t/s |
| Decode stimato con MTP | **~28–32 t/s** | da misurare | ~30 t/s |
| MTP | sì (file `-mtp.gguf`, 1,5–1,8× dichiarato) | drafter separato (Google: "may not yield speedups" senza molto parallelismo) | sì, integrato |
| **Prefill** (FLOP/token) | ~51 GFLOP → **~60–100 t/s** 😬 | ~7,6 GFLOP → ~400–600 t/s | ~16 GFLOP → ~200–400 t/s |
| Licenza | Apache 2.0 | Apache 2.0 | Apache 2.0 |

I numeri di Bonsai vengono dal model card PrismML (thinking, sforzo "xhigh") e non sono indipendenti.
Una prova indipendente (MODEL magazine, llama.cpp stock, solo CPU) ha misurato **3,3 t/s**: è il segno che
**mancano kernel ternari buoni per CPU**, ed è esattamente il lavoro che facciamo noi.

## La ricerca sul ternario: cosa esiste davvero

**Gemma 4 ternario: niente di utilizzabile.**
- `CMSManhattan/JiRackTernaryGemma4_26b`: i log del repository stesso dicono che il QAT **non era finito**
  (λ = 0,04 su 1,0, "expect broken output"), il tokenizer è diverso e non ci sono valutazioni. Da scartare.
- `AsadIsmail/gemma-4-31B-it-ternary`: "ternario" solo di nome. Sono ~8–10 bit/peso, in un formato non GGUF, e la verifica si limita a 3 prompt guardati a occhio.

**Farlo noi su Gemma 4: non fattibile con Kaggle.**
- I metodi post-training migliori del 2026 (CAT-Q, ScaleQ-1.58) richiedono **8–60 ore su 8×A100-80GB**.
  Due T4 sono circa 40 volte meno potenti.
- E la qualità resta bassa sui MoE: Qwen3-30B-A3B ternario PTQ conserva **~70–80%** su matematica e codice
  (Math-500 97,6 → 76,8; HumanEval+ 86,6 → 60,4).
- La differenza con Bonsai la fa il **QAT/distillazione su larga scala** che ha fatto PrismML. Noi non
  possiamo permettercelo, quindi **usiamo il loro risultato**.

**Bonsai 2.5 27B è l'unico ternario "fatto bene" adatto a noi.**
- Formato: trit {-1, 0, +1} con una scala FP16 ogni 128 pesi, in **base di Hadamard a blocchi**. A runtime
  bisogna applicare la stessa trasformata alle attivazioni.
- Il formato Q2_0 gira su llama.cpp stock (build ≥ b11556). PTQ1_0 (il più compatto) richiede il fork PrismML,
  che però ha kernel solo per CUDA e Metal: **su ARM CPU non c'è niente di ottimizzato**.

## Riferimento esterno: openset-llm (x86, novembre 2026)

[openset-llm](https://github.com/opensetlabs/openset-llm) (MIT) fa girare **Bonsai-2-27B PTQ1_0 (5,95 GB)** solo su CPU x86,
con patch al fork PrismML di llama.cpp. Numeri loro, dal README:

| Macchina | Decode normale | Con MTP (speculativo) | Prefill pp512 |
|---|---|---|---|
| Ice Lake, 8 vCPU / 8 GB | 9–10 t/s | **17–20 t/s** | 44–49 t/s |
| Zen 4 EPYC, 8 vCPU | — | 21 t/s | ~40 t/s |
| Zen 5 EPYC, 8 vCPU | ~22 t/s | **35–36 t/s** | — |

Cosa ci dice:
- **Funziona già quello che vogliamo fare**: kernel ternari scritti a mano + MTP (accettazione ~0,75, circa 1,9×)
  + ripresa del prompt da stati salvati su disco. La qualità resta invariata (GSM8K 39/40, PPL identica).
- **Su ARM non c'è niente**: per ARM64 usano il kernel generico del fork, con la nota "builds; untested". I loro kernel
  usano AVX-512 VBMI (`vpermb` come tabella di lookup), e su NEON l'equivalente è `TBL`. **Portarli e migliorarli per
  Oryon è il nostro contributo.**
- **Il prefill è davvero il punto debole** (~45 t/s su x86, e loro stessi scrivono "50 minuti" per un prompt da 64k).
  La loro soluzione è la ripresa del prompt da stati salvati, che va nel nostro piano (Fase 4).

### Quanto può andare veloce davvero (Bonsai, denso)

Ogni passo del modello legge ~5,6 GB. È un limite fisico, valido con qualsiasi kernel:

| | Passi/s del modello | × token accettati per passo | = token/s |
|---|---|---|---|
| Limite teorico (135 GB/s) | 24 | — | — |
| Realistico (85–95 GB/s) | **15–17** | 1 (senza speculativo) | 15–17 |
| + MTP come openset (~1,9×) | 15–17 | ~1,9 | **~28–32** |
| + draft ad albero / lookup su codice e riscritture | 15–17 | 2,2–2,5 (dipende dal testo) | 33–40 sui testi favorevoli |

"Memoria separata" o "unificata" non cambia questi conti: la CPU legge comunque dalla LPDDR5x. La memoria
unificata conta solo per far lavorare CPU e GPU sugli stessi pesi senza copie (prefill). Per andare **ben oltre i ~30–40 t/s**
servono meno byte per passo, cioè un MoE come Gemma 4 (~2 GB/passo → 45+ t/s), al prezzo di un po' di intelligenza.

## Il punto di Windows che "fa spazio"

Funziona così: se i pesi sono **mappati da file** (mmap), Windows può scaricare dalla RAM le pagine meno usate
e rileggerle dall'SSD quando servono, senza passare dal pagefile.

- **Con un MoE (Gemma 4) funziona bene.** A ogni token servono solo 8 esperti su 128 per strato. Gli
  esperti "caldi" restano in RAM, quelli rari tornano dall'SSD (il P310 legge a diversi GB/s). Si può tenere
  un Gemma 4 26B più grande della RAM libera e lasciare che il sistema gestisca: il degrado è graduale.
- **Con un modello denso (Bonsai) non funziona.** Ogni token legge *tutti* i pesi: se una parte finisce su
  disco, la velocità crolla. Quindi i 5,93 GB devono restare in RAM. Ci stanno, ma sono "fissi".

## Sintesi del trade-off

- **A — Bonsai 2.5 ternario**: il **più intelligente** in assoluto, anche più di Gemma 4 26B non quantizzato, e il più
  piccolo. Il lavoro di kernel è nuovo e interessante: GEMV ternario + Hadamard su NEON, dove oggi esiste
  solo un risultato da 3,3 t/s. Contro: **prefill lento** (27B densi: un prompt da 32k costa minuti, va mitigato con la prefix cache)
  e decode intorno a 15 t/s, ~25 con MTP.
- **B — Gemma 4 26B-A4B**: **più veloce**, soprattutto sui prompt lunghi (5–8×), elastico con la RAM grazie al MoE + mmap.
  Contro: meno intelligente di A, la quantizzazione sotto 4 bit la facciamo noi (rischio qualità, da misurare)
  e non esiste un ternario buono.
- **C — Qwen3.5-9B**: rete di sicurezza se A e B falliscono i gate.

**Raccomandazione:** dipende dall'uso.
- Per ragionamento, codice e risposte di qualità con prompt medi (≤ 8k), **A**.
- Per agenti che macinano documenti lunghi a ogni richiesta, **B**.

La Fase 1 misura entrambi su questa macchina prima di decidere.
