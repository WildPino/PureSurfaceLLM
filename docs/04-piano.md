# 04 — Percorso a fasi con gate di validazione

Regola: **nessuna fase parte se il gate precedente non è passato con numeri scritti** in
`bench/RESULTS.md`. Se un gate fallisce, si torna indietro o si cambia strada. Non si va avanti "a sentimento".

Durata: MVP in **2 settimane** (Fasi 0–3), completo in **4 settimane** (Fasi 4–5).

---

## Fase 0 — Misure e setup (giorni 1–2)

Obiettivo: sostituire le stime di 01-hardware.md con numeri misurati.

- [ ] Toolchain: LLVM ARM64 (clang-cl) + Ninja. Build nativa ARM64 di llama.cpp (CPU + OpenCL Adreno).
- [ ] Microbenchmark di banda CPU (stile STREAM, 1→10 thread, per cluster) e GPU (OpenCL, buffer vs image).
- [ ] Picco di calcolo: loop SDOT/SMMLA su CPU, FP16/INT8 dot su GPU.
- [ ] Test termico: 10 minuti di carico continuo per vedere se e quanto la frequenza cala.
- [ ] `llama-bench` stock (build ≥ b11556) su questi modelli → pp512, tg128, tg a profondità 16k/32k, CPU contro OpenCL:
  - Ternary Bonsai 2.5 27B Q2_0;
  - Gemma 4 26B-A4B Q3/Q4 con mmap, in due prove: tutto in RAM, e RAM limitata (esperti dall'SSD);
  - Qwen3.5-9B Q4_K_M come riferimento.
- [ ] Microbenchmark del kernel ternario: quanti pesi/ciclo riesce a fare un GEMV ternario NEON (LUT/TBL e SDOT) rispetto alla banda.
      Se è il calcolo a limitare e non la banda, il decode di Bonsai resta sotto le stime.

**Gate G0**: banda CPU effettiva ≥ 80 GB/s; baseline dei tre modelli registrata. Se la banda è molto più bassa
(< 60 GB/s), si rivede l'intero budget di velocità.

## Fase 1 — Validare la scelta del modello (giorni 2–5) · Kaggle

Obiettivo: scegliere **modello + quantizzazione** con dati, non con le classifiche online.

- [ ] Kaggle (llama.cpp CUDA su 2×T4): logit di riferimento Q8_0 su ~300 prompt (italiano, codice, ragionamento, chat).
- [ ] **KL-divergence e accordo top-1** delle quantizzazioni candidate rispetto al riferimento.
- [ ] Eval su task (Kaggle, stessi GGUF): sottoinsiemi di GPQA-D, MMLU-Pro, LiveCodeBench, IFEval, più ~50 prompt
      italiani giudicati. Con e senza thinking.
- [ ] Stessa eval per A (Bonsai 2.5 Q2_0) e per B (Gemma 4 26B-A4B: Q4_K_M, mix 3 bpw, REAP 20–25% + 3 bpw).
      Per Bonsai si verifica in modo indipendente il "97% del FP16" dichiarato.
- [ ] imatrix / sensibilità per tensore (solo per B: Bonsai è già quantizzato e non si tocca).
- [ ] Profilo d'uso: misurare la lunghezza tipica dei prompt reali, che decide quanto pesa il prefill lento di A.

**Gate G1**: scelta firmata di **un** modello (il runtime è specializzato). A vince se la sua qualità si conferma e il
prefill con prefix cache è accettabile per l'uso reale. B vince se la differenza di qualità è piccola e serve velocità
su prompt lunghi. C solo se A e B falliscono.

## Fase 2 — Runtime v0: decode su CPU corretto (giorni 5–11)

- [ ] Convertitore GGUF → formato `.psw`: layout riordinato per SDOT, blocchi ≤128 MB, mmap.
- [ ] Motore C/C++ solo-Qwen3.5-9B: embedding, RMSNorm, DeltaNet (conv + step ricorrente), gated attention + RoPE
      parziale, FFN, `lm_head`, campionamento. Tokenizer: riusato (llama.cpp o `tokenizers`), non riscritto.
- [ ] Verifica strato per strato contro llama.cpp/HF (dump dei tensori, tolleranze).
- [ ] Kernel GEMV int4×int8 SDOT, fusioni, thread pool persistente, large pages.

**Gate G2**: accordo top-1 ≥ 99% con llama.cpp sugli stessi pesi; decode **≥ baseline llama.cpp**, con obiettivo
≥ 85% della banda misurata in G0.

## Fase 3 — Moltiplicatori di decode (giorni 10–16)

- [ ] Speculative decoding con la **testa MTP** di Qwen3.5 (draft 1–3 token, verifica in batch).
- [ ] Vocabolario ridotto (~32k token frequenti) solo per il draft (FR-Spec): il draft costa quasi niente.
- [ ] KV cache in Q8.
- [ ] Mix di quantizzazione finale dalla Fase 1.

**Gate G3 (= MVP, fine settimana 2)**: su chat reali in italiano e codice, **velocità effettiva ≥ 1,5× la baseline di G0**
(obiettivo ~28–35 t/s) con output identico al decode non speculativo (greedy) o statisticamente equivalente (sampling).

## Fase 4 — Prefill e contesto lungo (giorni 15–23)

- [ ] GEMM prefill: A) CPU i8mm (SMMLA) e B) Adreno OpenCL zero-copy. Si sceglie con i dati di G0.
- [ ] Attenzione split-K per 32k, KV Q8.
- [ ] **Prefix cache**: snapshot di KV + stato DeltaNet su disco/RAM, per non rifare il prefill di system prompt e documenti.

**Gate G4**: prefill ≥ 2,5× la baseline (obiettivo ≥ 400 t/s a 8k); prompt da 32k con TTFT misurato e decode a 32k
≥ 80% del decode a contesto vuoto.

## Fase 5 — Uso reale e chiusura (giorni 22–28)

- [ ] Server HTTP con API `/v1/chat/completions` (streaming), chat template, tool calling.
- [ ] Report finale: tabella baseline → v0 → MTP → prefill, con qualità per ogni passo.

**Gate G5**: una settimana di uso quotidiano senza crash; numeri finali riproducibili con un solo script.

## Fase 6 — Solo se avanza tempo

- NPU Hexagon per il prefill.
- "Guarigione" della quantizzazione con LoRA/distillazione da logit del modello bf16 (Kaggle).
- Traccia B MoE come secondo motore.

---

## Budget Kaggle (90 h/settimana, 2×T4)

| Uso | Ore stimate | Fase |
|---|---|---|
| Logit di riferimento + KL di 4–6 quantizzazioni | ~8 h | 1 |
| Eval su task (thinking = molti token) | ~30–40 h | 1, 3 |
| imatrix / sensibilità per tensore | ~5 h | 1 |
| Traccia B: REAP + quantizzazione + eval MoE | ~25–35 h | 1 |
| (Opzionale) LoRA di recupero qualità | ~30 h | 6 |

Nota T4: niente bf16 nativo. Il riferimento si fa con GGUF Q8_0 su llama.cpp CUDA (praticamente senza perdita),
non con transformers in fp16, che su Qwen/Gemma rischia overflow.

## Rischi principali

| Rischio | Impatto | Mitigazione |
|---|---|---|
| Banda reale del 10-core più bassa del previsto | velocità | misurata in G0 prima di tutto |
| Throttling termico del Surface | velocità sostenuta | test di 10 minuti in G0; si ottimizza per il regime stabile |
| RAM occupata da Windows e app | crash / swap | budget ≤ 8,5 GB, mmap, allocazioni misurate |
| Il kernel DeltaNet è nuovo, con pochi riferimenti | correttezza | oracolo llama.cpp/HF strato per strato |
| Accettazione MTP bassa sui nostri prompt | meno guadagno da Fase 3 | misurata subito; si può aggiungere draft multi-token |
| Il prefill GPU zero-copy richiede layout diversi | complessità | decisione con dati in G0/G4; fallback CPU i8mm |
