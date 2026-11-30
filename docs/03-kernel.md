# 03 — Strategia per runtime e kernel

## La verità sui limiti (da tenere presente sempre)

Il decode è **limitato dalla banda**. llama.cpp ottiene già ~70% del picco teorico (95 su 135 GB/s).
Anche con kernel perfetti all'85–90% del picco, **i kernel da soli valgono al massimo ~1,2–1,3×** sul decode.

I moltiplicatori veri sono tre, e il piano li persegue tutti:

| Leva | Guadagno atteso | Dove interviene |
|---|---|---|
| **Token per forward pass** (MTP / speculative) | **1,5–2,2×** | decode |
| **Meno byte per token** (quantizzazione mirata, vocabolario ridotto nel draft, eventuale MoE) | 1,1–2× | decode |
| **Kernel specializzati** (layout, fusioni, thread pool, large pages) | 1,1–1,3× sul decode, **2–3× sul prefill** | entrambi |

Sul **prefill** (prompt lunghi, 32k) il discorso si ribalta: conta il calcolo, e lì llama.cpp usa
solo ~30% del picco INT8 della CPU. **È lì che i kernel scritti da noi pagano di più.**

## Architettura proposta: "un motore, un modello, una macchina"

Un runtime C/C++ che sa eseguire **solo** il modello scelto al gate G1. Le forme dei tensori sono costanti a
compile time e il layout dei pesi è scelto per Oryon e Adreno.

```
           ┌────────────── pesi: UNA sola copia in RAM (memoria unificata) ─────────────┐
           │  formato nostro .psw: blocchi ≤128 MB, layout interleaved per SDOT/SMMLA   │
           └──────────────┬───────────────────────────────────────┬────────────────────┘
                          │ zero-copy                             │ zero-copy
                  ┌───────▼────────┐                     ┌────────▼─────────┐
                  │ CPU (decode)   │                     │ GPU Adreno       │
                  │ GEMV int4×int8 │                     │ (prefill GEMM)   │
                  │ NEON SDOT      │                     │ OpenCL, FP16/I8  │
                  └────────────────┘                     └──────────────────┘
```

- **Decode su CPU**: GEMV con pesi int4 e attivazioni quantizzate int8 al volo (SDOT, `vdotq_s32`).
  Il layout dei pesi è riordinato in modo che ogni thread legga memoria contigua.
- **Prefill**: due candidati, da scegliere con i microbenchmark della Fase 0:
  - A) GEMM su CPU con **i8mm (SMMLA)**: più semplice, una sola memoria e un solo codice;
  - B) GEMM su **Adreno via OpenCL** sugli stessi buffer, **senza copia** (questo è il vantaggio della memoria unificata).
    Rischio: il layout ottimo per la GPU (SoA, image-backed) è diverso da quello per la CPU. Possibile
    compromesso: layout comune "a blocchi di 32", oppure una copia GPU solo dei pesi FFN.
- **Riferimento e oracolo**: llama.cpp e HF transformers restano lo strumento per verificare la
  correttezza strato per strato (dump dei tensori, confronto con tolleranze). Niente "sembra funzionare".

## Lista dei kernel (famiglia `qwen35`: vale sia per Bonsai 2.5 27B sia per Qwen3.5-9B)

Bonsai 2.5 deriva da Qwen3.8-27B, con la stessa architettura ibrida (GGUF arch `qwen35`). Cambia solo il GEMV, che diventa ternario.

| Kernel | Decode | Prefill | Note |
|---|---|---|---|
| RMSNorm + quantizzazione attivazioni int8 (fuso) | ✓ | ✓ | elimina un passaggio in memoria |
| GEMV int4×int8 (SDOT), gate+up fusi + SiLU | ✓ | | è ~80% del tempo di decode |
| GEMM int4×int8 (SMMLA) oppure OpenCL | | ✓ | il collo di bottiglia del prefill |
| Gated DeltaNet: step ricorrente (stato 128×128 per testa) | ✓ | ✓ (scan) | ~12M MAC/token: trascurabile, scan sequenziale ok anche in prefill |
| Conv1D causale (kernel 4) del DeltaNet | ✓ | ✓ | |
| Gated attention con RoPE parziale (64/256) + KV Q8 | ✓ | ✓ | split-K sul contesto per 32k |
| `lm_head` + campionamento (top-k/top-p) | ✓ | | candidato per vocabolario ridotto nel draft |
| Testa MTP (1 strato) + verifica a 2–4 token | ✓ | | verifica in batch: costo di banda ≈ un token |

## Infrastruttura che conta su Windows ARM

- **Thread pool persistente** con spin-wait, thread fissati ai core (`SetThreadAffinityMask` /
  CPU Sets) e niente `std::thread` per ogni op. Con circa 200 GEMV per token, la sincronizzazione pesa davvero.
- **Large pages** (`VirtualAlloc` + `MEM_LARGE_PAGES`, richiede il privilegio `SeLockMemoryPrivilege`) per ridurre i TLB miss su 5 GB di pesi.
- **Compilatore**: clang-cl ARM64 (LLVM per Windows ARM64). MSVC va bene come fallback. Il gcc di MSYS2
  presente è x64 emulato: **escluso**.
- Modalità alimentazione "Prestazioni migliori", con alimentatore collegato. Va misurato il throttling termico su 5–10 minuti.

## GPU: OpenCL o Vulkan?

**OpenCL** per l'Adreno. Qualcomm stessa lo usa per llama.cpp (slide IWOCL 2026) perché espone
pesi in *image/texture*, memoria on-chip, `cl_qcom_reqd_sub_group_size`, recordable queues e dot INT8.
Vulkan ha limiti più stretti (buffer da 128 MB) e storicamente su questo chip va peggio.
Driver OpenCL già registrato: `OpenCL_adreno.dll`.

## Se vince Bonsai ternario (modello A): i kernel da scrivere

**Riferimento da studiare:** [openset-llm](https://github.com/opensetlabs/openset-llm) (MIT): `kernels/ptq1-*.inc` (AVX-512 VBMI / AVX2),
`patches/0003-x1-speculation.patch` (MTP), `patches/0007-resume.patch` (ripresa del prompt). Tutto è x86. Il lavoro è tradurre le
idee in NEON (`vpermb` → `TBL`, VNNI → `SDOT`) e adattarle a Oryon, che ha 4 pipe NEON da 128 bit e 10 core veri.
Se riusiamo il loro codice, va conservata la licenza MIT con l'attribuzione.

- **GEMV ternario.** Ogni peso è −1/0/+1 con una scala ogni 128. Due strade da confrontare in Fase 0:
  - **LUT (stile T-MAC)**: per gruppi di 4 attivazioni si precalcolano le 81 combinazioni possibili
    (oppure 16 con la decomposizione segno/presenza), e i trit fanno da indici per `TBL` NEON. Niente moltiplicazioni.
  - **SDOT**: si scompattano i trit in int8 al volo e si usa `vdotq_s32`. Più semplice, ma lo scompattamento costa istruzioni.

  Obiettivo: ~12 pesi/ciclo/core per stare al passo con la banda. Il formato PTQ1_0 (1,76 bpw) legge
  meno byte ma è più costoso da decodificare di Q2_0 (2 bit secchi). Lo decide il microbenchmark.
- **Hadamard a blocchi sulle attivazioni** (FWHT in-place, O(n log n)): va fusa con RMSNorm e con la quantizzazione delle attivazioni.
- **Prefill**: è il punto debole (27B densi). GEMM ternario su CPU (SMMLA dopo scompattamento) e/o Adreno.
  Poi **prefix cache** obbligatoria: KV + stato lineare salvati, per non rifare mai il prefill dello stesso contesto.

## Se vince Gemma 4 26B-A4B (modello B): esperti e memoria

- **GEMV MoE** (`mul_mat_id`): solo gli 8 esperti scelti, ciascuno ~2816×704. È decode ideale per la CPU.
- **Esperti su mmap** con Windows che gestisce la RAM. In più, una nostra *cache degli esperti caldi*
  (statistiche di routing) e prefetch asincrono dall'SSD per lo strato successivo, mentre si calcola quello corrente.
- Attenzione SWA da 1024 + 5 strati globali con K=V unificati: KV quasi gratis.

## NPU Hexagon: fuori dal percorso critico

È potenzialmente il migliore per il prefill (45 TOPS, poca energia), ma su Windows richiede librerie HTP
firmate, ha un limite di ~3,5 GB per sessione e un toolchain separato (Hexagon SDK). Il backend
`ggml-hexagon` di llama.cpp è ancora sperimentale. In 2–4 settimane il rischio è troppo alto: lo
teniamo come "fase 6, se avanza tempo".
