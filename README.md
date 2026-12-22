# EchoNet-QC: Voice Defect Logging for Automotive Quality Inspection

EchoNet-QC turns a quality inspector's spoken defect report on a noisy automotive production line into a structured, confirmable defect record.

> Inspector says: *"Left rear door, outer panel, zone A, dent, two millimeters, grade B."*
>
> System returns: `{"location": "left rear door", "part": "outer panel", "zone": "A", "defect": "dent", "size_mm": 2.0, "grade": "B"}`
> The inspector checks the card, fixes any field, and confirms. The record is saved and can be exported as CSV or JSON.

This project upgrades **EchoNet**, a course speech-to-text project (BiLSTM + CTC, basic RNN, fine-tuned wav2vec 2.0, beam search with a KenLM 3-gram, Streamlit app), originally at
`https://github.com/OnetoTommy/Neural-Network-Course/tree/main/Speech_to_Text`.
About 70% of that code is reused. This README is the specification for building the new repository.

---

## 1. Goals

1. **Noise robustness:** measure and reduce recognition errors under real factory noise (stamping, welding, assembly, pneumatic tools, alarms) from −5 dB to 20 dB SNR.
2. **Domain accuracy:** recognize inspection vocabulary (locations, parts, defect types, sizes, grades) reliably, not just general English.
3. **Structured output:** convert each utterance into a defect record and evaluate the record, not only the word error rate.
4. **Usable tool:** a local Streamlit app with an inspection mode (record, review, confirm, export) and a data-collection mode (read prompts, record, save to manifest).
5. **Reproducible research:** fixed seeds, fixed noisy test sets saved to disk, speaker-disjoint splits, and confidence intervals, so results can support a paper and a public benchmark.

### Research contributions

1. **Task:** structured voice defect logging. Prior industrial speech work recognizes a fixed set of commands or a single defect term per utterance; EchoNet-QC transcribes free dictation of a full record (location, part, zone, defect type, size, grade) and evaluates the record, not only the words.
2. **Benchmark:** a speaker-disjoint benchmark with real human speech, unseen factory noise and a real-condition test set (`test_real`), released with mixing scripts so others can compare methods on the same data.
3. **Systematic comparison:** published industrial pipelines are reproduced as baselines (R1, R2 in Section 8) and compared with domain decoding and noise-augmented fine-tuning on the same test sets, with ablations and the simulation-to-real gap reported.
4. **False-record risk:** noise augmentation can make a recognizer produce output from noise or chit-chat. EchoNet-QC measures the false-record rate and controls it with push-to-talk, voice activity detection and calibrated per-field confidence ("please repeat" instead of guessing).
5. **Deployable tool:** offline, CPU-only inspection app with confirm/edit logging as a usability measure.

The individual techniques (wav2vec 2.0, n-gram LMs, hotwords, noise augmentation, voice cloning) are existing methods; the contribution lies in the task, the benchmark and the comparison. Claims of "first" must be re-checked against the literature before submission.

### Related work we build on

| Work | What we reuse | Gap we address |
| --- | --- | --- |
| De Simone et al., *Context-aware data augmentation for enhanced speech command recognition in industrial environments*, Scientific Reports 15:17445 (2025), doi:10.1038/s41598-025-01886-3 | Curriculum noise injection (per-epoch / Gaussian per-epoch SNR schedule), random gain to simulate speaker distance, recording at 1 m / 2 m facing and turned away, synthetic speakers via zero-shot voice cloning, confidence threshold with temperature calibration, the MIVIA Speech Command dataset | Fixed 10-command classification; they report that stronger augmentation lowered rejection of noise and chit-chat |
| Murgia et al., *Noise-Robust Speech Transcription with Quantized Language Model Correction for Industrial Settings*, ICINCO 2025, doi:10.5220/0013704200003982 | DeepFilterNet → Whisper → quantized small LM corrector pipeline; their public English test audio | Synthetic (TTS) test speech; one defect term per sentence; no real-condition data |
| UNED synthetic industrial ASR dataset (2025; four noise types × eleven SNR levels, about 22 h; Wav2Vec2 vs Whisper) | Multi-SNR evaluation protocol | Mostly synthetic data |

### Non-goals (for now)

- Real-time streaming while the inspector speaks (record-then-transcribe is enough).
- Languages other than English (Mandarin is a possible later phase).
- Integration with a plant MES or quality database (export files only).

---

## 2. System overview

```
microphone / WAV
   └─> load (mono, 16 kHz)                       src/features.py   (reused)
        └─> [optional] speech enhancement         src/enhance.py    (new, V2.0)
             └─> acoustic model (CTC)             src/models.py     (reused)
                  └─> beam search + domain LM + hotwords   src/decode.py, src/lm.py (extended)
                       └─> inverse text normalization       src/itn.py        (new)
                            └─> defect parser: fillers, self-corrections,
                                multi-defect split, slot filling           src/parser.py     (new)
                                [optional] constrained small-LM parser      src/parser_llm.py (new, V2.0)
                                 └─> review / confirm / export   app.py (extended)
```

Training adds waveform-level noise and reverberation before feature extraction (`src/noise_aug.py`).

---

## 3. Key design constraints (read before coding)

These come from the existing code and must be respected.

1. **Keep the 29-class CTC vocabulary** (`<blank>`, space, apostrophe, A–Z) in `src/text.py`. Do **not** change the model output layer, so existing checkpoints can be fine-tuned directly.
2. **Numbers are spoken and stored as words.** `normalize_text` drops digits, so all transcripts and prompts must spell numbers out (`2 mm` → `TWO MILLIMETERS`, `0.5` → `ZERO POINT FIVE`). `src/itn.py` converts words back to numbers after decoding.
3. **Noise is added to the waveform, never to features.** In `SpeechDataset.__getitem__`, replace `self.extractor(path)` with three steps: `extractor.load_audio(path)` → `noise_aug(wav)` (training only) → `extractor.features_from_waveform(wav)`. SpecAugment stays as an extra, optional feature-level augmentation.
4. **One schema file drives everything.** `configs/defect_schema.yaml` is the single source for prompt generation, hotwords, the domain LM text, the parser and the evaluation of domain terms. Nothing else hard-codes vocabulary.
5. **Speaker-disjoint splits.** A speaker appears in only one of train, dev or test. Test noise sources must not appear in training noise.
6. **The real-condition test set (`test_real`) is never used for training or tuning**, including LM weight and hotword weight tuning.
7. **CPU compatibility for the app:** must run on an Intel Mac laptop with PyTorch 2.2.2 and Python 3.10–3.12. Streamlit ≥ 1.40 (needed for `st.audio_input`). Training and large evaluations run on **Kaggle Notebooks** (one GPU, see Section 15); the laptop is for development, unit tests and the app.
8. **No identifying data in records:** use an inspection sheet ID, never a VIN. Collected speech uses speaker codes (`S001`), never names.
9. **Never guess a record.** If there is no speech, or a required field is below its calibrated confidence threshold, the system asks the inspector to repeat or edit; it never writes a record the inspector has not confirmed.
10. **One utterance can contain several defects.** `parse()` always returns a list of records (possibly empty); the app, metrics and exports handle lists everywhere.
11. **Compare methods only on the same test sets.** Numbers from other papers are quoted for context, never as head-to-head results, unless our system was run on their released test data.

---

## 4. Repository layout

```
echonet-qc/
├── README.md
├── LICENSE                       # MIT for code; datasets keep their own licenses
├── requirements.txt
├── app.py                        # Streamlit: Transcribe, Inspection mode, Data collection
├── configs/
│   ├── config.yaml               # BiLSTM / RNN settings (extended with augment + domain)
│   ├── config_wav2vec2.yaml
│   ├── defect_schema.yaml        # inspection vocabulary and templates
│   └── annotation_guidelines.md  # transcription and record annotation rules (Section 6.15)
├── src/
│   ├── config.py                 # reused
│   ├── text.py                   # reused (29 classes); add number-to-words helper
│   ├── features.py               # reused
│   ├── dataset.py                # MODIFIED: waveform-level augmentation, extra manifest columns
│   ├── prepare_data.py           # MODIFIED: collected corpus, speaker-disjoint splits
│   ├── models.py, engine.py, train.py      # reused; train.py gets --init-from for fine-tuning
│   ├── decode.py                 # MODIFIED: hotwords
│   ├── lm.py, prepare_lm.py, tune_lm.py    # MODIFIED: domain LM option, hotword weight tuning
│   ├── metrics.py                # reused (WER, CER)
│   ├── evaluate.py               # reused
│   ├── inference.py, transcribe.py         # MODIFIED: return text + structured record
│   ├── schema.py                 # NEW: load and validate defect_schema.yaml
│   ├── make_scripts.py           # NEW: prompt sentences + domain LM text
│   ├── noise_aug.py              # NEW: noise + reverberation mixing
│   ├── make_noisy_sets.py        # NEW: fixed noisy test sets written to disk
│   ├── itn.py                    # NEW: inverse text normalization
│   ├── parser.py                 # NEW: text -> list of defect records (rule-based)
│   ├── parser_llm.py             # NEW (V2.0): schema-constrained small-LM parser, hybrid mode
│   ├── make_cards.py             # NEW: defect cards for free-description collection
│   ├── agreement.py              # NEW: inter-annotator agreement
│   ├── registry.py               # NEW: results registry (commit, config hash, seed, metrics)
│   ├── evaluate_qc.py            # NEW: per-SNR WER, domain-term error rate, slot F1, record accuracy, false-record rate
│   ├── synth_tts.py              # NEW: multi-speaker synthetic prompts (voice cloning), training only
│   ├── calibrate.py              # NEW: per-field confidence thresholds and temperature on dev
│   ├── vad.py                    # NEW: voice activity detection for the app and false-record tests
│   ├── baselines/whisper_eval.py # NEW (V2.0): Whisper zero-shot / fine-tuned baseline
│   ├── baselines/r1_murgia.py    # NEW (V2.0): reproduction of DeepFilterNet + Whisper + small-LM corrector
│   ├── baselines/r2_mivia.py     # NEW (V2.0): reproduction of curriculum noise + gain augmentation recipe
│   └── enhance.py                # NEW (V2.0, optional): DeepFilterNet front end
├── data/                         # not in git
│   ├── LibriSpeech/  noise/  rir/  mivia/  murgia_test/  collected/  cards/  synth/  records/  manifests/
├── checkpoints/                  # not in git
├── results/
├── kaggle/                       # Kaggle kernels (see Section 15)
│   ├── eval_v11/       kernel-metadata.json, run.py
│   ├── train/          kernel-metadata.json, run.py
│   └── build_lm/       kernel-metadata.json, run.py
├── configs/env/                  # environment profiles: local.yaml, kaggle.yaml
└── tests/                        # pytest
```

Copy the reused files from the original EchoNet repository, then apply the changes below.

---

## 5. Data

### 5.1 Sources

| Data | Use | License (verify before publishing) |
| --- | --- | --- |
| LibriSpeech `train-clean-100` (10 h subset), `dev-clean`, `test-clean` | General acoustic training; noisy general benchmark | CC BY 4.0 |
| Mozilla Common Voice (English, small subset) | Accent and device diversity | CC0 |
| **Collected inspection corpus** (this project) | Domain training, dev and test | Own data; requires IRB approval and signed consent |
| MIMII / MIMII DUE background noise (Hitachi, Zenodo) | Training factory noise | Check each version's license; MIMII DG is CC BY-NC-SA 4.0 |
| MUSAN (OpenSLR 17) | General noise, babble | CC BY 4.0 |
| RIRs (OpenSLR 28) | Reverberation of large halls | Apache 2.0 |
| **MIVIA Speech Command (FELICE project)**, Zenodo doi:10.5281/zenodo.14771083 | (a) industrial noise recorded on real assembly sites → training noise; (b) negative samples of workers' normal speech → false-record test; (c) real test set recorded at Centro Ricerche Fiat, Melfi → real-factory WER test (commands are full sentences) | CC BY 4.0 |
| Murgia et al. (ICINCO 2025) public test audio and corrector text (GitHub `Marcomurgia97/audios_NATTER_evaluation`) | Direct comparison on their English test set | Check the repository license before use |
| LibriSpeech speaker prompts for voice cloning | Reference voices for `synth_tts.py` | CC BY 4.0 |
| **Recorded plant noise** (this project) | Test-only noise (unseen during training) | Own data; requires plant permission |

Store noise under `data/noise/<source>/<category>/*.wav`, resampled to 16 kHz mono. A file `data/noise/noise_splits.csv` (`path, source, category, split`) assigns every noise file to `train`, `dev` or `test`. Plant recordings go to `test` only. MIVIA industrial noise is split by recording file so no file appears in both training and test noise.

### 5.2 Manifest format

Extend the existing CSV manifest (keep the first four columns so old code still works):

```
id,path,duration,text,speaker,split,device,noise_type,snr_db,condition,mode,item_id,ref_records,transcript_status
```

- `text`: normalized transcript (upper case, numbers as words).
- `speaker`: speaker code (`S001`) or LibriSpeech speaker ID.
- `device`: `phone`, `headset`, `lapel`, `laptop`, or `unknown`.
- `noise_type`, `snr_db`: empty for clean audio; filled for pre-mixed or real-condition clips.
- `condition`: recording distance and orientation (`1m_facing`, `1m_away`, `2m_facing`, `2m_away`) or empty.
- `device` also takes the value `synthetic` for `synth_tts.py` output.
- `mode`: `read` (scripted prompt) or `free` (spontaneous description of a defect card).
- `item_id`: prompt ID (read) or card ID (free).
- `ref_records`: JSON list of ground-truth records (from the prompt or the card).
- `transcript_status`: `script` (read mode, text = prompt), `asr_draft`, `verified` (checked by one annotator) or `double` (second independent annotation exists). Only `verified`/`double` clips are used for WER on free speech.

Update `FIELDS` in `prepare_data.py`; `read_manifest` must accept manifests that only have the first four columns.

### 5.3 Splits

| Split | Content | Use |
| --- | --- | --- |
| `train` | LibriSpeech 10 h + collected (train speakers); noise mixed on the fly with `train` noise | Training |
| `dev` | Collected (dev speakers), mixed with `dev` noise at fixed SNRs | Checkpoint selection, LM and hotword tuning |
| `test_sim` | Collected (test speakers), mixed with **unseen** `test` noise at −5, 0, 5, 10, 20 dB, written to disk once | Controlled robustness results |
| `test_libri_noisy` | `test-clean` mixed with `test` noise at the same SNRs | Comparison with general ASR literature |
| `dev_free` | Free descriptions by dev speakers, verified transcripts | Tuning the parser, thresholds and hybrid-parser switch on spontaneous speech |
| `test_free` | Free descriptions of held-out cards by test speakers, verified transcripts; recorded clean and mixed with unseen noise, plus a real-condition portion | **Main evidence for the free-dictation contribution** |
| `test_real` | Test speakers reading prompts and describing cards in a real plant or with played-back plant noise | Final results only |
| `test_mivia_crf` | MIVIA real test set (Fiat, Melfi), transcripts = command text | Real-factory WER before our own collection exists |
| `test_murgia` | Murgia et al. English test audio (synthetic, 5 / −5 dB and clean) | Head-to-head comparison with their reported F1 |
| `neg_chitchat`, `neg_noise` | MIVIA negative (normal worker speech) samples; noise-only clips from `test` noise | False-record rate |

Target collected size: 20–30 speakers × 100–150 read prompts (about 4–6 h), plus 30–50 free descriptions per dev/test speaker (at least 10–15 test speakers). Suggested split by speaker: 70% / 10% / 20%. Cards used in `test_free` are never shown to training speakers, and their slot-value combinations do not appear in training prompts or in the LM text.

---

## 6. Module specifications

### 6.1 `configs/defect_schema.yaml` and `src/schema.py`

The schema below is a **starting template**; the vocabulary must be reviewed by someone with automotive inspection experience and use generic industry terms, not any company's internal documents.

```yaml
version: 1
slots:
  location:
    required: true
    values:
      left front door: [left front door, front left door]
      right front door: [right front door, front right door]
      left rear door: [left rear door, rear left door]
      right rear door: [right rear door, rear right door]
      hood: [hood, bonnet]
      roof: [roof]
      tailgate: [tailgate, liftgate]
      left fender: [left fender, left front fender]
      right fender: [right fender, right front fender]
      left side panel: [left side panel, left quarter panel]
      right side panel: [right side panel, right quarter panel]
  part:
    required: false
    values:
      outer panel: [outer panel, outer]
      inner panel: [inner panel, inner]
      sill: [sill, rocker]
      flange: [flange]
      seal: [seal, weatherstrip]
  zone:
    required: true
    spoken_style: nato          # options: letter ("A") or nato ("ALPHA"); nato is less confusable in noise
    values: [A, B, C]
  defect:
    required: true
    values:
      dent: [dent, ding]
      scratch: [scratch]
      crater: [crater]
      dirt inclusion: [dirt, dirt inclusion, inclusion]
      orange peel: [orange peel]
      paint run: [run, paint run, sag]
      weld spatter: [weld spatter, spatter]
      burr: [burr]
      crack: [crack]
      wrinkle: [wrinkle]
      missing sealer: [missing sealer, no sealer]
      gap out of tolerance: [gap, gap out of tolerance]
      flush out of tolerance: [flush, flush out of tolerance]
  size_mm:
    required: false
    type: number
    units: [millimeter, millimeters, mil, mils]
    range: [0.1, 999]
  grade:
    required: true
    spoken_style: nato
    values: [A, B, C, D]
fillers: [uh, um, er, ah, okay, so, like]
correction_markers: [no, sorry, i mean, correction, scratch that, wait]
segment_markers: [and also, another, next]
templates:
  - "{location} {part} zone {zone} {defect} {size_mm} millimeters grade {grade}"
  - "{location} zone {zone} {defect} grade {grade}"
  - "{defect} on {location} {part} zone {zone} about {size_mm} millimeters grade {grade}"
  - "{location} {defect} {size_mm} millimeters zone {zone} grade {grade}"
```

`schema.py` must:
- load and validate the file (unknown keys, duplicate synonyms across canonical values, empty slots → clear error);
- expose `canonical(slot, phrase)`, `all_terms()` (normalized upper-case words for hotwords and domain-term scoring) and `spoken(slot, value)` (applies `spoken_style`, e.g. `B` → `BRAVO`).

### 6.2 `src/make_scripts.py`

```
python -m src.make_scripts --schema configs/defect_schema.yaml --n 3000 --seed 42 \
    --out data/collected/prompts.csv --lm-text data/lm/domain_text.txt
```

- Fill templates by sampling slot values and synonyms, balancing coverage so every canonical value appears at least 30 times.
- Sizes: integers 1–20 and decimals with one place (`ZERO POINT FIVE`, `ONE POINT TWO`), spelled out using the helper in `text.py`.
- `prompts.csv` columns: `prompt_id, display_text` (human-readable, digits allowed), `spoken_text` (normalized, numbers as words), `record_json` (the ground-truth record).
- No duplicate `spoken_text`. Write a separate held-out set of prompts (different value combinations) for test speakers.
- **Free-form variation** so the LM and parser do not learn a single word order. Configurable rates (defaults in brackets):
  - shuffled slot order and alternative connective phrases ("on the", "there's a", "at") [all templates];
  - fillers and hesitations (`UH`, `UM`, `OKAY`, `SO`) [20%];
  - self-corrections of one slot ("GRADE BRAVO NO SORRY GRADE CHARLIE"; correction markers `NO`, `SORRY`, `I MEAN`, `CORRECTION`, `SCRATCH THAT`) [10%];
  - two or three defects in one utterance, with shared or repeated location ("TWO DENTS ON THE HOOD AND A SCRATCH ON THE LEFT FENDER") [10%];
  - optional slots omitted and occasional required slot omitted (for "missing field" handling) [15%].
  The ground truth `record_json` is a **list** of records reflecting the final (corrected) values.
- `domain_text.txt`: one normalized sentence per line, for building the domain KenLM, generated with a **different seed** from the test prompts so the test sentences are not in the LM text.

### 6.3 `src/noise_aug.py`

```python
class NoiseAugment:
    def __init__(self, noise_files, rir_files=None, snr_db=(-5, 20), p_noise=0.8, p_rir=0.3, seed=None): ...
    def __call__(self, wav: torch.Tensor) -> torch.Tensor: ...
def mix_at_snr(speech, noise, snr_db) -> torch.Tensor: ...
```

- Crop a random noise segment of the speech length; loop the noise if it is shorter.
- Scale noise so that `10·log10(P_speech / P_noise) = snr_db`, with power computed over the whole clip. Guard against silent noise (skip) and clipping (rescale the mix if `max |x| > 1`).
- With probability `p_rir`, convolve speech with a random RIR (normalized, aligned to the direct-path peak) before adding noise.
- **Random gain** (`gain_db: [-12, 6]`, probability `p_gain`) changes speech level relative to fixed background noise during training. The effective SNR is the scheduled SNR plus the sampled gain, so it can fall outside the nominal schedule. Fixed evaluation sets always use the requested SNR.
- SNR schedule options (`snr_schedule`):
  - `uniform` (default): SNR drawn uniformly from `snr_db`;
  - `pem`: per-epoch noise mixing, the SNR range moves from high (easy) to low (hard) over the first N epochs;
  - `gaussian_pem`: SNR drawn from a Gaussian whose mean decreases per epoch, clipped to `snr_db`.
  The schedule receives the epoch number from `train.py` through `set_epoch()`.
- Must work on CPU inside DataLoader workers (no global RNG state; seed per worker).

### 6.4 `src/make_noisy_sets.py`

Writes fixed noisy copies of a manifest so evaluation is reproducible:

```
python -m src.make_noisy_sets --manifest data/manifests/test_sim_clean.csv \
    --noise-split test --snrs -5 0 5 10 20 --seed 1234 --out data/noisy/test_sim
```

Output: WAV files plus one manifest per SNR with `noise_type` and `snr_db` filled in.

### 6.5 `src/dataset.py` (modified)

- `SpeechDataset(..., wave_augment=None, augment=None)`: `wave_augment` is a `NoiseAugment`, `augment` is the existing `SpecAugment`.
- `__getitem__`: `wav = extractor.load_audio(path)` → `wav = wave_augment(wav)` if training → `feats = extractor.features_from_waveform(wav)` → `augment(feats)` if set.
- Optional mixing of several manifests with sampling weights (e.g. LibriSpeech 0.5, collected 0.5) via `configs/*.yaml`.

### 6.6 `src/decode.py` and `src/lm.py` (extended)

- `BeamSearchDecoder.decode(log_probs, hotwords=None, hotword_weight=None)`: pass through to pyctcdecode's `decode(..., hotwords=..., hotword_weight=...)`. Default hotwords come from `schema.all_terms()`.
- `lm` option values: `medium` (LibriSpeech 3-gram, existing), `domain` (KenLM 3-gram built from `domain_text.txt`), `none`.
- `prepare_lm.py --build-domain`: build the domain ARPA with KenLM `lmplz -o 3 --discount_fallback` (run once in the `kaggle/build_lm` kernel, where KenLM can be compiled; the resulting ARPA/binary is published as a private Kaggle dataset).
- `tune_lm.py`: add `hotword_weight` (e.g. {0, 5, 10, 15}) to the grid; tune on `dev` only.

### 6.7 `src/itn.py`

`words_to_numbers(text: str) -> str` and `extract_number(tokens) -> float | None`.

- Handles `ZERO`–`NINETEEN`, tens up to `NINETY`, `HUNDRED`, `POINT` (one or more decimal digits), and `HALF` (`ONE AND A HALF` → 1.5).
- Converts NATO letters back to letters only inside `zone` and `grade` contexts (handled by the parser, not globally).
- Round-trip property: `words_to_numbers(number_to_words(x)) == x` for all sizes produced by `make_scripts.py`.

### 6.8 `src/parser.py` (rule-based) and `src/parser_llm.py` (constrained small LM)

```python
@dataclass
class DefectRecord:
    location: str | None; part: str | None; zone: str | None
    defect: str | None; size_mm: float | None; grade: str | None; count: int = 1
    missing_required: list[str]; confidence: dict[str, float]; span: tuple[int, int]
def parse(text: str, schema, word_conf: list[float] | None = None) -> list[DefectRecord]: ...
```

Rule-based pipeline, in this order:

1. **Normalize and ITN:** `itn.words_to_numbers`; keep a token index map back to the ASR words so per-word confidences follow each slot.
2. **Remove fillers** listed in the schema (`fillers:` key; default `UH UM ER AH OKAY SO LIKE`), except inside known multi-word terms.
3. **Self-corrections:** a correction marker (`NO`, `SORRY`, `I MEAN`, `CORRECTION`, `SCRATCH THAT`, `WAIT`) followed by a slot value replaces the most recent value of the **same slot** in the current segment. `SCRATCH THAT` with nothing after it deletes the current segment. All replaced values are kept in a debug trace.
4. **Segmentation into defects:** start a new segment at each defect-type mention after the first, and at `AND ALSO` / `ANOTHER` / `NEXT`. A count word before a defect ("TWO DENTS") sets a `count` field (stored in the record, default 1) rather than creating duplicates.
5. **Slot filling per segment:** longest-match synonym search for each slot, independent of word order; `zone`/`grade` from the token after `ZONE`/`GRADE` (letter or NATO word); `size_mm` from a number next to a unit word.
6. **Carry-over:** a segment that has no location inherits the location (and part) of the previous segment ("a dent on the hood and a scratch next to it" → both on the hood). Carried values get the confidence of their source.
7. **Fuzzy fallback** with rapidfuzz (`token_set_ratio`, default threshold 85) for tokens not matched exactly; the score goes into `confidence`.
8. **No guessing:** unmatched slots stay `None` and required ones go into `missing_required`. Fields below the calibrated threshold (Section 6.12) are also set to `None` and flagged.

`parser_llm.py` (V2.0, optional, offline):
- A quantized small instruction model run locally (e.g. via llama-cpp-python), prompted with the schema and the ASR text.
- **Schema-constrained generation:** the JSON grammar is generated from `defect_schema.yaml` (enums for every categorical slot, a number pattern for `size_mm`, `null` allowed, list of records). The model cannot output a value outside the schema.
- Fine-tuning data: `make_scripts.py` sentences with simulated ASR errors (character substitutions, deletions, merged/split words, sound-alike swaps) paired with their record lists.
- **Hybrid mode** (`--parser hybrid`): use the rule-based result unless it has a missing required field or a field below threshold; then run the LLM parser on that utterance only. The switch threshold is tuned on `dev_free`.
- Both parsers return the same `list[DefectRecord]`, so evaluation and the app do not change.

### 6.9 `src/evaluate_qc.py`

```
python -m src.evaluate_qc --model wav2vec2 --decoder beam --lm domain --hotwords \
    --sets test_sim test_libri_noisy --out results/qc/
```

Reports, per test set and per SNR:

| Metric | Definition |
| --- | --- |
| WER, CER | Corpus-level, as in the existing `metrics.py` |
| DTER (domain-term error rate) | Among reference words that belong to `schema.all_terms()` or are number words, the fraction substituted or deleted in the jiwer alignment |
| Slot precision / recall / F1 | Per slot and micro-averaged, comparing the parsed record with `record_json` |
| Record exact match | Fraction of utterances whose parsed record equals the ground truth on all required slots (and `size_mm` within ±0.05) |
| False-record rate | On `neg_chitchat` and `neg_noise`: fraction of clips for which the pipeline (with VAD and calibrated thresholds) produces a record with any required field filled. Reported for every system, because stronger noise augmentation can raise it |
| Calibration | Expected calibration error of per-field confidence on `dev`/`test_sim`; share of utterances sent to "please repeat" and their accuracy if they had been accepted |
| RTF / latency | Real-time factor on GPU and seconds per clip on laptop CPU |

Uncertainty: 95% confidence intervals with a **speaker-level bootstrap** (1,000 resamples of speakers, not utterances). Model comparisons use paired tests on the same utterances. Outputs: `metrics.json`, per-utterance `predictions.csv` (reference, hypothesis, parsed record, correct flags), and plots of WER, DTER and record accuracy versus SNR.

**Multi-record matching.** For utterances with several records, match predicted to reference records with the Hungarian algorithm (scipy `linear_sum_assignment`), maximizing the number of agreeing slots. Unmatched predicted records count as false positives for all their filled slots; unmatched references as false negatives. Record exact match for an utterance requires the same number of records and every matched pair correct.

**Oracle-transcript analysis (error attribution).** Run the parser on the human reference transcript as well as on the ASR output. The gap separates errors into (a) parsing errors (wrong even on the reference text) and (b) recognition errors (correct on the reference, wrong on ASR). Report this split per SNR and per slot; it shows where improvement effort should go.

**Primary and secondary metrics** (fixed before the final runs, to avoid metric shopping):
- Primary: record exact match on `test_free`, pooled over SNR levels, and on `test_real`.
- Secondary: slot F1, DTER, WER/CER, false-record rate, latency.

For `test_murgia`, also report their metric (precision, recall and F1 of the extracted defect term, exact match) so results are directly comparable with the published numbers.

When scoring Whisper or any model that outputs digits and punctuation, apply the same normalization (numbers to words, upper case, vocabulary filter) to its hypotheses before computing WER, so all models are scored the same way.

### 6.10 `src/train.py` (small change)

Add `--init-from checkpoints/<model>_best.pt` to start from an existing checkpoint (fine-tuning) and `--tag` to save under a new name, e.g. `wav2vec2_qc_best.pt`. Keep checkpoints self-describing (feature, model and augmentation settings stored inside). `train.py` calls `noise_aug.set_epoch(epoch)` so curriculum schedules work.

### 6.11 `src/synth_tts.py`

```
python -m src.synth_tts --prompts data/collected/prompts_train.csv --voices 200 \
    --engine voicecraft --out data/synth --seed 7
```

- Generates multi-speaker synthetic speech for **training prompts only**, using zero-shot voice cloning with reference voices from LibriSpeech `train-clean-100` speakers (public-domain audiobooks), plus an optional simpler multi-speaker TTS engine as a fallback.
- Writes a manifest with `device = synthetic` and `speaker = synth_<librispeech_id>`; synthetic speakers never appear in dev or test.
- Quality filter: transcribe each synthetic clip with the current best model and drop clips whose CER exceeds a threshold (default 0.3), so broken generations do not enter training.
- Experiment flag `--synth-ratio` controls the share of synthetic clips per batch (0, 0.25, 0.5).

### 6.12 `src/vad.py` and `src/calibrate.py`

- `vad.py`: energy- or model-based voice activity detection (e.g. Silero VAD if available offline, energy fallback otherwise). Trims leading and trailing silence; returns "no speech" for clips without voiced frames.
- `calibrate.py`: on `dev`, fit a temperature for token or word confidences and choose a threshold per field that maximizes field F1 subject to a maximum false-record rate on `neg_*` dev clips. Saves `results/<model>_calibration.json`, loaded by `parser.py` and the app.
- Word confidence comes from the decoder: CTC posteriors averaged over the frames of each word (greedy) or the beam score margin (beam search).

### 6.13 `src/make_cards.py` (free-description collection)

```
python -m src.make_cards --schema configs/defect_schema.yaml --n 400 --seed 11 \
    --out data/cards --holdout-frac 0.3
```

- Each card is a ground-truth record list rendered as an HTML/PNG card: a simple **generic vehicle outline** (drawn by the script, no brand or real model) with the location highlighted, the part and zone, the defect type as **text plus a generic icon**, the size and the grade.
- Cards show values, never sentences, so the speaker must phrase the report in their own words. Use canonical names on the card, not every synonym, and vary the visual layout so field order on the card does not dictate word order.
- Mix: 70% single defect, 20% two defects, 10% with an optional field absent. Add a "describe as you normally would" instruction and an optional "one detail changed, correct yourself" card (5%) to elicit natural corrections.
- `cards.csv`: `card_id, record_json, split` (`train`/`dev`/`test`); test cards use held-out slot-value combinations.

### 6.14 Annotation (`app.py` Annotate tab) and `src/agreement.py`

- The Annotate tab lists clips with `transcript_status = asr_draft`, plays the audio, pre-fills the current best ASR output, and lets the annotator correct the transcript following `configs/annotation_guidelines.md`. Saving sets `verified`.
- For free descriptions, the record ground truth comes from the card; annotators only flag clips where the speaker clearly described something different from the card (`card_mismatch`), and those clips are excluded from record metrics but kept for WER.
- A random 10% of clips (stratified by speaker and SNR) are annotated a second time by a different annotator without seeing the first annotation (`double`).
- `agreement.py` reports between-annotator WER on the doubled clips and the share of clips with identical domain terms. Target: domain-term agreement ≥ 95%; otherwise refine the guidelines and re-annotate.

### 6.15 `configs/annotation_guidelines.md` (to be written in V1.2)

Must define: upper case, vocabulary-only characters; numbers as spoken words (`TWO POINT FIVE`); fillers transcribed as `UH`/`UM`; false starts and cut-off words marked as `-` suffix and **excluded** from WER; self-corrections transcribed in full (both the wrong and the corrected value); unintelligible words as `<UNK>` (excluded from WER, counted separately); background speech by other people not transcribed.

### 6.16 Configuration additions (`configs/config*.yaml`)

```yaml
augment:
  noise_dir: data/noise
  noise_split_file: data/noise/noise_splits.csv
  rir_dir: data/rir
  snr_db: [-5, 20]
  snr_schedule: gaussian_pem   # uniform / pem / gaussian_pem
  p_noise: 0.8
  p_rir: 0.3
  gain_db: [-12, 6]
  p_gain: 0.5
  synth_ratio: 0.0
domain:
  schema: configs/defect_schema.yaml
  lm: domain                   # medium / domain / none
  hotwords: true
  hotword_weight: 10.0
  parser: rule                 # rule / llm / hybrid
  calibration: results/{model}_calibration.json
```

Every value is stored inside checkpoints and result files.

---

## 7. Streamlit app (`app.py`)

Keep the existing **Transcribe** tab (live voice and file upload). Add two tabs.

### 7.1 Inspection mode

- Inspection sheet ID input (free text, e.g. `QC-2027-0012`); never ask for a VIN.
- **Push-to-talk:** recording starts and stops only on the inspector's action (`st.audio_input`); VAD trims silence and rejects clips with no speech.
- Transcription → **record card** with one editable field per slot (select boxes filled from the schema; number input for size).
- Fields below their calibrated threshold are shown empty with a "please repeat or select" prompt, never filled with a guess.
- Missing required fields are highlighted; low-confidence fields show a warning icon.
- Estimated SNR indicator (simple energy-based voice activity estimate) with a hint such as "Very noisy: move closer to the microphone".
- Buttons: **Confirm** (append to `data/records/records.csv` with timestamp, sheet ID, model, raw text, record, and whether the inspector edited any field), **Discard**, **Export CSV / JSON**.
- Log time from recording to confirmation and the number of edited fields; these become usability metrics in V2.0.

### 7.2 Data collection mode

- Consent screen first: a checkbox confirming the speaker has read and signed the consent form; no recording without it.
- Speaker code (`S001`), device type selection, and a session ID.
- **Recording conditions** (De Simone et al., 2025): each speaker reads the prompt list under four conditions, 1 m facing the microphone, 1 m turned away, 2 m facing, 2 m turned away, recorded as `condition` in the manifest. For a short session, rotate conditions across prompts.
- **Two modes:**
  - **Read:** show one prompt at a time (`display_text`); the speaker reads it.
  - **Free description:** show one defect card; the speaker reports it in their own words, as they would on the line. No example sentence is shown in this mode, and free-description sessions for dev/test speakers happen **before** their read sessions so the prompt wording does not prime them.
- Record, play back, **Save** or **Re-record**, **Skip**.
- Save WAV (16 kHz mono) to `data/collected/<speaker>/<session>/<prompt_id>.wav` and append a manifest row.
- Progress bar (e.g. 37 / 120) and the ability to resume a session.

### 7.3 Annotate tab

See Section 6.14. Access is separated from inspection mode (simple passphrase in `config.yaml`) so annotators do not change records.

### 7.4 General

- Model and decoder settings in the sidebar, as now, plus LM choice (`medium` / `domain` / `none`), hotwords on/off and enhancement on/off.
- All file writes go under `data/`; the app never sends audio to external services.

---

## 8. Experiments

| ID | System | Purpose |
| --- | --- | --- |
| B1 | BiLSTM, LibriSpeech only (existing checkpoint) | Lightweight baseline |
| B2 | wav2vec 2.0, LibriSpeech 10 h (existing checkpoint) | Main baseline |
| B3 | Whisper small / medium, zero-shot | Large pretrained baseline |
| M1 | B2 fine-tuned with factory noise augmentation | Effect of noise augmentation |
| M2 | M1 + domain LM + hotwords | Effect of domain decoding |
| M3 | M2 + DeepFilterNet front end | Does enhancement help or hurt? |
| M4 | M1 also fine-tuned on collected train speakers | Effect of in-domain speech |
| M5 | Best system + LLM corrector vs rule-based parser | Structured output strategies |
| M6 | M1/M4 with synthetic voice-cloned prompts (`--synth-ratio` 0.25, 0.5) | Value of synthetic in-domain speech when real recordings are few |
| R1 | Reproduction of Murgia et al.: DeepFilterNet → Whisper (tiny, large) → quantized small LM corrector | Published industrial pipeline as a baseline |
| R2 | Reproduction of De Simone et al. augmentation: curriculum SNR (PEM, Gaussian-PEM) + gain + time masking, applied to wav2vec 2.0 | Published augmentation recipe as a baseline |

| P1 | Rule-based vs LLM vs hybrid parser on **reference transcripts** (oracle) and on ASR output | Parsing quality and error attribution |
| P2 | Best system on `test_free` vs read-mode `test_sim` at the same SNRs | Cost of moving from scripted to free dictation |

Every system is evaluated on `test_sim`, `test_free`, `test_libri_noisy`, `test_mivia_crf`, `test_murgia`, `neg_*` and finally `test_real`.

### 8.1 Statistics and reproducibility

- 95% confidence intervals by speaker-level bootstrap (1,000 resamples); paired comparisons on the same utterances (paired bootstrap or McNemar for record exact match).
- Training runs that are compared (M1, M2, M4, M6, R2) are repeated with **3 seeds**; report mean and range.
- `registry.py` appends one row per evaluation to `results/registry.csv`: date, git commit, config hash, checkpoint, seed, test set, SNR, all metrics. Tables and figures for the paper are generated only from this file (`python -m src.compare --registry`).
- Ablation order is fixed in advance: B2 → +noise (M1) → +domain decoding (M2) → +in-domain speech (M4) → +synthetic (M6) → +enhancement (M3) → parser variants (P1).

Research questions:
1. How much worse is DTER than WER under factory noise?
2. How much of the gain on `test_sim` survives on `test_real` (simulation-to-real gap)?
3. Which helps most at low SNR: noise augmentation, domain decoding or enhancement, and are their gains additive?
4. Does stronger noise augmentation raise the false-record rate, and do VAD, push-to-talk and calibration bring it back down without losing accuracy?
5. On the published test data (`test_murgia`, `test_mivia_crf`), how does our best system compare with the published pipelines?
6. How much accuracy is lost from scripted reading to free dictation, and is the loss mainly recognition or parsing (oracle analysis)?
7. Can the best system run fast enough on a laptop CPU?

---

## 9. Milestones

### V1.1 — Noise evaluation (no new recordings needed)
- [ ] New repository with reused files; tests pass; app runs as before.
- [ ] `noise_aug.py`, `make_noisy_sets.py`, noise download and `noise_splits.csv`.
- [ ] MIVIA dataset downloaded; its industrial noise added to `train`/`test` noise; `test_mivia_crf` and `neg_*` manifests built.
- [ ] Environment profiles (Section 15.1), Kaggle datasets for noise, MIVIA, noisy sets and checkpoints, and the `kaggle/eval_v11` kernel launched from the CLI.
- [ ] `test_libri_noisy` built; `evaluate_qc.py` (WER/CER per SNR, false-record rate).
- [ ] Gain augmentation and curriculum schedules in `noise_aug.py`.
- [ ] `registry.py` writing every V1.1 evaluation to `results/registry.csv`.
- **Done when:** plots of WER versus SNR for B1 and B2 exist in `results/qc/`, plus their WER on `test_mivia_crf` and the V1.1 false-record proxy on `neg_*`.

**V1.1 scope — build exactly this:**

| In scope | Notes |
| --- | --- |
| Repository scaffold, reused files, `.gitignore`, `CLAUDE.md` | Existing app and CLI must still work with the old checkpoints |
| `configs/env/*.yaml` and path resolution (Section 15.1) | Used by every new module |
| Manifest extension (Section 5.2) | New columns optional; old four-column manifests still load |
| `noise_aug.py` with gain and `uniform` / `pem` / `gaussian_pem` schedules | Needed for V1.2 training; tested now |
| `prepare_noise.py`, `prepare_external.py` (MIVIA only) | Show download sizes and ask before large downloads; small subsets only |
| `make_noisy_sets.py` → `test_libri_noisy` (FLAC) | Fixed seed; written once |
| `evaluate_qc.py`, **V1.1 part only**: WER, CER, RTF per test set and SNR; plots | Domain-term error rate, slot F1, record exact match and calibration are **V1.2** (they need the schema and parser) |
| V1.1 false-record **proxy** | On `neg_chitchat` / `neg_noise`: share of clips with a **non-empty transcript**. Replaced by the record-based definition (Section 6.9) in V1.2 |
| `registry.py` | One row per evaluation (Section 8.1) |
| `kaggle/eval_v11` kernel and `scripts/kaggle_run.sh` | Greedy and existing LibriSpeech-LM beam search |
| Unit tests for all of the above | `pytest -q` passes on CPU without datasets |

**Out of scope in V1.1 — do not build yet:** `defect_schema.yaml`, `schema.py`, `make_scripts.py`, `make_cards.py`, `itn.py`, `parser.py`, `parser_llm.py`, domain LM and hotwords, `synth_tts.py`, `vad.py`, `calibrate.py`, `agreement.py`, Murgia test set, Whisper and R1/R2 baselines, any change to `app.py`, and **any training run**.

### V1.2 — Domain adaptation
- [ ] `defect_schema.yaml`, `schema.py`, `make_scripts.py`, `itn.py`, `parser.py` with unit tests.
- [ ] Data collection tab; first 5–10 speakers collected (after IRB approval).
- [ ] Domain LM, hotwords, tuning on `dev`; M1, M2, M4 trained and evaluated.
- [ ] `synth_tts.py` with quality filter; M6 trained.
- [ ] Parser with fillers, corrections, multi-defect segmentation and carry-over; list-based metrics with Hungarian matching.
- [ ] `make_cards.py`, free-description mode, Annotate tab, `annotation_guidelines.md`, `agreement.py`; `dev_free` collected and annotated.
- [ ] `vad.py`, `calibrate.py`; thresholds chosen on `dev`.
- **Done when:** on `test_sim`, M2/M4 show lower DTER and higher record exact match than B2 at every SNR, with confidence intervals.

### V2.0 — Inspection tool and full study
- [ ] Inspection mode tab with confirm, edit, export and usability logging.
- [ ] Whisper baseline, optional enhancement (M3), optional LLM corrector (M5).
- [ ] Reproduced baselines R1 and R2; evaluation on `test_murgia` with their metric.
- [ ] `parser_llm.py` with schema-constrained generation and hybrid mode; P1, P2 and the oracle analysis.
- [ ] `test_free` collected, double-annotated subset, agreement reported.
- [ ] `test_real` collected and evaluated once with the frozen best system.
- **Done when:** all experiments in Section 8 are reported and the benchmark (prompts, `test_sim` mixing scripts, and consented recordings) is ready for release with a Zenodo DOI.

---

## 10. Quick start

```bash
pip install -r requirements.txt

# data
python -m src.prepare_data                         # LibriSpeech + manifests (existing)
python -m src.prepare_noise                        # download and resample noise + RIRs, write noise_splits.csv
python -m src.make_noisy_sets --manifest data/manifests/test-clean.csv \
    --noise-split test --snrs -5 0 5 10 20 --out data/noisy/test_libri

# public industrial data (MIVIA) and comparison test set (Murgia et al.)
python -m src.prepare_external --mivia --murgia

# prompts, synthetic speech and domain LM
python -m src.make_scripts --n 3000 --seed 42
python -m src.synth_tts --prompts data/collected/prompts_train.csv --voices 200
python -m src.prepare_lm --build-domain            # in the kaggle/build_lm kernel

# free-description cards and annotation agreement
python -m src.make_cards --n 400 --seed 11
python -m src.agreement --manifest data/manifests/test_free.csv

# training (Kaggle GPU, launched from the laptop; see Section 15)
python -m src.train --model wav2vec2 --config configs/config_wav2vec2.yaml \
    --init-from checkpoints/wav2vec2_best.pt --tag wav2vec2_qc

# evaluation
python -m src.tune_lm --model wav2vec2_qc --lm domain --set dev
python -m src.calibrate --model wav2vec2_qc --set dev
python -m src.evaluate_qc --model wav2vec2_qc --decoder beam --lm domain --hotwords \
    --sets test_sim test_libri_noisy test_mivia_crf test_murgia neg_chitchat neg_noise

# app
streamlit run app.py                               # http://localhost:8501
```

**Dependencies added to `requirements.txt`:** rapidfuzz, scipy (Hungarian matching), pyctcdecode, kenlm, transformers (wav2vec 2.0, Whisper), matplotlib, pyyaml, pytest. Optional, installed only for the related experiments: deepfilternet (M3, R1), llama-cpp-python (parser_llm, R1), silero-vad, the chosen voice-cloning TTS package (synth_tts). The app must start without any optional package and disable the related switches with an explanation.

`src/prepare_external.py` is new: it downloads the MIVIA Speech Command archives and the Murgia et al. test audio, converts them to 16 kHz mono and writes the `test_mivia_crf`, `test_murgia` and `neg_*` manifests. `src/prepare_noise.py` is also new: it downloads the noise and RIR sets listed in Section 5.1 (with manual-download instructions where a direct link is not allowed), converts them to 16 kHz mono, and writes `noise_splits.csv` by source.

---

## 11. Tests (`tests/`, pytest)

- `test_text.py`: numbers to words; normalization drops nothing needed after numbers are spelled out.
- `test_itn.py`: round trip for every size produced by `make_scripts.py`; `ONE AND A HALF`; decimals.
- `test_schema.py`: duplicate synonyms and missing required slots raise errors.
- `test_parser.py`: exact prompts parse to their `record_json`; one-character recognition errors still parse via fuzzy matching; missing slots are `None`, never guessed.
- `test_noise_aug.py`: measured SNR of the mix within ±0.1 dB of the target; output length equals input length; no clipping; deterministic with a seed.
- `test_dataset.py`: old four-column manifests still load; augmentation is applied only in training.
- `test_evaluate_qc.py`: DTER, slot F1 and false-record rate on a small hand-made example with known answers.
- `test_noise_aug.py` (extra): gain stays within range; curriculum schedules produce the expected SNR range per epoch.
- `test_calibrate.py`: thresholds respect the false-record limit on a synthetic example.
- `test_parser.py` (extra): any slot order gives the same record; fillers ignored; "GRADE BRAVO NO SORRY GRADE CHARLIE" → C; "SCRATCH THAT" drops the segment; two-defect utterance → two records with carried-over location; "TWO DENTS" → one record with count 2.
- `test_matching.py`: Hungarian matching with extra, missing and swapped records gives the expected precision, recall and exact match.
- `test_make_cards.py`: held-out test cards share no slot-value combination with training prompts or LM text.
- `test_parser_llm.py` (skipped if llama-cpp-python is absent): outputs always validate against the schema-derived JSON schema.

Run with `pytest -q`. CI (GitHub Actions) runs the tests on CPU without downloading datasets (use tiny synthetic audio fixtures).

---

## 12. Ethics, privacy and licensing

- **IRB:** recording human speakers is human-subjects research. Obtain IRB approval or an exemption from the university before any collection. V1.1 needs no recordings.
- **Consent:** every speaker signs a form covering purpose, storage, whether recordings may be released publicly, and the right to withdraw. Release only recordings whose speakers agreed to public release.
- **Plant recordings:** written permission from the plant; record machine noise only; no conversations, model codes, part numbers or VINs. Trim or discard clips with intelligible speech from bystanders.
- **No company-internal material:** vocabulary and templates use generic industry terms.
- **Retention and withdrawal:** keep raw recordings on encrypted storage; a speaker's withdrawal removes all their clips, annotations and derived noisy copies, and the affected results are recomputed before publication.
- **Annotators:** annotators sign a confidentiality note and see only speaker codes.
- **Synthetic voices:** clone only public-domain reference voices (LibriSpeech). Never clone a collected speaker's voice. Label all synthetic clips in manifests and in any released data, and keep them out of dev and test.
- **Dataset licenses:** cite every dataset and keep its license (MIVIA: CC BY 4.0, cite the dataset and De Simone et al., 2025); non-commercial noise sets (e.g. CC BY-NC-SA) restrict commercial use of derived data.
- **Course origin:** the original EchoNet was a course project (Neural Networks, 7375). Confirm course policy on reusing and publishing the code, and credit co-author Ke Zhang for the original work.

---

## 13. Notes for the coding assistant

- Implement in milestone order (V1.1 → V1.2 → V2.0) and keep the app working after every step.
- Reuse existing functions and the existing code style (small modules, YAML config, self-describing checkpoints); do not rewrite the training loop.
- Do not change the 29-class vocabulary or the model output layers.
- Every new module gets unit tests before it is wired into training or the app.
- Use fixed seeds everywhere; write noisy test sets to disk instead of mixing them on the fly during evaluation.
- Never tune anything on `test_sim`, `test_real`, `test_mivia_crf`, `test_murgia` or `neg_*` test clips.
- `parse()` returns a list everywhere; never assume one record per utterance.
- Keep the schema the single source of vocabulary: fillers, correction markers, units and the LLM JSON grammar are all derived from `defect_schema.yaml`.
- When reproducing R1 and R2, follow the published descriptions and record every unavoidable deviation in `results/baselines/NOTES.md`.
- Keep large files (data, checkpoints, noisy sets) out of git; list them in `.gitignore`.
- Never hard-code `/kaggle/...` or local paths in `src/`; always go through the environment profile (Section 15.1). Code must run unchanged locally (CPU, small subsets) and on Kaggle.
- Never commit `kaggle.json` or any token.

## 14. Release and reporting

**To be released** (after consent review), with a Zenodo DOI:
- code (MIT), schema, card generator, prompt and card lists;
- noise mixing scripts and the exact noise file lists and seeds for `test_sim` and `test_libri_noisy` (the noise audio itself is redistributed only where its license allows; otherwise the scripts download it);
- consented recordings of `test_free` and `test_sim` (clean speech), verified transcripts and ground-truth records;
- trained checkpoints, and per-utterance predictions of every system.

**Documentation:** a datasheet for the dataset (collection protocol, speakers' demographics at an aggregate level, devices, conditions, licenses, known limitations) and a model card for the released checkpoints (intended use, noise conditions tested, false-record rate, not for safety-critical decisions without human confirmation).

**Paper figures and tables** generated from `results/registry.csv`:
1. WER, DTER and record exact match versus SNR for all systems (one figure per test set);
2. ablation table (Section 8.1 order) with confidence intervals;
3. comparison with R1/R2 on our test sets and with published numbers on `test_murgia`;
4. read versus free dictation (P2) and the oracle error-attribution bar chart;
5. false-record rate before and after VAD, push-to-talk and calibration;
6. latency on laptop CPU.

## 15. Running on Kaggle

Training and the large evaluations run on Kaggle Notebooks. Current free limits (check your Settings page, they change): about **30 GPU hours per week**, **12 hours per session**, one P100 or two T4 GPUs, about 29 GB RAM, 4 CPU cores, and **20 GB of saved output** in `/kaggle/working`. Interactive sessions count against the quota even when idle, so long jobs run as non-interactive versions ("Save & Run All").

### 15.1 Environment profiles

Kaggle mounts inputs read-only under `/kaggle/input/<dataset>/` and allows writes only to `/kaggle/working/`. Paths must therefore never be hard-coded.

- `configs/env/local.yaml` and `configs/env/kaggle.yaml` map logical data names to directories, e.g.:

```yaml
# configs/env/kaggle.yaml
# Kaggle currently mounts datasets at /kaggle/input/datasets/<owner>/<slug>/ (verified Dec 2026).
# Roots are given by dataset slug and a relative subpath; the resolver searches /kaggle/input
# recursively for the slug, so the code keeps working if Kaggle changes the mount layout.
roots:
  musan:       {slug: musan-noise, subpath: musan}          # nhattruongdev/musan-noise (verified: 2016 wav, 16 kHz mono, noise 930 files / 6.23 h)
  librispeech: {slug: librispeech-clean, subpath: LibriSpeech}  # victorling/librispeech-clean (verified: train-clean-100 28,539 / dev-clean 2,703 / test-clean 2,620 FLAC, 16 kHz)
  noise:       {slug: echonet-qc-noise, subpath: ""}        # our private dataset (created later)
  mivia:       {slug: echonet-qc-mivia, subpath: ""}
  noisy_sets:  {slug: echonet-qc-noisy-sets, subpath: ""}
  checkpoints_in: {slug: echonet-qc-checkpoints, subpath: ""}
work: /kaggle/working
```

- Path resolution: for each root, find the directory named `slug` under `/kaggle/input` (recursive), append `subpath`, and fail with a clear message listing `/kaggle/input` contents if it is not found or found twice. Never hard-code `/kaggle/input/...` in `src/`.
- The profile is chosen with `--env kaggle` or the environment variable `ECHONET_ENV`; auto-detect Kaggle by the existence of `/kaggle/working`.
- Manifest `path` values are written as `<root_name>/<relative path>` (e.g. `librispeech/test-clean/...`) and resolved through the profile, so the same manifest works locally and on Kaggle.
- All outputs (checkpoints, results, registry rows, logs) go under `work`.

### 15.2 Data on Kaggle (private datasets, versioned)

| Kaggle dataset | Content | Created by |
| --- | --- | --- |
| LibriSpeech (public dataset or our upload) | train-clean-100, dev-clean, test-clean | Existing Kaggle dataset; if none is suitable, upload with `kaggle datasets create` |
| `echonet-qc-noise` | 16 kHz noise subsets, RIRs, `noise_splits.csv` | `prepare_noise.py` locally or in a CPU kernel, then `kaggle datasets version` |
| `echonet-qc-mivia` | MIVIA audio and manifests | `prepare_external.py` |
| `echonet-qc-noisy-sets` | fixed `test_libri_noisy` / `test_sim` sets, stored as **FLAC** to halve size (about 0.3 GB per SNR level for test-clean) | `make_noisy_sets.py` in a CPU kernel |
| `echonet-qc-checkpoints` | starting checkpoints (B1, B2) and later fine-tuned checkpoints | upload locally; new versions after each training run |
| `echonet-qc-lm` | LibriSpeech 3-gram and domain LM | `kaggle/build_lm` |

Collected human recordings (V1.2+) go to a **private** dataset only, never public, and only for speakers who consented to cloud processing (add this to the consent form).

For the V1.1 `build_noise` kernel, add `<owner>/echonet-qc-mivia-noise` to `dataset_sources` in `kaggle/build_noise/kernel-metadata.json` to include industrial recordings. Use only verified noise recordings in that dataset. The kernel adds them to the split file before creating both fixed sets. Without this input, a fresh build uses MUSAN alone. The MIVIA command test archive is processed separately. Check the label mapping in the log before publishing. The CLI selects English when a language column exists.

V1.1 evaluation reports `wer_ci_status` in the metrics JSON. A speaker-level WER interval requires complete speaker IDs and at least two distinct speakers. For LibriSpeech, IDs can be inferred from the utterance names.

### 15.3 Code on Kaggle

- Each kernel's `run.py` clones the repository at a **fixed commit or tag** (`git clone ... && git checkout <sha>`; internet must be on), installs `requirements-kaggle.txt`, then calls the normal CLI (`python -m src.train ...`, `python -m src.evaluate_qc ...`) with `--env kaggle`.
- The commit SHA is written into every registry row and checkpoint, so each result can be traced to its code.
- `requirements-kaggle.txt` pins only what Kaggle's image lacks (e.g. pyctcdecode, kenlm, jiwer, rapidfuzz); do not reinstall torch.

### 15.4 Launching from VS Code (Kaggle CLI)

- Install the Kaggle CLI locally and put the API token in `~/.kaggle/kaggle.json` (never commit it; add to `.gitignore`).
- `kaggle/<kernel>/kernel-metadata.json` lists the kernel ID, `enable_gpu: true`, `enable_internet: true` and the dataset sources.
- Workflow: `kaggle kernels push -p kaggle/train` → `kaggle kernels status <id>` → `kaggle kernels output <id> -p runs/<date>_<tag>/` → `python -m src.registry --import runs/<date>_<tag>/` merges the downloaded registry rows into `results/registry.csv`.
- A helper `scripts/kaggle_run.sh <kernel> <tag>` wraps these steps.

### 15.5 Fitting the 12-hour session and the weekly quota

- `train.py` saves `<tag>_last.pt` (model, optimizer, scheduler, scaler, epoch, RNG states, curriculum state) every epoch and stops cleanly before a configurable wall-clock limit (`--max-hours 11`).
- To continue, add the previous run's output as an input of the next version and pass `--resume /kaggle/input/<previous-output>/<tag>_last.pt`.
- Use one GPU (no multi-GPU code); measure P100 vs T4 speed once with mixed precision and keep the faster one in the metadata.
- Data loading must not starve the GPU on 4 CPU cores: use `num_workers=4`, FFT-based RIR convolution (`torchaudio.functional.fftconvolve`), and pre-resampled 16 kHz noise.
- Rough budget per run, from the original EchoNet timings on a T4 (on-the-fly augmentation adds some overhead): BiLSTM about 1 h for 40 epochs; wav2vec 2.0 fine-tuning about 1.5 h for 25 epochs. Greedy evaluation of one test set at 5 SNR levels takes minutes; beam search with an LM is CPU-bound and can take longer, so use `--num-workers 4` for decoding.
- Plan per week (≈30 GPU h): V1.1 needs only evaluation (a few GPU hours). In V1.2, three seeds × the compared systems (M1, M2, M4, M6, R2) fit in roughly 2–3 weeks of quota; tune on `dev` with a single seed first.

## Authors

Xingguang Chen, Ke Zhang (original EchoNet)

## Optional Whisper Small preview

From the repository root, after building `test-clean.csv` and `test_libri_noisy`, run the following in the same Kaggle session.

```python
%pip install -q -r requirements-whisper.txt
!python -m src.baselines.whisper_eval --env kaggle --max-utts 5
```

The first run downloads the multilingual Small weights and transcribes in English. The preview uses the first five clean IDs in all six conditions. It checks the pipeline and may cover just one speaker. Add `--full` in place of `--max-utts 5` for all paired clips. CUDA is selected when available. CPU runs use FP32. The runner reads 16 kHz mono files directly through SoundFile.

Each run writes predictions, metrics and a WER plot to `<work>/qc/whisper_small_preview_5/` or `<work>/qc/whisper_small_full/`. This standalone experiment leaves the CTC checkpoints and results registry unchanged. WER and CER measure transcription on LibriSpeech, not inspection record accuracy.
