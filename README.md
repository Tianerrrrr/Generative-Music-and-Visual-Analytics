# Generative Music & Visual Analytics

An end-to-end symbolic music pipeline in PyTorch. It analyzes and visualizes nearly 200 hours of expert piano performances, trains a Transformer from scratch on MIDI event sequences, composes original piano pieces, and continues existing musical prompts.

**Team project**, completed by Yuting Zhou together with teammates.

`Python` `PyTorch` `MIDI` `Transformer` `pandas` `matplotlib` `seaborn`

**[▶ Watch the project video](https://youtu.be/8IduLtqsTI0)** (about 20 minutes: data analysis, modeling and evaluation) · [Listen to the outputs](#listen) · [Notebook](pipeline.ipynb)

[![Project video](https://img.youtube.com/vi/8IduLtqsTI0/hqdefault.jpg)](https://youtu.be/8IduLtqsTI0)

## How we worked

- **Learning by building:** we built every step ourselves, from raw MIDI files to finished pieces, and weighed the options for the main decisions (see [Design choices](#3-model-and-training)).
- **Data before modeling:** the corpus analysis set our later decisions, such as the pitch range and the target note density.
- **Test, then adjust:** wider pitch shifts made validation perplexity worse, so we kept ±1 semitone.
- **Finishing the job:** the project ends with playable pieces, an evaluation against a baseline, and a 20-minute video that explains the whole process.

## Highlights

- **Visual analytics at corpus scale:** parsed and cleaned 1,276 MAESTRO v3 performances (198.65 hours, 60 composers, about 7 million notes) and visualized rhythm, pitch, dynamics and polyphony across the whole corpus.
- **From MIDI to sequences:** REMI-style tokenization turns each piece into a stream of 202 event types; ±1 semitone pitch augmentation triples the training data.
- **Transformer trained from scratch:** a 10.92M-parameter decoder-only Transformer reaches a validation perplexity of **6.59**, with train and validation loss staying close.
- **Two generation tasks with one model:** it composes an original 32-bar piece from a single start token and continues a 4-bar prompt from an unseen test performance for 28 more bars.
- **Evaluation beyond loss:** generated pieces are compared with the real corpus and a unigram baseline on note density, polyphony, pitch range and pitch-class entropy, plus prompt-to-continuation coherence metrics.

## Listen

| Output | What it is |
| --- | --- |
| [symbolic_unconditioned.mid](outputs/symbolic_unconditioned.mid) | **Original composition:** 33 bars, about 64 s, generated from a single start token |
| [symbolic_conditioned.mid](outputs/symbolic_conditioned.mid) | **Continuation:** the first 4 bars of a held-out test performance, followed by 28 generated bars (about 62 s) |

Download either file and open it in any MIDI player, such as GarageBand or MuseScore.

## Pipeline

```
MAESTRO v3 MIDI  ->  parse & clean  ->  visual analysis  ->  REMI tokens  ->  Transformer  ->  constrained sampling  ->  evaluation
   1,276 files       1,276 kept        7 figures           74M tokens       10.92M params      18 candidates/task      vs. corpus & baseline
```

Everything runs in one notebook, [`pipeline.ipynb`](pipeline.ipynb), from raw data to the final MIDI files.

## 1. Visual analysis of the corpus

The dataset is MAESTRO v3: concert performances by expert pianists, recorded on Yamaha Disklavier pianos so every key press keeps its exact timing and velocity. Every file is parsed with `miditoolkit`; pieces that are unreadable or have fewer than 50 notes are dropped.

| Split | Files | Hours | Mean notes per file |
| --- | --- | --- | --- |
| Train | 962 | 159.24 | 5,883 |
| Validation | 137 | 19.43 | 4,667 |
| Test | 177 | 19.98 | 4,189 |

| Rhythm: note density | Polyphony |
| --- | --- |
| ![Note density](figures/note_density.png) | ![Maximum polyphony](figures/max_polyphony.png) |
| Notes per second cluster around a median of **9.88**. This median later becomes the target density for choosing generated samples. | Most pieces reach about **8 simultaneous notes**, so the model has to handle chords and melody together, not a single line. |
| **Pitch** | **Dynamics** |
| ![Pitch histogram](figures/pitch_histogram.png) | ![Velocity histogram](figures/velocity_histogram.png) |
| Playing concentrates in the middle of the keyboard (about MIDI 40–90), which sets the model's pitch range of 21–108. | Velocities span a wide dynamic range, so velocity is kept as 32 bins to preserve expressive loud and soft playing. |
| **Tonality** | **Length** |
| ![Pitch-class histogram](figures/pitch_class_histogram.png) | ![Piece duration](figures/piece_duration.png) |
| The 12 pitch classes are used unevenly, as expected in tonal music, so a good generated piece should not be flat or random. | Pieces last several minutes (median 7.2 min), far longer than any training window. |

![REMI token length per song](figures/token_length.png)

After tokenization, the median piece is 17,689 tokens long, and every piece is longer than the 512-token context window. The model is therefore trained on fixed 512-token windows sampled from the full token stream.

## 2. Tokenization

Each piece becomes a 1-D stream of REMI-style events on a 16-step-per-bar grid (4/4 assumed):

```
BAR  POS_0 VEL_18 NOTE_60 DUR_4  POS_0 VEL_16 NOTE_64 DUR_4  POS_4 ...  BAR ...
```

- Every note is 4 tokens (`POS -> VEL -> NOTE -> DUR`), and every bar starts with `BAR`.
- The vocabulary has 202 tokens: 16 positions, 32 velocity bins, 88 pitches and 64 duration bins, plus `BAR` and `PAD`.
- The training split is transposed by -1, 0 and +1 semitone (68.8M tokens). Validation and test are not augmented, so the reported metrics stay honest. Wider shifts such as ±3 made validation perplexity worse.

## 3. Model and training

**Design choices.** Both tasks are next-token prediction over the same event stream, so one autoregressive model serves both.

| Decision | Options considered | Choice and reason |
| --- | --- | --- |
| Music representation | Piano roll vs. event tokens | **REMI events:** a 202-token vocabulary instead of very long, memory-heavy piano-roll sequences, and illegal token orders can be blocked at generation time. The cost is assuming 4/4. |
| Sequence model | n-gram / Markov, LSTM, Transformer | **Causal Transformer:** n-grams forget structure after a few events and LSTMs struggle with long context, while a 512-token window covers roughly a phrase of dense piano. Overfitting risk is managed with dropout, weight decay, augmentation and best-validation checkpointing. |


| Setting | Value |
| --- | --- |
| Architecture | Decoder-only causal Transformer: token and learned position embeddings, causal attention mask, pre-LayerNorm, GELU, dropout 0.1, output layer tied to the input embedding |
| Size | 6 layers, 6 heads, `d_model` 384, feed-forward 1,536, 10.92M parameters |
| Context and batch | 512-token windows, batch size 24 |
| Optimizer | AdamW, weight decay 0.05, gradient clipping 1.0, mixed precision |
| Learning rate | 250-step warmup to 4e-4, cosine decay to 3e-5 |
| Schedule | 6,000 steps (about 12 minutes on an RTX 4060 Laptop GPU), seed 253 |
| Checkpoint | The step with the lowest validation loss (step 5,500) |

| Loss | Validation perplexity |
| --- | --- |
| ![Training loss](figures/training_loss.png) | ![Validation perplexity](figures/validation_perplexity.png) |

Best validation loss is **1.886**, a perplexity of **6.59**. Train and validation loss stay close throughout, so the model generalizes instead of memorizing pieces.

## 4. Generation

- **Grammar-constrained decoding:** at each step only valid next events are allowed (for example, `NOTE` must follow `VEL`), so every output is a valid MIDI file. Each bar is kept between 3 and 22 notes.
- **Sampling:** temperature, top-k = 24 and top-p, with a repetition penalty of 1.15 so the model does not get stuck on one pitch.
- **Candidate selection:** for each task, 18 candidates are sampled over temperatures 0.8–1.1 and top-p 0.92 / 0.96. The pipeline keeps the one closest to the corpus in note density, mean pitch, polyphony, pitch range and pitch-class entropy.
- **Task 1, original composition:** starts from a single `BAR` token and generates 32 bars.
- **Task 2, continuation:** starts from the first 4 bars of an unseen test performance and generates 28 more bars.

## 5. Evaluation

The baseline is a unigram sampler that draws each `POS`, `VEL`, `NOTE` and `DUR` independently from the training data. It uses the same vocabulary and decoder, so any gap shows what the Transformer learned about how events fit together.

| | Notes | Notes per second | Pitch range | Max polyphony | Pitch-class entropy (bits) |
| --- | --- | --- | --- | --- | --- |
| Corpus median | | 9.88 | | 8 | |
| Transformer, original | 613 | 9.65 | 44–87 | 7 | 3.21 |
| Transformer, continuation | 567 | 9.16 | 33–90 | 7 | 3.43 |
| Unigram baseline | 384 | 6.00 | 26–98 | 6 | 3.58 |

| Note density vs. corpus median | Pitch-class entropy |
| --- | --- |
| ![Generated note density](figures/generated_note_density.png) | ![Generated pitch-class entropy](figures/generated_pitch_class_entropy.png) |

Both Transformer outputs sit close to the corpus density, while the baseline is much sparser. Part of that gap is by design: the baseline always places 12 notes per bar, and the Transformer outputs were picked from 18 candidates partly for matching the corpus density. When played back, the baseline sounds sparse and disjointed. Its slightly higher entropy reflects randomness rather than richer harmony.

**Continuation coherence (Task 2):** the conditioned output is split at the end of the 4-bar prompt.

| Metric | Value | What it means |
| --- | --- | --- |
| First-note jump at the seam | 10 semitones | Stays within an octave |
| Mean-pitch jump between the bars around the seam | 2.45 semitones | Smooth register transition |
| Pitch-class overlap (Jaccard) | 0.667 | Mostly the same set of notes as the prompt |
| Pitch-class distribution similarity (cosine) | 0.517 | Related, but not identical, tonal profile |
| Density ratio, continuation / prompt | 0.674 | Continuation is sparser than the busy prompt (8.8 vs. 13.05 notes/s) |

Listening is the final check on musical quality, since these metrics catch failures but cannot measure taste.

## Limitations

- Next-token loss does not directly optimize how good the music sounds.
- The simplified REMI tokenizer assumes 4/4 bars and a fixed grid.
- MAESTRO MIDI is stored at 120 BPM, so tempo is not really modeled.
- The 512-token context covers only a few bars, which limits long-range structure.

## Related work

- **Performance RNN** (Simon & Oore, 2017): LSTM-based expressive MIDI generation.
- **Music Transformer** (Huang et al., 2019): self-attention for long-range musical structure.
- **Pop Music Transformer / REMI** (Huang & Yang, 2020): the bar/position/note event representation adapted here.

This project follows the same idea, music generation as sequence modeling, with a smaller model, a simplified tokenizer and a shorter context.

## Repository structure

| Path | What it is |
| --- | --- |
| `pipeline.ipynb` | The full pipeline with saved outputs: data analysis, tokenization, training, generation and evaluation |
| `outputs/` | The two generated MIDI files |
| `figures/` | Figures exported from the notebook |
| `requirements.txt` | Python dependencies |

## Run

1. `pip install -r requirements.txt` (install a CUDA build of PyTorch for GPU training)
2. Download the MIDI-only archive of [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) and extract it to `data/raw/maestro-v3.0.0/`.
3. Run all cells of `pipeline.ipynb` from the repository root. Parsing and tokenizing take about 15 minutes; training takes about 12 minutes on an RTX 4060 Laptop GPU.

The dataset and the trained checkpoint are not included in this repository.

## Data credit

Curtis Hawthorne et al., "Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset," ICLR 2019. MAESTRO is distributed under its own license; see the dataset page.
