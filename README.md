# Generative Music & Visual Analytics

A symbolic music pipeline in PyTorch: it analyzes about 199 hours of piano performances, trains a Transformer from scratch on MIDI event sequences, then composes original piano pieces and continues existing musical prompts.

`Python` `PyTorch` `MIDI` `pandas` `seaborn`

**Team project**, completed by Yuting Zhou together with teammates.

## Listen

| Output | What it is |
| --- | --- |
| [symbolic_unconditioned.mid](outputs/symbolic_unconditioned.mid) | Original piece generated from a single start token (about 64 s) |
| [symbolic_conditioned.mid](outputs/symbolic_conditioned.mid) | Continuation of the first 4 bars of a held-out test piece (about 62 s) |

Download the files and open them in any MIDI player, such as GarageBand or MuseScore.

## Visual analysis

Statistics over 1,276 performances (198.65 hours, 60 composers) from MAESTRO v3:

| Rhythm and texture | Polyphony |
| --- | --- |
| ![Note density](figures/note_density.png) | ![Maximum polyphony](figures/max_polyphony.png) |
| **Pitch** | **Dynamics** |
| ![Pitch histogram](figures/pitch_histogram.png) | ![Velocity histogram](figures/velocity_histogram.png) |

## Approach

1. **Tokenization:** REMI-style events (`BAR`, `POS`, `VEL`, `NOTE`, `DUR`) with a 202-token vocabulary. The training split is augmented by ±1 semitone.
2. **Model:** a 10.92M-parameter decoder-only Transformer (6 layers, 6 heads, `d_model` 384, 512-token context), trained from scratch for 6,000 steps.
3. **Generation:** grammar-constrained sampling keeps the event stream valid. Of 18 candidates per task, the pipeline keeps the one whose statistics best match the validation set.

## Results

Best validation perplexity: **6.59**, at step 5,500.

![Validation perplexity](figures/validation_perplexity.png)

| | Notes per second | Max polyphony | Pitch-class entropy (bits) |
| --- | --- | --- | --- |
| Transformer, original piece | 9.65 | 7 | 3.21 |
| Transformer, continuation | 9.16 | 7 | 3.43 |
| Unigram baseline | 6.00 | 6 | 3.58 |

The corpus mean is 10.38 notes per second.

## Run

1. `pip install -r requirements.txt`
2. Download the MIDI-only archive of [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) and extract it to `data/raw/maestro-v3.0.0/`.
3. Run all cells of `pipeline.ipynb` from the repository root. The saved run trained in about 12 minutes on an RTX 4060 Laptop GPU; parsing and tokenizing the data took about 15 minutes more.

The dataset and the trained checkpoint are not included.

## Data credit

MAESTRO dataset: Hawthorne et al., "Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset," ICLR 2019. The dataset has its own license; see the MAESTRO page.
