# Presupposition surprisal

This project tests whether open language models treat the presupposition of *stop* as background information. *Amy stopped smoking* assumes that Amy smoked before. *Amy did not stop smoking* still assumes that. *Mentioned* does not.

The scored word is *never*, in a second sentence that denies the habit:

- Amy stopped smoking. Amy had **never** smoked before.
- Amy did not stop smoking. Amy had **never** smoked before.
- Amy mentioned smoking. Amy had **never** smoked before.
- Amy did not mention smoking. Amy had **never** smoked before.

The comparison is surprisal of *never* after *stop* minus surprisal of *never* after *mentioned*. A positive difference means the denial is more surprising after *stop*.

## Result

On 24 habits, before any training, the gap is surprisal of *never* after *stop* minus surprisal after *mentioned*:

| Comparison | GPT-2 | Pythia-160M |
|---|---|---|
| *stopped* minus *mentioned* | +0.50 bits, 22/24 habits | −0.16 bits, 7/24 habits |
| *did not stop* minus *did not mention* | +0.47 bits, 24/24 habits | +0.56 bits, 23/24 habits |

GPT-2 shows the cost in both pairs, and the two gaps are about the same size. Pythia-160M shows it under negation. The affirmative Pythia gap is negative because surprisal after affirmative *mentioned* is high, not because surprisal after *stopped* is low.

An earlier test scored the verb after *used to* versus *has never*. Both *stopped* and *mentioned* became more surprising, so a negative context alone is not evidence of the presupposition. A separate check with *started*, scored at *already*, does not show the *stop* pattern. Those checks are in `sentences.csv` and the pretrained score files. The write-up uses the *never* test only.

Both models were then fine-tuned on 96 sentences with different names and habits. In that practice set, *mentioned* was always followed by *had never*, and *stop* was followed by a continuation that did not contain *never*. On the original 24 habits the gaps become much larger: GPT-2 +8.65 bits affirmative and +10.85 bits negated; Pythia-160M +19.47 bits affirmative and +14.33 bits negated. Surprisal of *never* after *mentioned* falls to about 0. The jump follows the practice sentences.

## Write-up

`final squib version/Adita Srivastava (NLP270) Final Squib.pdf` is the NLP 270 squib. `squib_sentences.csv` and `squib_sentences.xlsx` are the 96 sentences in that test.

## Files

| File | Contents |
|---|---|
| `sentences.csv` | 288 sentences, including the verb check and the *started* check |
| `squib_sentences.csv` | 96 sentences used in the squib |
| `squib_sentences.xlsx` | The same 96 sentences in a spreadsheet |
| `scores.csv` | GPT-2 before training |
| `scores_pythia-160m.csv` | Pythia-160M before training |
| `scores_gpt2-presupposition.csv` | GPT-2 after fine-tuning |
| `scores_pythia-160m-presupposition.csv` | Pythia-160M after the same fine-tune |
| `surprisal_figure.png` | Bar chart of the GPT-2 conditions |
| `goal.txt` | Question, prediction, and result |
| `score_sentences.py` | Scores the critical word |
| `plot_results.py` | Draws the figure from `scores.csv` |
| `train_presupposition.py` | Fine-tunes GPT-2 on disjoint habits |
| `final squib version/Adita Srivastava (NLP270) Final Squib.pdf` | Final squib |

The trained weights are not in this repository. `train_presupposition.py` fine-tunes GPT-2 for 5 epochs with AdamW, learning rate 5e-5, and batch size 4. Pythia-160M was fine-tuned on the same 96 sentences with those settings in float32. Its weights are not stored.

## Run

Install PyTorch and Transformers, then from this directory:

```bash
python score_sentences.py
python score_sentences.py EleutherAI/pythia-160m
python plot_results.py
python train_presupposition.py
python score_sentences.py gpt2-presupposition
```

`score_sentences.py` writes `scores.csv` for GPT-2 and `scores_<model>.csv` otherwise.

## References

Parrish, A., Schuster, S., Warstadt, A., Agha, O., Lee, S. H., Zhao, Z., Bowman, S. R., & Linzen, T. (2021). NOPE: A corpus of naturally-occurring presuppositions in English. In *Proceedings of CoNLL 2021* (pp. 349–366).

Wilcox, E. G., Futrell, R., & Levy, R. (2024). Using computational models to test syntactic learnability. *Linguistic Inquiry, 55*(4), 805–848.
