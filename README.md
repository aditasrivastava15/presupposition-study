# Presupposition of stop in affirmative and negated sentences

*Amy stopped smoking* presupposes that Amy smoked before. *Amy did not stop smoking* still presupposes that. *Amy mentioned smoking* and *Amy did not mention smoking* do not. This project tests whether pretrained GPT-2 and Pythia-160M are sensitive to that presupposition in both sentence types.

The test is next-word surprisal at *never*, in a second sentence that denies the habit:

- Amy stopped smoking. Amy had **never** smoked before.
- Amy did not stop smoking. Amy had **never** smoked before.
- Amy mentioned smoking. Amy had **never** smoked before.
- Amy did not mention smoking. Amy had **never** smoked before.

The gap is surprisal of *never* after *stop* minus surprisal after *mentioned*. The prediction is a positive mean gap, with a 95% confidence interval that excludes zero, in the affirmative pair and in the negated pair.

## Materials and measure

There are 24 habits, each in four conditions: *stop* or *mentioned*, and affirmative or negated. That is 96 passages. Within an item, the name, the habit, and the whole second sentence stay the same. Only the verb and the polarity change. The scored word is *never*.

The models are `gpt2` (124M) and `EleutherAI/pythia-160m` (160M), run without training for the main result. For *Amy did not stop smoking. Amy had never smoked before.*, the model receives the prefix *Amy did not stop smoking. Amy had* and assigns a probability to *never*. Surprisal is −log₂ of that probability. Each gap is averaged across the 24 items, with a 95% confidence interval from the *t* distribution with 23 degrees of freedom.

## Result

| Comparison | GPT-2 | Pythia-160M |
|---|---|---|
| *stopped* minus *mentioned* | +0.50 bits, 95% CI [+0.36, +0.65], 22/24 | −0.16 bits, 95% CI [−0.35, +0.03], 7/24 |
| *did not stop* minus *did not mention* | +0.47 bits, 95% CI [+0.34, +0.60], 24/24 | +0.56 bits, 95% CI [+0.44, +0.69], 23/24 |

GPT-2 supports the prediction in both pairs. The affirmative gap and the negated gap are about the same size. Pythia-160M supports it under negation. The affirmative Pythia gap is not reliable: surprisal after *stopped* is 4.98 bits, close to GPT-2’s 4.89 bits, while surprisal after affirmative *mentioned* is 5.14 bits.

Both models were then fine-tuned on 96 sentences with different names and habits. In that practice set, *mentioned* was always followed by *had never*, and *stop* was followed by a continuation that did not contain *never*. On the original 24 habits the gaps become much larger: GPT-2 +8.65 bits affirmative and +10.85 bits negated; Pythia-160M +19.47 bits affirmative and +14.33 bits negated. Surprisal of *never* after *mentioned* falls to about 0. The jump follows the practice sentences.

## Write-up

`final squib version/Adita Srivastava (NLP270) Final Squib.pdf` is the NLP 270 squib. `squib_sentences.csv` and `squib_sentences.xlsx` are the 96 sentences in that test.

## Files

| File | Contents |
|---|---|
| `sentences.csv` | 288 sentences, including the earlier verb check and the *started* check |
| `squib_sentences.csv` | 96 sentences used in the squib |
| `squib_sentences.xlsx` | The same 96 sentences in a spreadsheet |
| `scores.csv` | GPT-2 before training |
| `scores_pythia-160m.csv` | Pythia-160M before training |
| `scores_gpt2-presupposition.csv` | GPT-2 after fine-tuning |
| `scores_pythia-160m-presupposition.csv` | Pythia-160M after the same fine-tune |
| `surprisal_figure.png` | Bar chart of the GPT-2 conditions |
| `goal.txt` | Earlier statement of the question and the negated result |
| `score_sentences.py` | Scores the critical word |
| `plot_results.py` | Draws the figure from `scores.csv` |
| `train_presupposition.py` | Fine-tunes GPT-2 on disjoint habits |
| `final squib version/Adita Srivastava (NLP270) Final Squib.pdf` | Final squib |

The trained weights are not in this repository. `train_presupposition.py` fine-tunes GPT-2 for 5 epochs with AdamW, learning rate 5e-5, and batch size 4. Pythia-160M was fine-tuned on the same 96 sentences with those settings in float32. Its weights are not stored.

`sentences.csv` also contains two checks that are not in the squib. One scored the verb after *used to* versus *has never*. The other replaced *stop* with *started* and scored *already*.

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

Biderman, S., Schoelkopf, H., Anthony, Q. G., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). Pythia: A suite for analyzing large language models across training and scaling. In *Proceedings of the 40th International Conference on Machine Learning* (pp. 2397–2430). PMLR.

Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. In *Proceedings of the Second Meeting of the North American Chapter of the Association for Computational Linguistics* (pp. 159–166). Association for Computational Linguistics.

Jeretic, P., Warstadt, A., Bhooshan, S., & Williams, A. (2020). Are natural language inference models IMPPRESsive? Learning IMPlicature and PRESupposition. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics* (pp. 8690–8705). Association for Computational Linguistics.

Jiang, N., & de Marneffe, M.-C. (2019). Evaluating BERT for natural language inference: A case study on the CommitmentBank. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing* (pp. 6093–6098). Association for Computational Linguistics.

Karttunen, L. (1973). Presuppositions of compound sentences. *Linguistic Inquiry, 4*(2), 169–193.

Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition, 106*(3), 1126–1177.

Parrish, A., Schuster, S., Warstadt, A., Agha, O., Lee, S. H., Zhao, Z., Bowman, S. R., & Linzen, T. (2021). NOPE: A corpus of naturally-occurring presuppositions in English. In *Proceedings of the 25th Conference on Computational Natural Language Learning* (pp. 349–366). Association for Computational Linguistics.

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners. *OpenAI Blog, 1*(8), 9.

Stalnaker, R. (1974). Pragmatic presuppositions. In M. K. Munitz & P. K. Unger (Eds.), *Semantics and philosophy* (pp. 197–213). New York University Press.

Wilcox, E. G., Futrell, R., & Levy, R. (2024). Using computational models to test syntactic learnability. *Linguistic Inquiry, 55*(4), 805–848.
