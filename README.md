# Mongolian–English Translation with LLMs

How well do Claude and ChatGPT translate everyday Mongolian into English, and do automatic scores agree with human judgment?

This project compares the two models on **204 tourism phrases**, from booking questions to etiquette and safety. Two people rated every translation, and four automatic metrics scored the same outputs. I created the dataset for a CS230 deep learning project.

## Key findings

- **ChatGPT reads more fluently.** It scored 0.30 points higher for fluency on a five-point scale, and both raters agreed on the direction.
- **Accuracy is about even.** Differences in adequacy, faithfulness and tone were small, and their intervals include zero.
- **Automatic metrics don't separate the models.** The intervals for BLEU, chrF++, BERTScore and COMET all include zero.
- **Automatic metrics are a weak guide to human ratings.** Where the two translations differed, no metric had more than a 0.19 rank correlation with any human rating.

![Human ratings of translation quality for Claude and ChatGPT](figures/02_human_ratings.png)

| Measure | Claude | ChatGPT | Difference (95% interval) |
| --- | --- | --- | --- |
| Fluency (1–5) | 3.89 | 4.19 | +0.30 (+0.22 to +0.38) |
| Adequacy (1–5) | 4.41 | 4.41 | +0.01 (−0.06 to +0.08) |
| Faithfulness (1–5) | 4.21 | 4.15 | −0.05 (−0.12 to +0.02) |
| Tone match (1–5) | 3.32 | 3.35 | +0.03 (−0.02 to +0.07) |
| BLEU | 34.33 | 35.67 | +1.34 (−2.80 to +5.04) |
| chrF++ | 57.48 | 57.21 | −0.26 (−2.57 to +2.13) |
| BERTScore F1 | 0.9568 | 0.9548 | −0.0020 (−0.0048 to +0.0009) |
| COMET | 0.8836 | 0.8819 | −0.0017 (−0.0086 to +0.0052) |

The raters also gave an overall score, which favored Claude by 0.54 points. Treat it with caution: one rater gave different overall scores to 44 pairs of identical translations.

## Example

| | Text |
| --- | --- |
| Mongolian | Аялахад танд чухал зүйлс юу юу байж болохыг мэдмээр байна. |
| Reference | I'd love to learn more about your travel preferences. |
| Claude and ChatGPT | I'd like to know what matters to you when you travel. |

Both models gave the same translation here, as they did for 61 of the 204 phrases.

## Where the raters disagreed

The two raters, labeled O and U in the data, often gave the same translation different scores. This table covers both models together, about 408 ratings per rater for each measure.

| Measure | O average | U average | Same score | Within one point |
| --- | --- | --- | --- | --- |
| Fluency | 4.02 | 4.06 | 51% | 94% |
| Tone match | 3.04 | 3.63 | 42% | 92% |
| Adequacy | 3.98 | 4.85 | 25% | 84% |
| Faithfulness | 3.54 | 4.83 | 18% | 59% |
| Overall | 3.38 | 4.56 | 18% | 60% |

- **They used the scale differently.** U gave a 5 for faithfulness 88% of the time, while O did so 15% of the time. For tone, O gave a 3 to 95% of translations.
- **Fluency was the most consistent measure.** Both raters had nearly the same average, and both preferred ChatGPT.
- **Agreement beyond chance was low.** Linear-weighted kappa was 0.24 for Claude's fluency, and 0.06 or lower for everything else.
- **They rarely preferred opposite models.** This happened on 2 to 11 of the 204 phrases, depending on the measure. More often, one rater saw a difference and the other scored a tie.

![Distribution of scores from each rater, by measure and model](figures/04_rater_distributions.png)

Three of the widest gaps:

| Mongolian | Reference | Translation | Measure | O | U |
| --- | --- | --- | --- | --- | --- |
| Монголчууд байгаль дэлхийгээ хайрладаг. | Mongolians love nature. | Mongolians cherish the natural world. (ChatGPT) | Adequacy | 1 | 5 |
| Зам ямар байхаас шалтгаална. | It depends on traffic. | It depends on the road conditions. (ChatGPT) | Adequacy | 1 | 5 |
| Нэг талын тийз | One way ticket | One-way ticket (ChatGPT) | Overall | 1 | 5 |

In the last example, Claude's translation was identical, and O gave it a 5.

**What this means for the results:** comparing the two models within each rater's own scores is safer than reading the averages as absolute quality. The overall score is the least reliable. O favored Claude by 0.90 points and U by 0.18, and O scored 44 of the 61 identical pairs differently. A future round would benefit from a shared scoring guide with examples, practice ratings and a third rater to settle large gaps.

## Running it

You need Python 3.11.

```sh
git clone https://github.com/NA-Git/Mongolian_LLM.git
cd Mongolian_LLM
pip install -r requirements.txt
python run_analysis.py
```

This recalculates the scores and intervals, then rebuilds the charts and PDF chartbook. It uses saved BERTScore and COMET results, so there are no models to download.

To recalculate those two as well:

```sh
pip install -r requirements-neural.txt
python run_analysis.py --refresh-neural
```

The first run downloads several gigabytes of model weights. It works on a CPU or an NVIDIA GPU, and results can vary slightly between machines.

## Files

| Path | Contents |
| --- | --- |
| `Mongolian_Translation.csv` | The dataset: source, references, both translations and all ratings |
| `run_analysis.py` | Runs the full analysis |
| `translation_metrics.py` | BLEU, chrF++, human ratings, agreement and bootstrap intervals |
| `semantic_scores.py`, `Mongolian_BERTScore_COMET.ipynb` | BERTScore and COMET, as a script and a notebook |
| `figure_data.py`, `export_diagnostics.py`, `plot_metrics.py` | Combine the scores, export tables and draw the charts |
| `results/` | Saved scores and tables |
| `figures/`, `reports/` | Eight charts and the [PDF chartbook](reports/Mongolian_Translation_Metrics.pdf) |
| `build_evaluation_report.py`, `build_metric_summary.py` | Optional scripts that write Word reports to `reports/` |

## Method notes

- `Proper_Translation` is the main reference. `English` is a second phrasing, used to test how much the reference wording matters. Switching to it reverses the BLEU ranking.
- Differences are ChatGPT minus Claude. Intervals use 5,000 paired resamples with a fixed seed.
- BERTScore uses RoBERTa-large, layer 17. COMET uses `Unbabel/wmt22-comet-da`.
- Some rating columns are spelled `GhatGPT` in the dataset. The code handles this.

## Limits

- There are only two raters, and they [often disagreed](#where-the-raters-disagreed), most of all on faithfulness and the overall score.
- Each model gave one translation per phrase, and the dataset does not record the model versions.
- The phrases cover tourism only, so the results may not carry over to other topics.

**Stack:** Python, pandas, sacreBLEU, BERTScore, COMET, PyTorch
