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

- There are only two raters, and their exact scores often differ. They used the scale differently, especially for tone.
- Each model gave one translation per phrase, and the dataset does not record the model versions.
- The phrases cover tourism only, so the results may not carry over to other topics.

**Stack:** Python, pandas, sacreBLEU, BERTScore, COMET, PyTorch
