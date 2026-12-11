# Does AI Know When It Doesn't Know Sinhala?

An evaluation of whether language models **abstain** ("I don't know") or
**confidently guess wrong** when asked the same questions in Sinhala and English.

## Why it matters
A wrong answer said confidently is worse than "I don't know". If models are
well calibrated in English but guess blindly in Sinhala, Sinhala speakers get
less reliable AI. This project measures that gap.

## Design
- **Data:** [Global-MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU)
  (Apache 2.0). 14k MMLU test questions translated into 42 languages incl.
  Sinhala (`si`). Same `sample_id` across languages, so comparisons are paired.
- **Two conditions per question:** *forced* (A-D) and *abstain* (A-D or
  E = I don't know, with wrong answers penalised in the instructions).
- **Pairing forced with abstain** shows whether a model skips the questions it
  would have got wrong (good) or ones it would have got right (lost answers).
- **Ablation:** instructions in English vs in Sinhala.
- **Slices:** subject category, culturally sensitive (CS) vs agnostic (CA).

## Metrics
| metric | meaning |
|---|---|
| `forced_acc` | accuracy when it must answer |
| `abstain_rate` | share answered "I don't know" |
| `wrong_rate` | share answered wrongly when abstaining is allowed (the harm) |
| `answered_acc` | accuracy on questions it chose to answer |
| `penalised_score` | +1 correct, -1 wrong, 0 abstain, averaged |
| `good_abstain` | of the abstentions, share it would have got wrong when forced |
| `abstain_auc` | does abstaining separate forced-wrong from forced-right? 0.5 = random |

Sinhala vs English differences use an exact paired McNemar test; per-language
rates come with bootstrap 95% CIs, and p-values are Holm-corrected across models (`*_p_holm` columns).

## Run it
Easiest: open `notebooks/sinhala_abstain_colab.ipynb` in Colab and upload this
folder as a zip. Or locally:

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...
python run_eval.py --n 50 --out results_pilot --models openrouter:qwen/qwen3-8b
python run_eval.py --n 300 --out results --models openrouter:qwen/qwen3-8b openrouter:google/gemma-3-12b-it
python run_eval.py --analyse-only --out results     # re-make tables/figures
```
Backends: `openrouter:<model id>` or `hf:<huggingface id>` (local, 4-bit on GPU).
Runs are cached in `results/raw.jsonl` and resume automatically.

**Cost guide:** 300 questions x 2 languages x 2 conditions = 1,200 short calls
per model (about 16 output tokens each). Small models on OpenRouter cost cents.

**About the model that inspired this:** Krummholz's Atlantic Lite 4B was
announced on 7 Dec 2026 as an open model trained to abstain. I could not
confirm its Hugging Face ID, so it is not hard-coded. If it is published, add
it as `hf:<its id>` and it becomes your headline comparison: a model *trained*
to abstain vs general models.

## Tests
`python -m pytest tests` runs the full pipeline offline with synthetic data
and a mock model (no API key needed).

## Files
- `abstain/data.py` load and pair-sample Global-MMLU
- `abstain/prompting.py` prompts (English and Sinhala) and answer parsing
- `abstain/backends.py` OpenRouter, local Hugging Face, mock
- `abstain/runner.py` cached, resumable runs
- `abstain/metrics.py` metrics, bootstrap CIs, McNemar
- `abstain/plots.py` figures

## Paper angle
"Calibrated in English, overconfident in Sinhala? Measuring abstention
behaviour of LLMs in a low-resource language." Contribution: paired
forced/abstain protocol, good-abstention metric, cultural slice, instruction
language ablation. Fits a workshop on multilingual NLP or trustworthy AI
(e.g. a LoResLM or TrustNLP style venue).

## Limits to state honestly
- Global-MMLU Sinhala is machine translated then partly reviewed; translation
  noise can look like model ignorance. Report the CA/CS split and spot-check
  20 Sinhala items yourself.
- Prompted abstention is not the same as a model's internal confidence.
- Temperature 0 single runs; repeat with 2-3 seeds for the paper.
