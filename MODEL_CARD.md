# Model card: complaint-extraction student (Qwen2.5-0.5B + LoRA)

## Summary

| | |
|---|---|
| Task | Extract six fields as JSON from a US consumer financial complaint narrative |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` (0.5B parameters) |
| Method | LoRA (rank 16, all attention and MLP projections), loss on the JSON only; merged for serving |
| Teacher | `qwen2.5-coder:7b` (Ollama, prompt v2, temperature 0), labels re-mapped through `label/schema.py` |
| Training data | 1,250 CFPB complaints received Jul–Dec 2025 (original 500 sorted by `complaint_id` + 750 new rows, 75 per product group); product from the CFPB. `requested_resolution` targets were distilled from deterministic explicit-request rules (`eval/rules.py`) |
| Training cost | ~13–40 min on Apple Silicon MPS (bf16, no gradient checkpointing), 1 epoch, seed 0 (shared laptop; measured 12.4 min when idle) |
| Size / speed | ~1.0 GB merged bf16 safetensors (published copy; the original float32 merge is ~2.0 GB and gives identical answers on 40 excerpts); ~1.0 s per complaint at batch size 1 on MPS (service runs it on CPU in Docker; expect several seconds per complaint) |
| Status | **Assistive extractor.** Better than the original pilot, but still not accurate enough to make decisions without human review |

## Intended use

Routing and summarising consumer complaints: which product, what went wrong, against which
company, how much money, whether the company was contacted first, and what the person asks for.
Output is always either a schema-valid JSON object or null (the service never returns a
half-valid object). Every field should be treated as a suggestion for a human reviewer, not a
decision about a consumer.

Not intended for: credit, eligibility or legal decisions about individuals; text that is not a
US consumer financial complaint; languages other than English.

## Output fields

| Field | Values |
|---|---|
| `product_group` | 10 groups, defined as the product the consumer would file under with the CFPB |
| `issue` | 13 categories with a precedence order (`label/schema.py`, prompt v2) |
| `company` | name as written in the text, or null when redacted |
| `amount_in_dispute` | number copied from the text, or null |
| `contacted_company_first` | true / false / null |
| `requested_resolution` | refund, deletion, correction, stop_contact, other, or null |

## Evaluation

Gold set: 200 complaints from Jul–Dec 2025, 20 per product group. 199 were labelled blind by
Claude (Opus 5.5) from the text alone, following written field definitions (prompt v2), and one
by hand. It is a second-model reference, not human ground truth. Product is scored against the
CFPB's own product.

| Model | Valid | Product | Issue | Company | Amount has / none | Contacted | Resolution |
|---|---|---|---|---|---|---|---|
| keyword rules | 100% | 52.0% | 34.0% | 53.0% | 77.6% / 88.7% | 58.0% | **61.5%** |
| Qwen2.5-0.5B + LoRA, original 500 labels | 99.5% | 48.2% | 36.7% | 68.8% | 75.9% / 92.2% | 74.4% | 37.2% |
| **this model (1,250 balanced labels, rule-distilled resolution)** | **100%** | **60.5%** | **53.0%** | **79.0%** | 77.6% / **95.8%** | **76.0%** | 60.0% |
| teacher: qwen2.5-coder:7b (prompt v2) | 100% | — | 61.0% | **85.5%** | **81.0%** / 93.7% | **88.0%** | 44.5% |
| teacher: Qwen2.5-7B-Instruct 4-bit, focused resolution prompt | — | — | — | — | — | — | 63.5% |

Macro-F1 on the gold set for this model: issue 0.404, requested_resolution 0.349,
contacted_company_first 0.433, product 0.596.

What changed versus the original 500-example student:
- The original 500 teacher labels were accidentally the first 500 rows sorted by `complaint_id`,
  heavily skewed toward credit reporting and away from mortgages/vehicle loans and several
  issue classes. The 750 extra rows (75 per product group) removed most of that skew and
  nearly doubled `issue` accuracy (36.7% → 53.0%).
- The 7B teacher over-predicted non-null resolutions (only 9% null vs 42% in gold), which kept
  resolution stuck at 37%. Relabelling resolution with deterministic explicit-request rules
  raised it to 60.0%, matching the rule baseline on accuracy. Rare resolution classes
  (`other`, `correction`, `stop_contact`) still have low recall because the rule labels almost
  never use them.

## Known weaknesses

- **Issue is still weak.** 53.0% accuracy / 0.404 macro-F1 on 13 classes. Fine for triage,
  not for automated routing without review.
- **Resolution is rule-distilled.** The model matches the deterministic rule baseline on
  accuracy (60.0% vs 61.5%) and has low macro-F1 (0.349) because it rarely predicts the rare
  classes. A stronger resolution teacher (Qwen2.5-7B-Instruct with a focused prompt scored
  63.5% on gold) could improve this, but relabelling all 1,250 rows is slow on this hardware.
- **Same-period evaluation.** Training and gold rows both come from Jul–Dec 2025, so the gold
  scores do not include the time gap the project's design asks for.
- **Redaction.** The CFPB removes names, dates and, since 2024, years. Many amounts and company
  names are redacted, so null is often the correct answer for those fields.
- **Truncation.** Complaints are cut at 600 words (about 5% of rows), and complaints are getting
  longer (2026 median 164–223 words vs 108 in 2023–mid 2025).
- **Distribution shift.** In 2026 credit reporting falls from 75% to 0–2% of complaints; the
  model was trained on a balanced mix and the monitor flags the shift every month.
- **int8 quantisation** has not been validated for this model; serve bf16/fp32.

## Data

CFPB Consumer Complaint Database (public, US government), via a Hugging Face mirror. The CFPB
redacts personal information before publication. Complaints are consumers' own accounts and are
not verified by the CFPB.

## How to improve it

1. Relabel resolution (and optionally issue) on the 1,250 train rows with a stronger teacher
   prompt (e.g. Qwen2.5-7B-Instruct focused prompt, 63.5% resolution accuracy on gold, or a
   larger hosted/GPU model) and retrain the student.
2. Train a 1.5B–3B student on the 20k train set on a GPU (`train/train_lora.py --model ...`).
3. Quantise with a dedicated runtime (GGUF Q8/Q4) and check validity before serving.
4. Have a person spot-check the gold set.
