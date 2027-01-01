---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
base_model_relation: finetune
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- information-extraction
- json
- consumer-complaints
- lora
---

# Resolvly complaint extractor (0.5B)

Reads a US consumer financial complaint and returns six fields as JSON: `product_group`, `issue`,
`company`, `amount_in_dispute`, `contacted_company_first` and `requested_resolution`.

It is an **assistive** model. It is wrong often enough that a person should check every answer.

## Use it

The easiest way is the [Resolvly app](https://github.com/bhzcode1/resolvly), which downloads this
model, checks it and runs it on your own computer. The app adds the exact prompt the model was trained
on, schema validation and a web page. The prompt is in
[`train/sft_data.py`](https://github.com/bhzcode1/resolvly/blob/main/train/sft_data.py); other prompts
will give worse results. Use greedy decoding (`do_sample=False`).

## Training

- **Base model:** [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0).
- **Method:** LoRA, rank 16, one epoch, merged into the base weights.
- **Data:** 1,250 complaints from the public CFPB Consumer Complaint Database (July to December 2025),
  with personal details already redacted by the CFPB.
- **Labels:** product from the CFPB; `requested_resolution` from keyword rules; the other fields from
  `qwen2.5-coder:7b` (Apache-2.0).

## Accuracy

Measured on 200 complaints from the same period. 199 of the reference answers were written by another
AI model (Claude), not by people, so treat these as estimates. Scores were
measured with float32 weights; these bf16 weights gave identical answers on 40 complaint excerpts.

| Field | Accuracy |
|---|---|
| Valid JSON | 100% |
| Product group | 60.5% |
| Issue (13 classes) | 53.0% |
| Company | 79.0% |
| Amount, when there is one / when there is none | 77.6% / 95.8% |
| Contacted company first | 76.0% |
| Requested resolution | 60.0% (simple keyword rules score 61.5%) |

## Limits

- Not for credit, eligibility or legal decisions about people.
- English complaints about US financial products only. Text after 600 words is ignored.
- Rare resolution types (`correction`, `stop_contact`, `other`) are often missed.
- Complaint topics shifted strongly in 2026, and accuracy on newer complaints may be lower.

## Changes from the base model and licence

The weights of Qwen2.5-0.5B-Instruct (Copyright 2024 Alibaba Cloud) were modified by fine-tuning, as
described above, and saved as bf16 instead of float32. Both the base model and this model are released under the
Apache License 2.0; see `LICENSE`. This project is not affiliated with Alibaba Cloud or the CFPB.
