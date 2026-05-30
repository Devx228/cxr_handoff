# Engineering Handoff Report — Automated Structured Chest X-Ray Report Generation

**Audience:** the engineer/researcher who will implement these approaches in Python. You are *not* assumed to have read the underlying papers or the prior research conversation. Everything you need to start coding is restated here, with a primary-source link for every non-trivial claim.

**Status:** research / exploration phase. Optimize for clinical correctness, report quality, robustness, and methodological soundness over compute cost or latency. None of these systems is deployment-ready; all require human-in-the-loop review.

**This is the entry-point file.** It is accompanied by two supplements in the same directory:

- [`code_snippets.md`](./code_snippets.md) — longer, copy-pasteable runnable code (full inference scripts, full evaluation harness, full hybrid pipelines, Pydantic schemas, prompt templates).
- [`references.md`](./references.md) — the complete, categorized link list (papers, repos, weights, datasets, tooling).

Short, essential code is inline in this file; anything longer than ~40 lines lives in `code_snippets.md` and is linked at the point of use.

> ⚠️ **Global uncertainty caveat.** API details below were verified against Hugging Face model cards and official repos as of **late May 2026**. Library APIs (especially `transformers`, `llava`, and custom `trust_remote_code` model classes) change frequently. Every code block notes the version it was checked against. Where an exact API could not be verified, it is flagged inline with **⚠️ Uncertainty**. Treat all code as *scaffolding to adapt*, not as guaranteed-runnable-as-is.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement & Evaluation Framework](#2-problem-statement--evaluation-framework)
3. [Datasets — Catalog & Access Guide](#3-datasets--catalog--access-guide)
4. [Track 1 — VLM Deep Dive](#4-track-1--vlm-deep-dive)
5. [Track 2 — Hybrid Architecture Implementation Guide](#5-track-2--hybrid-architecture-implementation-guide)
6. [Comparative Analysis & Decision Guide](#6-comparative-analysis--decision-guide)
7. [Open Questions & Risks](#7-open-questions--risks)
8. [References & Resources](#8-references--resources) → see [`references.md`](./references.md)
9. [Appendices](#9-appendices)

---

## 1. Executive Summary

### 1.1 What this is

The task is **automated generation of a structured chest X-ray (CXR) radiology report** — primarily the *Findings* and *Impression* sections — from one or more CXR images, optionally conditioned on the clinical indication and prior studies. The system must reliably surface a defined set of thoracic findings (see [§2.2](#22-clinical-findings-the-system-must-detect)) and be evaluated with metrics that reflect *clinical correctness*, not just text overlap.

The investigation ran two tracks: **(Track 1)** end-to-end vision-language models (VLMs) that map image→report directly; and **(Track 2)** modular / hybrid pipelines (classifier→LLM, retrieval-augmented, verifier-wrapped, agentic) that decompose the task.

### 1.2 Headline findings

- **No single end-to-end VLM dominates clinical correctness.** On the largest independent leaderboard, [ReXrank](https://rexrank.ai/) (Harvard Rajpurkar Lab), 2025–2026 specialist VLMs lead, but absolute [RadGraph F1](https://github.com/Stanford-AIMI/radgraph) stays low (~0.25–0.32 even for the best), i.e. several factual errors per report remain.
- **NLG metrics (BLEU, ROUGE) correlate poorly with clinical correctness** and must be demoted to secondary status. This was quantified by [Yu et al., *Patterns* 2023](https://www.cell.com/patterns/pdf/S2666-3899(23)00157-5.pdf): selecting reports to optimize RadGraph averaged 0.113 errors/report vs 0.227 when optimizing the CheXbert-only oracle — optimizing the wrong target roughly doubles the error rate.
- **Modular pipelines win on auditability and label-level accuracy** (F1-CheXbert), while end-to-end fine-tuned VLMs retain an edge on fine-grained entity/relation accuracy (F1-RadGraph). See [LaB-RAG](https://arxiv.org/html/2411.16523v1) (SOTA F1-CheXbert, lags on RadGraph) vs [FactMM-RAG](https://arxiv.org/html/2407.15268v1) (wins on *both*).
- **Hallucination is the dominant safety failure mode** and is now addressable post-hoc with model-agnostic wrappers: [RadFlag](https://arxiv.org/abs/2411.00299) (sampling-based flagging) and [FactCheXcker](https://arxiv.org/abs/2411.18672) (measurement correction).

### 1.3 Headline recommendations

**Top VLM picks for hands-on evaluation** (full profiles in [§4](#4-track-1--vlm-deep-dive)):

1. **[MedGemma 4B-IT / 1.5-4B-IT](https://huggingface.co/google/medgemma-4b-it)** — best open, well-licensed base for fine-tuning; clean `transformers` API.
2. **[MAIRA-2](https://huggingface.co/microsoft/maira-2)** — best *grounded* reporting (findings → bounding boxes); evaluate **with full context** (priors, indication).
3. **[CheXagent-2-3b](https://huggingface.co/StanfordAIMI/CheXagent-2-3b)** / [CheXagent-8b](https://huggingface.co/StanfordAIMI/CheXagent-8b) — broad task coverage, MIT-licensed, mature tooling.
4. **[LLaVA-Rad](https://huggingface.co/microsoft/llava-rad)** — efficient (single-GPU inference), factuality-focused; Findings-only.
5. **[MedVersa](https://huggingface.co/hyzhou/MedVersa)** — strong open all-rounder; top ReXrank clinical metrics.

**Top hybrid architectures to prototype** (full guides in [§5](#5-track-2--hybrid-architecture-implementation-guide)):

1. **Grounded VLM + verifier** (highest expected value): MedGemma/MAIRA-2 drafts → RadFlag-style flag + classifier-prior cross-check.
2. **Fact-aware RAG + VLM**: a RadGraph-informed retriever conditioning a VLM decoder — the one published config that wins on *both* clinical metrics.
3. **Classifier → structured-template LLM**: TorchXRayVision/CheXzero → JSON findings → LLM fills a report template. Maximal interpretability; ideal safety floor.

### 1.4 Decision matrix — which approach under which priority

| If your top priority is… | Choose | Why | Impl. complexity |
|---|---|---|---|
| **Maximum clinical accuracy (fine-grained)** | Fine-tuned specialist VLM (MedGemma/MAIRA-2) + verifier | Leads RadGraph F1; verifier catches hallucinations | **High** |
| **Maximum interpretability / auditability** | Classifier → template LLM | Every intermediate (label, confidence) is inspectable | **Low–Medium** |
| **Maximum flexibility / extensibility** | Agentic pipeline (MedRAX-style) | Swap specialist tools without retraining | **High** |
| **Fastest path to a working baseline** | MedGemma 4B-IT zero/few-shot, or LLaVA-Rad | Clean API, single-GPU, runs today | **Low** |
| **Best label-level accuracy with no VLM training** | LaB-RAG / FactMM-RAG (RAG) | SOTA F1-CheXbert with frozen LLM | **Medium** |
| **Grounded evidence (boxes) for each finding** | MAIRA-2 (or RGRG) | Purpose-built for grounded reporting | **Medium–High** |

### 1.5 Estimated implementation complexity

| Path | Complexity | Reasoning |
|---|---|---|
| MedGemma zero-shot inference | **Low** | Standard `AutoModelForImageTextToText`; one image, one prompt. |
| CheXagent / LLaVA-Rad inference | **Low–Medium** | `trust_remote_code` / custom `llava` repo; dependency pinning needed. |
| MAIRA-2 inference | **Medium** | Custom processor methods, context formatting, box post-processing. |
| Classifier → LLM hybrid | **Low–Medium** | `torchxrayvision` + any LLM; glue + template is the main work. |
| Fact-aware RAG | **Medium** | Build image-embedding index over a report corpus; needs MIMIC-CXR access. |
| VLM + verifier | **Medium–High** | Two models + sampling/entailment logic. |
| Agentic pipeline | **High** | Tool orchestration, error handling across many specialist models. |
| Fine-tuning any VLM | **High** | Data prep, LoRA/full FT, eval loop, compute. |

---

## 2. Problem Statement & Evaluation Framework

### 2.1 Goal restated

Build a system that ingests a chest X-ray (typically a frontal PA/AP view, optionally a lateral view and/or a prior study) plus optional clinical context (indication, technique) and produces a **structured radiology report** with at minimum a *Findings* section and an *Impression* section. "Structured" means the output should be parseable into discrete, evaluable clinical statements — ideally section-delimited free text, and optionally a machine-readable findings object (see the Pydantic schema in [§5](#5-track-2--hybrid-architecture-implementation-guide) and the template in [Appendix A](#appendix-a--full-report-template)).

The system is graded on **clinical faithfulness**: did it correctly assert the findings that are present, correctly negate those that are absent, and avoid fabricating findings (hallucination) or omitting critical ones?

### 2.2 Clinical findings the system must detect

At minimum, the system should handle the common thoracic findings that recur across the public label schemas (CheXpert's 14 observations, the [TorchXRayVision](https://github.com/mlmed/torchxrayvision) 18-pathology set, and the [MedRAX](https://medrax.org/) 18-condition set):

- **Pneumonia**
- **Cardiomegaly** (enlarged cardiac silhouette)
- **Pleural effusion**
- **Pneumothorax**
- **Consolidation**
- **Edema** (pulmonary edema)
- **Atelectasis**
- **Lung opacity** / infiltration
- **Nodules / masses**
- **Fractures** (rib/clavicle; a known blind spot — see [ChexFract](https://huggingface.co/AIRI-Institute/chexfract-chexagent))
- **Support devices** (lines, tubes, ETT, pacemakers; ETT positioning is a known hallucination hotspot — see [FactCheXcker](https://arxiv.org/abs/2411.18672))
- Plus commonly labeled: emphysema, fibrosis, pleural thickening, enlarged cardiomediastinum, lung lesion, pleural other.

> ⚠️ **Coverage caveat.** Most public classifiers cap at ~14–18 labels. The label set is a *ceiling* on what a classifier→LLM pipeline can report (see [§5.3](#53-hybrid-c--classifier--structured-template-llm)). Free-text VLMs are not capped this way but are harder to audit per-finding.

### 2.3 Evaluation metrics

This is the **single most important part of the harness**. Get this right before comparing any models. The community consensus ([Yu et al. 2023](https://www.cell.com/patterns/pdf/S2666-3899(23)00157-5.pdf); [Ostmeier et al., GREEN, EMNLP 2024](https://arxiv.org/abs/2405.03595)) is: **prioritize clinical metrics (RadGraph F1, CheXbert/CheXpert F1, RadCliQ, GREEN, RadFact); treat NLG metrics (BLEU/ROUGE/METEOR/CIDEr) as secondary fluency checks only.**

#### Metric summary table

| Metric | What it measures | Range / direction | Clinical validity | Official implementation |
|---|---|---|---|---|
| **RadGraph F1** (RG_ER) | Overlap of clinical entities + relations | 0–1, higher better | High (content) | [Stanford-AIMI/radgraph](https://github.com/Stanford-AIMI/radgraph) |
| **CheXbert / CheXpert F1** | 14-label classification agreement | 0–1, higher better | Medium (14 labels only) | [stanfordmlgroup/CheXbert](https://github.com/stanfordmlgroup/CheXbert); via [CXR-Report-Metric](https://github.com/rajpurkarlab/CXR-Report-Metric) |
| **RadCliQ-v1** | Composite (BLEU+BERTScore+CheXbert+RadGraph) | lower better (error count) | High (best single correlate) | [rajpurkarlab/CXR-Report-Metric](https://github.com/rajpurkarlab/CXR-Report-Metric) |
| **GREEN** | LLM-identified clinically significant errors | 0–1, higher better | High + interpretable | [Stanford-AIMI/GREEN](https://github.com/Stanford-AIMI/GREEN) / `pip install green-score` |
| **RadFact** | LLM logical precision/recall (+ grounding) | 0–1, higher better | High (per-claim) | [microsoft/maira](https://github.com/microsoft/maira) (RadFact release) |
| **BERTScore** | Contextual embedding similarity | 0–1, higher better | Low–Medium | `pip install bert-score` |
| **BLEU-4 / ROUGE-L / METEOR / CIDEr** | n-gram / lexical overlap | 0–1, higher better | **Low** (use as fluency only) | `pip install pycocoevalcap`, `sacrebleu` |

#### Why NLG metrics mislead (confirmed)

[Yu et al., *Patterns* 4(9):100802, 2023](https://www.cell.com/patterns/pdf/S2666-3899(23)00157-5.pdf) compared metric-oracle report selection against radiologist error scoring on MIMIC-CXR. RadGraph F1 reached **Kendall's tau ≈ 0.515** (95% CI 0.449–0.578) with total radiologist-scored errors, substantially better-aligned than lexical metrics; and a RadGraph-oracle averaged **0.113 errors/report vs 0.227** for a CheXbert-oracle. The composite RadCliQ was the best single correlate of radiologist quality judgment. **Conclusion: a fluent, high-BLEU report can still omit the one critical finding — BLEU does not see that.**

> ⚠️ **GREEN vs RadGraph correlation — note a sign/CI quirk in the source.** The GREEN paper reports GREEN correlating with expert error counts at **0.63** and its unweighted summed error counts at **0.79** Kendall's Tau, and states GREEN "significantly outperforms" RadGraph; the printed confidence intervals in the HTML ([arxiv.org/html/2405.03595v1](https://arxiv.org/html/2405.03595v1)) contain a typographical sign error. Trust the point estimates and the directional claim; don't quote the CIs verbatim.

#### Recommended primary metric suite for this project

Report all of: **RadGraph F1 + CheXbert F1 (macro & per-label) + RadCliQ-v1 + GREEN + RadFact (logical precision/recall)**. Add BERTScore and BLEU-4/ROUGE-L only as secondary fluency context.

The fastest way to get most of these in one call is the newer unified evaluator **[RadEval](https://pypi.org/project/RadEval/)** (`pip install RadEval`), which wraps CheXbert, RadGraph, BERTScore, GREEN, SRR-BERT, and RaTEScore. For the canonical RadCliQ-v1 + the exact numbers papers report, use the original **[CXR-Report-Metric](https://github.com/rajpurkarlab/CXR-Report-Metric)** repo workflow.

#### Minimal metric code (inline essentials)

**RadGraph F1** — the canonical entity+relation metric (`pip install radgraph`, verified against [Stanford-AIMI/radgraph](https://github.com/Stanford-AIMI/radgraph), May 2026):

```python
# pip install radgraph
from radgraph import F1RadGraph

refs = [
    "no acute cardiopulmonary abnormality",
    "endotracheal tube is present and bibasilar opacities likely represent mild atelectasis",
]
hyps = [
    "no acute cardiopulmonary abnormality",
    "et tube terminates 2 cm above the carina and bibasilar opacities",
]

# reward_level="all" returns the three variants (entity, entity+relation, complete)
f1radgraph = F1RadGraph(reward_level="all", model_type="radgraph-xl")
mean_reward, reward_list, hyp_annotations, ref_annotations = f1radgraph(hyps=hyps, refs=refs)
rg_e, rg_er, rg_bar_er = mean_reward   # RG_ER is the value most papers report
print("RadGraph F1 (entity+relation):", rg_er)
```

**GREEN** — LLM-based clinically-significant-error metric (`pip install green-score`, verified against [Stanford-AIMI/GREEN](https://github.com/Stanford-AIMI/GREEN) and [PyPI](https://pypi.org/project/green-score/), May 2026):

```python
# pip install green-score
from green_score import GREEN

refs = ["Mild cardiomegaly. Small bilateral pleural effusions."]
hyps = ["Moderate cardiomegaly with small left pleural effusion."]

# Loads a ~7B judge model; needs a GPU (≈A40-class) for reasonable speed.
green_scorer = GREEN("StanfordAIMI/GREEN-radllama2-7b", output_dir=".")
mean, std, green_score_list, summary, result_df = green_scorer(refs=refs, hyps=hyps)
print("Mean GREEN:", mean)
print(summary)  # human-readable error explanations — a key advantage of GREEN
```

**Quickest all-in-one** (`pip install RadEval`, verified against [PyPI RadEval](https://pypi.org/project/RadEval/), May 2026):

```python
# pip install RadEval     (add [api] extra for OpenAI/Gemini-backed LLM metrics)
from RadEval import RadEval
import json

refs = ["Mild cardiomegaly with small bilateral pleural effusions and basilar atelectasis."]
hyps = ["Mildly enlarged cardiac silhouette with small pleural effusions and dependent bibasilar atelectasis."]

evaluator = RadEval(do_radgraph=True, do_bleu=True, do_bertscore=True)
results = evaluator(refs=refs, hyps=hyps)
print(json.dumps(results, indent=2))
```

> The **full evaluation harness** — including the CheXbert F1 path, RadCliQ-v1 via `CXR-Report-Metric` (`prepare_df.py` → `test_metric.py` → `compute_avg_score.py`), per-label breakdowns, BLEU/ROUGE, and a single `evaluate(predictions_csv, ground_truth_csv)` driver — is in [`code_snippets.md` §E1](./code_snippets.md#e1-full-evaluation-harness).


---

## 3. Datasets — Catalog & Access Guide

> ⚠️ **Access & licensing first.** Most clinically useful CXR datasets are **credentialed** via [PhysioNet](https://physionet.org/) and require (a) a free PhysioNet account, (b) completion of the **CITI "Data or Specimens Only Research"** training, and (c) signing a **Data Use Agreement (DUA)**. This is not optional and can take days to weeks. Start the credentialing process on day one.

### 3.1 Summary table

| Dataset | Scale | Labels / text | Access | License | Key bias / limitation |
|---|---|---|---|---|---|
| **MIMIC-CXR** | 377,110 images / 227,835 studies / 65,379 patients | Free-text reports + 14 CheXpert labels | PhysioNet credentialed | [PhysioNet Credentialed Health Data License 1.5.0](https://physionet.org/content/mimic-cxr/) | Single US hospital; NLP-derived label noise |
| **MIMIC-CXR-JPG** | same studies, JPG + derived labels | CheXpert + NegBio labels | PhysioNet credentialed | PhysioNet Credentialed | Pre-decoded JPGs (no DICOM); same cohort bias |
| **CheXpert** / **CheXpert Plus** | 224,316 images / 65,240 patients; Plus adds 223,228 report pairs | 14 labels; Plus adds reports | [Stanford AIMI](https://stanfordaimi.azurewebsites.net/) registration | Stanford research-use | Single US institution; uncertainty labels |
| **PadChest** | ~160,000 images / ~67,000 patients | 174 findings, Spanish reports; ~27% manually labeled | [BIMCV](https://bimcv.cipf.es/bimcv-projects/padchest/) | research-use | Spanish text; majority auto-labeled |
| **PadChest-GR** | 4,555 grounded studies | Grounded (bbox) bilingual sentences | PhysioNet / BIMCV | research-use | Small; curated subset; frontal-only |
| **VinDr-CXR** | 18,000 images | 22 local (bbox) + 6 global labels; **no free-text reports** | [PhysioNet](https://physionet.org/content/vindr-cxr/) credentialed | PhysioNet Credentialed | Vietnamese hospitals; PA-only; no reports |
| **NIH ChestX-ray14** | 112,120 images / 30,805 patients | 14 labels (NLP-mined, no reports) | [NIH Box (open)](https://nihcc.app.box.com/v/ChestXray-NIHCC) | open / CC0-like | Label noise; no reports; mined labels |
| **IU X-Ray / OpenI** | 7,470 images / 3,955 reports | Free-text reports (MeSH) | [OpenI](https://openi.nlm.nih.gov/) (open) | open (CC) | Tiny → overfitting; permissive license = good for demos |
| **BIMCV-COVID19** | COVID+ cohort | reports + labels | [BIMCV](https://bimcv.cipf.es/bimcv-projects/bimcv-covid19/) | research-use | COVID-positive only; strong selection bias |
| **ReXGradient-160K** | 273,004 images / 160,000 studies / 109,487 patients | reports | new (2025); gated private test | research-use | US-only; private held-out test |

Sources: [MIMIC-CXR paper (Johnson et al., Sci Data 2019)](https://www.nature.com/articles/s41597-019-0322-0) and [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6908718/); [ReXrank/ReXGradient](https://rexrank.ai/); cross-cutting limitations survey [Rafferty & Rajan, arXiv:2509.15107](https://arxiv.org/pdf/2509.15107).

### 3.2 Recommended starting point

- **Demos / smoke tests:** **IU X-Ray / OpenI** — permissively licensed, downloadable today, used by the official MAIRA-2 sample code. The frontal/lateral example URLs in MAIRA-2's README come from OpenI.
- **Training / serious evaluation:** **MIMIC-CXR(-JPG)** — the field's de-facto standard; required to reproduce almost every paper and to use the official train/val/test split. Begin credentialing immediately.
- **External validation (generalization):** **CheXpert Plus** or **ReXGradient** — different institutions; essential because internal MIMIC numbers overstate real-world performance ([Rafferty & Rajan 2025](https://arxiv.org/pdf/2509.15107)).
- **Grounding work:** **VinDr-CXR** (bbox labels) and **PadChest-GR** (grounded sentences).

### 3.3 Minimal loaders

**OpenI / IU X-Ray (open, works today)** — fetch a frontal image exactly as the MAIRA-2 sample does:

```python
# pip install pillow requests
import requests
from PIL import Image

def load_openi_image(url: str) -> Image.Image:
    # OpenI requires a User-Agent header; images are PNG.
    resp = requests.get(url, headers={"User-Agent": "cxr-handoff"}, stream=True)
    resp.raise_for_status()
    return Image.open(resp.raw)

frontal = load_openi_image("https://openi.nlm.nih.gov/imgs/512/145/145/CXR145_IM-0290-1001.png")
print(frontal.size, frontal.mode)
```

**MIMIC-CXR-JPG (after credentialing)** — the metadata + label CSVs are the practical entry point:

```python
# After PhysioNet approval + download. Files: mimic-cxr-2.0.0-metadata.csv.gz,
# mimic-cxr-2.0.0-chexpert.csv.gz (labels), and the files/ JPG tree.
import pandas as pd
from pathlib import Path
from PIL import Image

ROOT = Path("/data/mimic-cxr-jpg/2.0.0")  # adjust
meta   = pd.read_csv(ROOT / "mimic-cxr-2.0.0-metadata.csv.gz")
labels = pd.read_csv(ROOT / "mimic-cxr-2.0.0-chexpert.csv.gz")  # 14 CheXpert columns: 1.0/0.0/-1.0/NaN

def jpg_path(subject_id: int, study_id: int, dicom_id: str) -> Path:
    p = f"p{str(subject_id)[:2]}"            # e.g. p10
    return ROOT / "files" / p / f"p{subject_id}" / f"s{study_id}" / f"{dicom_id}.jpg"

row = meta.iloc[0]
img = Image.open(jpg_path(row.subject_id, row.study_id, row.dicom_id)).convert("RGB")
print(img.size)
# Free-text reports ship separately (mimic-cxr-reports); extract Findings/Impression
# with the official section parser: github.com/MIT-LCP/mimic-cxr/tree/master/txt
```

**CheXpert labels** (same 14-column schema; `-1.0` = uncertain, a key modeling decision):

```python
import pandas as pd
df = pd.read_csv("CheXpert-v1.0/train.csv")
chexpert_labels = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
]
# Common policies for -1.0 (uncertain): U-Zeros (->0), U-Ones (->1), or treat as a 3rd class.
df[chexpert_labels] = df[chexpert_labels].fillna(0.0)
```

**NIH ChestX-ray14 (open, no credentialing)** — convenient for classifier experiments; note: no reports.

```python
import pandas as pd
df = pd.read_csv("Data_Entry_2017_v2020.csv")
# "Finding Labels" is a '|'-separated multi-label string, e.g. "Cardiomegaly|Effusion"
df["labels"] = df["Finding Labels"].str.split("|")
```

### 3.4 Known biases (must read before drawing conclusions)

- **Single-institution domain shift.** MIMIC-CXR (one Boston hospital) and CheXpert (one Stanford hospital) do not transfer cleanly to each other or to new sites. Always externally validate.
- **Label noise.** CheXpert/NegBio labels are NLP-mined from reports; the labels themselves contain errors and inconsistent negation/uncertainty handling ([Rafferty & Rajan 2025](https://arxiv.org/pdf/2509.15107)).
- **Class imbalance.** Rare findings (pneumothorax, fracture, nodule) are under-represented → low sensitivity exactly where errors are most dangerous.
- **Text style leakage.** Reports carry institution-specific phrasing; models can learn style instead of content (motivating content/style separation — see [Style-Aware, EMNLP 2023](https://ar5iv.labs.arxiv.org/html/2310.17811)).
- **Prior-reference hallucination.** MIMIC reports reference unseen priors ("improved compared to prior"); training on these teaches fabrication. Mitigation: [CXR-ReDonE / MIMIC-PRO](https://github.com/rajpurkarlab/CXR-ReDonE).


---

## 4. Track 1 — VLM Deep Dive

Five recommended VLMs. Each follows the same sub-structure. **Read the per-model gotchas before writing code** — the APIs differ substantially (clean `transformers` Auto-classes vs. `trust_remote_code` custom classes vs. a forked `llava` repo).

> ⚠️ **Licensing reality check for all five.** MedGemma is under the [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms) (permissive for research + commercial with conditions); MAIRA-2, LLaVA-Rad, and MedVersa are **research-use-only** (MSRLA / LLaMA/Vicuna-derived restrictions); CheXagent-2-3b's encoder is **CC-BY-NC-4.0 (non-commercial)** while CheXagent-8b is MIT. None is cleared for clinical use. Confirm the current license on each model card before any non-research use.

### 4.1 MedGemma (4B-IT / 1.5-4B-IT / 27B)

#### 4.1.1 Profile

- **Authors/affiliation:** Google Research & Google DeepMind. **Release:** 4B/27B May 2025; **MedGemma 1.5** (4B-IT) Jan 13 2026. ([Technical report, arXiv:2507.05201](https://arxiv.org/html/2507.05201v4); [MedGemma 1.5 model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card))
- **Architecture:** Gemma-3 backbone + **MedSigLIP** vision encoder (896×896). 4B multimodal and 27B (text & multimodal) variants.
- **Training data:** de-identified medical images incl. chest X-rays, plus medical text; details in the technical report.
- **Output:** free-text (instruction-following). Strong on CXR finding *classification* (reported +15.5–18.1% over base Gemma-3 on chest X-ray finding classification in the [technical report](https://arxiv.org/html/2507.05201v4)).
- **Benchmarks:** competitive but **not top** on [ReXrank](https://rexrank.ai/) report-generation clinical metrics; its strength is classification/VQA/agentic use and as a **fine-tuning base**.
- **Grounding:** no native bounding-box grounding.
- **Weaknesses (per model card):** spatial localization, calibration/uncertainty, no built-in retrieval.
- **Reproducibility:** open weights, clean `transformers` API, widely reproduced.

#### 4.1.2 Links

Paper [arXiv:2507.05201](https://arxiv.org/abs/2507.05201) · Model cards [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it), [google/medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it), [google/medgemma-27b-text-it](https://huggingface.co/google/medgemma-27b-text-it) · [HAI-DEF docs](https://developers.google.com/health-ai-developer-foundations/medgemma) · License: Health AI Developer Foundations terms.

#### 4.1.3 Setup

```bash
pip install -U "transformers>=4.50" accelerate torch pillow requests
# Gated model: accept terms on the HF model page, then authenticate:
huggingface-cli login
```

#### 4.1.4 Minimal inference (verified against the [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it) and [medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it) model cards, May 2026)

```python
# MedGemma uses the standard image-text-to-text API with a chat template.
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch

model_id = "google/medgemma-4b-it"   # or "google/medgemma-1.5-4b-it"
model = AutoModelForImageTextToText.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto",
)
processor = AutoProcessor.from_pretrained(model_id)

image = Image.open("cxr.png").convert("RGB")

messages = [
    {"role": "system",
     "content": [{"type": "text", "text": "You are an expert radiologist."}]},
    {"role": "user",
     "content": [
         {"type": "text",
          "text": ("Generate a structured chest X-ray report with two sections, "
                   "FINDINGS: and IMPRESSION:. Be specific about laterality and severity.")},
         {"type": "image", "image": image},
     ]},
]

inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt",
).to(model.device, dtype=torch.bfloat16)

input_len = inputs["input_ids"].shape[-1]
with torch.inference_mode():
    generation = model.generate(**inputs, max_new_tokens=512, do_sample=False)
generation = generation[0][input_len:]          # drop the prompt tokens
report = processor.decode(generation, skip_special_tokens=True)
print(report)
```

#### 4.1.5 Prompt engineering notes

- The **instruction-tuned (`-it`)** variant takes a system + user chat structure (above). The **pre-trained (`-pt`)** variant instead expects a raw completion prompt like `"<start_of_image> findings:"` — different API, see the [`-pt` card](https://huggingface.co/google/medgemma-4b-pt).
- Be explicit about output structure ("two sections, FINDINGS: and IMPRESSION:") — MedGemma is general and will otherwise free-form.
- For per-finding classification (useful as a verifier/prior), prompt per-label: *"Is there cardiomegaly? Answer yes/no/uncertain."*

#### 4.1.6 Evaluation harness

Run the model over a split, write `(study_id, generated_report)` to CSV, then feed it to the [§2.3](#23-evaluation-metrics) suite. Full driver in [`code_snippets.md §E2`](./code_snippets.md#e2-vlm-batch-inference--eval-driver).

#### 4.1.7 Gotchas

- **Gated download** — accept terms + `huggingface-cli login` first or `from_pretrained` 401s.
- `.to(model.device, dtype=torch.bfloat16)` — image inputs must match model dtype; mismatches throw at generate time.
- **Always slice off the prompt** (`generation[0][input_len:]`) before decoding or you'll re-emit the instructions.
- MedGemma is **not** SOTA on report-generation clinical metrics out of the box; expect to **fine-tune** (LoRA) for competitive RadGraph F1.

---

### 4.2 MAIRA-2 (grounded reporting)

#### 4.2.1 Profile

- **Authors/affiliation:** Microsoft Research Health Futures. **Release:** June 2024. ([Paper arXiv:2406.04449](https://arxiv.org/abs/2406.04449))
- **Architecture:** [RAD-DINO-MAIRA-2](https://huggingface.co/microsoft/rad-dino-maira-2) vision encoder (frozen) + projection layer (trained) + **[vicuna-7b-v1.5](https://huggingface.co/lmsys/vicuna-7b-v1.5)** LLM (fully fine-tuned). ([model card](https://huggingface.co/microsoft/maira-2))
- **Inputs:** current frontal **+ optional** lateral, prior frontal, prior report, indication, technique, comparison. **Output:** *Findings* section, grounded (with bounding boxes) or non-grounded; also phrase grounding.
- **Training data:** MIMIC-CXR (55,218 ungrounded / 595 grounded via [MS-CXR](https://physionet.org/content/ms-cxr/)), PadChest (52,828 / 3,122), USMix private (118,031 / 53,613). ([model card](https://huggingface.co/microsoft/maira-2))
- **Benchmarks:** SOTA grounded reporting at release; strong RadFact in-house. **On ReXrank's MIMIC split it ranks mid-table** — a conflict discussed in [§6.3](#63-where-the-evidence-is-strong-vs-weak).
- **Grounding:** **yes — the headline capability.** Findings → `(x_topleft, y_topleft, x_bottomright, y_bottomright)` boxes relative to the *cropped* image.
- **Reproducibility:** open weights (gated, research-only MSRLA); Microsoft notes the released class reproduces training behavior.

#### 4.2.2 Links

Paper [arXiv:2406.04449](https://arxiv.org/abs/2406.04449) · [microsoft/maira-2](https://huggingface.co/microsoft/maira-2) · encoder [microsoft/rad-dino-maira-2](https://huggingface.co/microsoft/rad-dino-maira-2) · [MAIRA RadFact repo](https://github.com/microsoft/maira) · License: [MSRLA](https://huggingface.co/microsoft/maira-2/blob/main/LICENSE) (research only).

#### 4.2.3 Setup

```bash
# Verified against the model card (May 2026): MAIRA-2 last tested with transformers 4.51.3.
pip install "transformers>=4.48,<4.52" pillow protobuf sentencepiece torch
# Gated: accept terms on the model page, then:
huggingface-cli login
```

#### 4.2.4 Minimal inference (verified against the [microsoft/maira-2 README](https://huggingface.co/microsoft/maira-2/blob/main/README.md), May 2026)

> Note the **custom processor methods** — MAIRA-2 does *not* use a generic chat template. The prompt is constructed by `format_and_preprocess_reporting_input`. Set `current_lateral=None` for frontal-only.

```python
from transformers import AutoModelForCausalLM, AutoProcessor
from PIL import Image
import requests, torch

model = AutoModelForCausalLM.from_pretrained("microsoft/maira-2", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("microsoft/maira-2", trust_remote_code=True)
device = torch.device("cuda")
model = model.eval().to(device)

def fetch(url):  # OpenI sample; replace with your own image
    return Image.open(requests.get(url, headers={"User-Agent": "MAIRA-2"}, stream=True).raw)

frontal = fetch("https://openi.nlm.nih.gov/imgs/512/145/145/CXR145_IM-0290-1001.png")

processed = processor.format_and_preprocess_reporting_input(
    current_frontal=frontal,
    current_lateral=None,          # or a lateral PIL image
    prior_frontal=None,            # no prior in this example
    indication="Dyspnea.",
    technique="PA and lateral views of the chest.",
    comparison="None.",
    prior_report=None,
    return_tensors="pt",
    get_grounding=False,           # True -> grounded report (use max_new_tokens=450)
).to(device)

with torch.no_grad():
    out = model.generate(**processed, max_new_tokens=300, use_cache=True)

prompt_len = processed["input_ids"].shape[-1]
decoded = processor.decode(out[0][prompt_len:], skip_special_tokens=True).lstrip()
prediction = processor.convert_output_to_plaintext_or_grounded_sequence(decoded)
print(prediction)
```

For **grounded** output set `get_grounding=True` and `max_new_tokens=450`; the parsed prediction becomes a list of `(sentence, [boxes])`. Convert boxes to original-image coordinates with `processor.adjust_box_for_original_image_size(...)` (boxes are relative to the **cropped** image). Phrase grounding uses `processor.format_and_preprocess_phrase_grounding_input(frontal_image=..., phrase=...)`.

#### 4.2.5 Prompt engineering notes

- The instruction is **fixed by the processor**; do not hand-craft prompts (the card warns arbitrary prompts degrade performance — it was *not* optimized for free-form instructions).
- **Provide context when you have it.** Omitting a lateral that the technique mentions can cause spurious "compared to the lateral view" text ([model card discussion](https://huggingface.co/microsoft/maira-2/discussions/11)). When benchmarking on MIMIC, supply indication/technique/comparison and priors to reproduce in-house numbers.

#### 4.2.6 Evaluation harness

MAIRA-2 generates **Findings only** — evaluate against the reference *Findings* section, and use **RadFact** (designed alongside MAIRA-2) in addition to the [§2.3](#23-evaluation-metrics) suite. Batch driver: adapt [`code_snippets.md §E2`](./code_snippets.md#e2-vlm-batch-inference--eval-driver).

#### 4.2.7 Gotchas

- **Bounding boxes are relative to the cropped image** — you *must* call `adjust_box_for_original_image_size` before overlaying on the original.
- Grounded vs non-grounded produce **slightly different reports** (different training distributions) — don't compare them as if identical.
- `transformers` version is **pinned** (`>=4.48,<4.52`, tested 4.51.3); newer versions may break the custom class.
- Needs `trust_remote_code=True`; review the remote code if that's a concern in your environment.

---

### 4.3 CheXagent (2-3b and 8b)

#### 4.3.1 Profile

- **Authors/affiliation:** Stanford AIMI. **Release:** Jan 2024 (8b); CheXagent-2-3b later. ([Paper arXiv:2401.12208](https://arxiv.org/abs/2401.12208); [project page](https://stanford-aimi.github.io/chexagent.html))
- **Architecture:** clinical LLM for report parsing + vision encoder + bridge; instruction-tuned on **CheXinstruct** (28 datasets, 6M+ instruction pairs). 8B (and a 3B "CheXagent-2" line).
- **Output:** multi-task — findings generation (whole or section-by-section), VQA, classification, phrase grounding, abnormality/foreign-object/tube/fracture detection, view classification, image-text matching ([GitHub class overview](https://github.com/Stanford-AIMI/CheXagent)).
- **Benchmarks:** introduced **CheXbench**; outperformed prior general/medical FMs at release; strong 2024 baseline on [ReXrank](https://rexrank.ai/) (newer models now exceed it). Clinical study reported ~36% resident time saving ([OpenReview](https://openreview.net/forum?id=P3LOmrZWGR)).
- **Grounding:** yes (phrase grounding + several detection heads).
- **Reproducibility:** open weights, includes a fairness evaluation; widely used.

#### 4.3.2 Links

Paper [arXiv:2401.12208](https://arxiv.org/abs/2401.12208) · [StanfordAIMI/CheXagent-8b](https://huggingface.co/StanfordAIMI/CheXagent-8b) · [StanfordAIMI/CheXagent-2-3b](https://huggingface.co/StanfordAIMI/CheXagent-2-3b) · SRRG variants [findings](https://huggingface.co/StanfordAIMI/CheXagent-2-3b-srrg-findings) / [impression](https://huggingface.co/StanfordAIMI/CheXagent-2-3b-srrg-impression) · [GitHub](https://github.com/Stanford-AIMI/CheXagent) · Licenses: **8b = MIT**; **2-3b encoder = CC-BY-NC-4.0 (non-commercial)**.

#### 4.3.3 Setup

```bash
# CheXagent-8b (AutoProcessor API):
pip install "transformers>=4.40" torch torchvision accelerate pillow requests einops
# CheXagent-2-3b (tokenizer + chat-template API) — pin per its card:
pip install torch==2.7.1 torchvision==0.22.1 "transformers==4.40.0" \
            opencv-python albumentations accelerate pillow matplotlib einops \
            pyarrow sentencepiece protobuf
```

#### 4.3.4 Minimal inference

**CheXagent-8b** (verified against [StanfordAIMI/CheXagent-8b](https://huggingface.co/StanfordAIMI/CheXagent-8b), May 2026) — uses `AutoProcessor` + a `USER: ... ASSISTANT:` prompt:

```python
import io, requests, torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

device, dtype = "cuda", torch.float16
processor = AutoProcessor.from_pretrained("StanfordAIMI/CheXagent-8b", trust_remote_code=True)
generation_config = GenerationConfig.from_pretrained("StanfordAIMI/CheXagent-8b")
model = AutoModelForCausalLM.from_pretrained(
    "StanfordAIMI/CheXagent-8b", torch_dtype=dtype, trust_remote_code=True).to(device)

url = "https://upload.wikimedia.org/wikipedia/commons/3/3b/Pleural_effusion-Metastatic_breast_carcinoma_Case_166_(5477628658).jpg"
images = [Image.open(io.BytesIO(requests.get(url).content)).convert("RGB")]

prompt = 'Generate the findings section of the report for this chest X-ray.'
inputs = processor(images=images, text=f" USER: <s>{prompt} ASSISTANT: <s>",
                   return_tensors="pt").to(device=device, dtype=dtype)
output = model.generate(**inputs, generation_config=generation_config, max_new_tokens=512)[0]
print(processor.tokenizer.decode(output, skip_special_tokens=True))
```

**CheXagent-2-3b** (verified against [its card](https://huggingface.co/StanfordAIMI/CheXagent-2-3b), May 2026) — uses a **tokenizer chat template** and a list-format query, *not* `AutoProcessor`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "StanfordAIMI/CheXagent-2-3b"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto",
                                             trust_remote_code=True).to(torch.bfloat16).eval()

paths = ["cxr.jpg"]                      # local image path(s)
prompt = "Generate the findings section."
query = tokenizer.from_list_format([*[{"image": p} for p in paths], {"text": prompt}])
conv = [{"from": "system", "value": "You are a helpful assistant."},
        {"from": "human",  "value": query}]
input_ids = tokenizer.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt")
output = model.generate(input_ids.to("cuda"), do_sample=False, num_beams=1,
                        use_cache=True, max_new_tokens=512)[0]
print(tokenizer.decode(output[input_ids.size(1):-1]))
```

#### 4.3.5 Prompt engineering notes

- For whole-report or section generation use the matching SRRG checkpoint ([`-srrg-findings`](https://huggingface.co/StanfordAIMI/CheXagent-2-3b-srrg-findings) / [`-srrg-impression`](https://huggingface.co/StanfordAIMI/CheXagent-2-3b-srrg-impression)) — they're fine-tuned for structured findings/impression.
- The GitHub `CheXagent` helper class exposes task-specific methods (`findings_generation`, `findings_generation_section_by_section`, `phrase_grounding`, `rib_fracture_detection`, …) — easiest entry point for multi-task use.

#### 4.3.6 Evaluation harness

Use the SRRG-findings checkpoint, generate over the MIMIC test split, evaluate with [§2.3](#23-evaluation-metrics). CheXagent's repo also ships CheXbench task evaluators.

#### 4.3.7 Gotchas

- **Two different APIs** — 8b = `AutoProcessor`; 2-3b = `AutoTokenizer` + `from_list_format`. Don't mix them.
- 2-3b's card **pins `transformers==4.40.0`** and needs `opencv-python`/`albumentations` for image preprocessing.
- The 2-3b decode slices `[input_ids.size(1):-1]` to drop prompt + trailing EOS — keep that slicing.
- **License:** 2-3b is **non-commercial** (CC-BY-NC-4.0); use 8b (MIT) if licensing matters.

---

### 4.4 LLaVA-Rad

#### 4.4.1 Profile

- **Authors/affiliation:** Microsoft. **Release:** Feb 2025. ([Paper arXiv:2412.10337](https://arxiv.org/pdf/2412.10337); [MarkTechPost overview](https://www.marktechpost.com/2025/02/09/microsoft-ai-researchers-release-llava-rad-a-lightweight-open-source-foundation-model-for-advanced-clinical-radiology-report-generation/))
- **Architecture:** LLaVA-v1.5 architecture — **BiomedCLIP-CXR** image encoder + MLP connector + **[vicuna-7b-v1.5](https://huggingface.co/lmsys/vicuna-7b-v1.5)** decoder (~7B). ([model card](https://huggingface.co/microsoft/llava-rad))
- **Training data:** 697,435 image–report pairs / 258,639 patients across 7 sources (GPT-4 used to synthesize reports where only labels existed).
- **Output:** **Findings only**.
- **Benchmarks:** outperforms LLaVA-Med, CheXagent, MAIRA-1 at similar size; reported **+12.1% ROUGE-L, +10.1% F1-RadGraph** over comparators; **single-V100 inference**. Released the **CheXprompt** factual metric.
- **Grounding:** no.
- **Reproducibility:** open weights (research-only); relies on a **forked `llava` codebase** (not a clean `transformers` Auto-class).

#### 4.4.2 Links

Paper [arXiv:2412.10337](https://arxiv.org/pdf/2412.10337) · [microsoft/llava-rad](https://huggingface.co/microsoft/llava-rad) · [GitHub microsoft/LLaVA-Rad](https://github.com/microsoft/LLaVA-Rad) · License: research-use only (LLaMA/Vicuna/GPT-4 terms apply).

#### 4.4.3 Setup

```bash
# LLaVA-Rad uses its own packaged llava module (forked from LLaVA v1.5). Install from the repo:
git clone https://github.com/microsoft/LLaVA-Rad && cd LLaVA-Rad
pip install -e .            # installs the bundled `llava` package + deps from pyproject.toml
pip install accelerate torch torchvision pillow
```

#### 4.4.4 Minimal inference

> ⚠️ **Uncertainty — API not verified end-to-end.** LLaVA-Rad does **not** expose a clean `transformers` Auto-class; it loads via the forked repo's `llava.model.builder.load_pretrained_model` (the LLaVA v1.5 pattern). The official path to reproduce paper numbers is the repo's **batch eval script**, not a one-image helper. The skeleton below follows the documented LLaVA `load_pretrained_model` signature ([microsoft/LLaVA-Rad](https://github.com/microsoft/LLaVA-Rad); pattern cross-checked against [LLaVA-Med issue #110](https://github.com/microsoft/LLaVA-Med/issues/110)). **Verify constants and the conv template against the repo before relying on it.**

```python
# Run from inside the LLaVA-Rad repo (so the forked `llava` package is importable).
import torch
from PIL import Image
from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

model_path = "microsoft/llava-rad"
model_base = "lmsys/vicuna-7b-v1.5"           # LLaVA-Rad is a projector+LoRA over Vicuna
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path, model_base, get_model_name_from_path(model_path))

image = Image.open("cxr.jpg").convert("RGB")
image_tensor = process_images([image], image_processor, model.config)[0]

# ⚠️ Confirm the exact conv template name used by LLaVA-Rad in the repo (e.g. "v1").
conv = conv_templates["v1"].copy()
prompt_text = DEFAULT_IMAGE_TOKEN + "\nGenerate the findings section for this chest X-ray."
conv.append_message(conv.roles[0], prompt_text)
conv.append_message(conv.roles[1], None)
prompt = conv.get_prompt()

input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX,
                                  return_tensors="pt").unsqueeze(0).cuda()
with torch.inference_mode():
    out = model.generate(input_ids,
                         images=image_tensor.unsqueeze(0).half().cuda(),
                         do_sample=False, max_new_tokens=512, use_cache=True)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

The **supported, paper-faithful** route is the repo's eval script over a `query_file` + `image_folder`, then `cd llava/eval/rr_eval && python run.py <PREDICTION_FILE>` for scoring ([GitHub README](https://github.com/microsoft/LLaVA-Rad)). Prefer that for benchmarking.

#### 4.4.5 Prompt engineering notes

- LLaVA-Rad is trained specifically to produce the **Findings** section — ask for findings, not a full report or impression.
- It follows LLaVA-v1.5 conventions: a single `<image>` token in the prompt and the LLaVA conversation template.

#### 4.4.6 Evaluation harness

Use the bundled `llava/eval/rr_eval/run.py` (computes the paper's metrics incl. CheXprompt). Cross-check with the independent [§2.3](#23-evaluation-metrics) suite for comparability with other models.

#### 4.4.7 Gotchas

- **Not a `transformers` Auto-class** — you need the forked `llava` package installed (`pip install -e .` in the repo).
- Requires `model_base` (Vicuna-7B) in addition to the LLaVA-Rad weights (projector+LoRA).
- Image preprocessing is handled by the returned `image_processor`; don't substitute a generic CLIP processor.
- Findings-only — don't grade it on impression text.

---

### 4.5 MedVersa

#### 4.5.1 Profile

- **Authors/affiliation:** Harvard (Zhou et al.). **Release:** 2024. ([model card](https://huggingface.co/hyzhou/MedVersa))
- **Architecture:** generalist multimodal model supporting multiple imaging tasks (report generation, classification, detection/segmentation across modalities).
- **Output:** free-text reports (and other task outputs).
- **Benchmarks:** **top-5 on [ReXrank](https://rexrank.ai/) MIMIC-CXR by clinical metrics** — the strongest non-Microsoft open model on several splits; the base model in the [RadFlag](https://arxiv.org/abs/2411.00299) hallucination study.
- **Grounding:** limited / task-dependent.
- **Reproducibility:** open weights; emerging independent use.

#### 4.5.2 Links

[hyzhou/MedVersa](https://huggingface.co/hyzhou/MedVersa) · [ReXrank leaderboard](https://rexrank.ai/) · RadFlag study [arXiv:2411.00299](https://arxiv.org/abs/2411.00299) · License: research-use (check model card).

#### 4.5.3 Setup

```bash
pip install -U transformers accelerate torch pillow
huggingface-cli login    # if gated
```

#### 4.5.4 Minimal inference

> ⚠️ **Uncertainty — exact API not verified in this review.** MedVersa ships custom inference code on its [model card](https://huggingface.co/hyzhou/MedVersa) (it is a generalist model with a task-routing interface, typically loaded with `trust_remote_code=True`). **Read the model card's "How to use" before coding; do not assume the generic chat-template path works.** The skeleton below is the *generic* `trust_remote_code` pattern and must be reconciled with the card.

```python
# ⚠️ Placeholder pattern — confirm against https://huggingface.co/hyzhou/MedVersa
import torch
from transformers import AutoModel, AutoProcessor    # class names per the card may differ
from PIL import Image

model = AutoModel.from_pretrained("hyzhou/MedVersa", trust_remote_code=True,
                                  torch_dtype=torch.bfloat16, device_map="auto").eval()
# MedVersa routes by task; the card documents the exact call signature (image(s) + task spec).
# Follow the card's example for report generation rather than a generic generate() call.
```

#### 4.5.5 Prompt engineering notes

MedVersa is task-routed — specify the **report-generation** task per the card's interface. Behavior on CXR is what you want; it also supports other modalities you can ignore here.

#### 4.5.6 Evaluation harness

Generate over the MIMIC test split per the card, then score with [§2.3](#23-evaluation-metrics). Because it's the RadFlag base model, it's a natural choice for the **VLM+verifier** prototype ([§5.1](#51-hybrid-a--grounded-vlm--verifier-highest-priority)).

#### 4.5.7 Gotchas

- Generalist routing means the **call signature differs** from single-task VLMs — follow the card exactly.
- Confirm the license on the card before any non-research use.


---

## 5. Track 2 — Hybrid Architecture Implementation Guide

Three recommended hybrids, in priority order. Each is grounded in published evidence ([§6](#6-comparative-analysis--decision-guide)). Short scaffolding is inline; full runnable pipelines + Pydantic schemas + prompt templates are in [`code_snippets.md`](./code_snippets.md).

### 5.1 Hybrid A — Grounded VLM + Verifier (highest priority)

**Why:** combines a SOTA drafting VLM with model-agnostic hallucination control, and is the highest-expected-value path per the cross-track evidence ([RadFlag](https://arxiv.org/abs/2411.00299): 73% precision flagging 28% of hallucinated sentences on MedVersa; [FactCheXcker](https://arxiv.org/abs/2411.18672): large precision gains on measurement findings).

#### 5.1.1 Architecture diagram

```mermaid
flowchart TD
    A[CXR image + context] --> B[Drafting VLM<br/>MedGemma / MAIRA-2 / MedVersa]
    B --> C[Draft report<br/>Findings + Impression]
    C --> D{Verifier stage}
    A --> E[Multi-label classifier<br/>TorchXRayVision]
    E --> F[Findings prior<br/>label: prob]
    D --> G[RadFlag: resample draft N times<br/>+ LLM entailment per sentence]
    F --> H[Cross-check: does draft agree<br/>with classifier prior?]
    G --> I[Flag low-confidence / contradicted claims]
    H --> I
    I --> J[Final report<br/>+ flagged sentences for human review]
```

#### 5.1.2 Component breakdown

| Component | Recommended model | Input → Output | Why |
|---|---|---|---|
| Drafting VLM | [MedVersa](https://huggingface.co/hyzhou/MedVersa) (RadFlag's base) or [MedGemma](https://huggingface.co/google/medgemma-4b-it) | image (+context) → draft report | Strong clinical metrics; MedVersa is the validated RadFlag base |
| Findings prior | [TorchXRayVision](https://github.com/mlmed/torchxrayvision) `densenet121-res224-all` | image → 18 label probs | Cheap, independent second opinion for cross-check |
| Hallucination flag | [RadFlag](https://github.com/rajpurkarlab/RadFlag) method (resample + entailment) | draft + samples → per-sentence flag | Model-agnostic; no retraining |
| Measurement check | [FactCheXcker](https://arxiv.org/abs/2411.18672) (optional) | image + draft → corrected measurements | Fixes ETT/line-position hallucinations |

#### 5.1.3 Reference implementation (sketch)

The classifier cross-check is the easy, high-value half and is shown fully under Hybrid C ([§5.3.3](#533-reference-implementation)). The RadFlag half resamples the VLM at temperature and uses an LLM to test whether each sentence of the greedy draft is entailed by the samples; sentences with low agreement are flagged. **Full implementation** (RadFlag resampling loop + entailment prompt + merge logic) is in [`code_snippets.md §C1`](./code_snippets.md#c1-vlm--verifier-radflag-style).

```python
# Conceptual skeleton — see code_snippets.md §C1 for the runnable version.
def vlm_plus_verifier(image, vlm_generate, llm_entails, classifier_prior, n_samples=5):
    draft = vlm_generate(image, do_sample=False)              # greedy draft
    samples = [vlm_generate(image, do_sample=True, temperature=0.7) for _ in range(n_samples)]
    flags = []
    for sentence in split_sentences(draft):
        agree = sum(llm_entails(premise=s, hypothesis=sentence) for s in samples)
        if agree / n_samples < 0.5:                           # RadFlag-style threshold
            flags.append((sentence, "low self-consistency"))
    # Cross-check positive assertions against the independent classifier prior
    for sentence in split_sentences(draft):
        for label, prob in classifier_prior.items():
            if mentions_positive(sentence, label) and prob < 0.3:
                flags.append((sentence, f"classifier disagrees: P({label})={prob:.2f}"))
    return draft, flags
```

#### 5.1.4 Suggested LLM choices (verifier/entailment)

For the entailment judge: a general instruct LLM ([Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [Mistral-7B-Instruct](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)) or the [GREEN judge](https://huggingface.co/StanfordAIMI/GREEN-radllama2-7b) itself (it already reasons about clinically significant differences). Licensing: Llama (Llama Community License), Mistral (Apache-2.0).

#### 5.1.5 Report template

Use the structured template in [Appendix A](#appendix-a--full-report-template) as the draft VLM's target format; the verifier annotates that draft.

#### 5.1.6 Evaluation strategy

Compare the **pre-verifier draft** vs **post-verifier report** on the [§2.3](#23-evaluation-metrics) suite, and separately measure verifier quality: hallucination-flagging **precision/recall** (as in RadFlag) against radiologist-annotated or RadFact-derived hallucination labels. The win condition is *fewer hallucinated claims at equal or better RadGraph F1*.

---

### 5.2 Hybrid B — Fact-Aware Retrieval-Augmented Generation (RAG)

**Why:** [FactMM-RAG](https://arxiv.org/html/2407.15268v1) (NAACL 2025) is the one published configuration that improves on **both** clinical metrics simultaneously (+6.5% F1-CheXbert and +2% F1-RadGraph over prior retrievers) by using a **RadGraph-informed** retriever. [LaB-RAG](https://arxiv.org/html/2411.16523v1) shows a frozen LLM + label-boosted retrieval reaches SOTA F1-CheXbert with **no deep-model fine-tuning**.

#### 5.2.1 Architecture diagram

```mermaid
flowchart TD
    A[CXR image] --> B[Image encoder<br/>BiomedCLIP / Rad-DINO]
    B --> C[Image embedding]
    C --> D[Similarity search over<br/>report corpus index<br/>MIMIC-CXR train]
    D --> E[Top-k similar prior reports<br/>+ their findings]
    A --> F[Multi-label classifier<br/>optional label boosting]
    F --> G[Predicted labels]
    E --> H[LLM prompt:<br/>exemplars + labels + instructions]
    G --> H
    H --> I[LLM generate<br/>frozen, e.g. Mistral-7B]
    I --> J[Final report grounded in real exemplars]
```

#### 5.2.2 Component breakdown

| Component | Recommended model | Input → Output | Why |
|---|---|---|---|
| Image encoder | [microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino) or [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) | image → embedding | Domain-specific embeddings retrieve clinically similar studies |
| Vector index | FAISS over MIMIC-CXR train report embeddings | embedding → top-k report IDs | Standard, fast ANN |
| Label booster (opt.) | [TorchXRayVision](https://github.com/mlmed/torchxrayvision) | image → labels | LaB-RAG's label boosting lifts F1-CheXbert |
| Generator LLM | frozen [Mistral-7B-Instruct](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | exemplars+labels → report | No fine-tuning needed (LaB-RAG result) |

#### 5.2.3 Reference implementation (sketch)

```python
# Sketch — full version (FAISS index build + Rad-DINO embedding + prompt assembly)
# in code_snippets.md §C2.
import torch
from transformers import AutoModel, AutoImageProcessor

# 1) Embed the query image with Rad-DINO (verified class for rad-dino: AutoModel + AutoImageProcessor)
proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
encoder = AutoModel.from_pretrained("microsoft/rad-dino").eval().cuda()

def embed(image):
    inputs = proc(images=image, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = encoder(**inputs)
    return out.pooler_output[0].cpu().numpy()      # CLS embedding

# 2) FAISS search over a prebuilt index of MIMIC train report embeddings -> top-k reports
# 3) Build a prompt: "Here are k similar prior reports: ... Predicted labels: ...
#    Write a NEW findings section for THIS image. Do not copy; reconcile with the labels."
# 4) Frozen LLM generate.
```

#### 5.2.4 Suggested LLM choices

Frozen [Mistral-7B-Instruct](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) (Apache-2.0) per LaB-RAG; or a medical LLM. The point of this architecture is that the **LLM stays frozen** — all the lift comes from retrieval + labels.

#### 5.2.5 Report template

Same [Appendix A](#appendix-a--full-report-template) template; instruct the LLM to fill it using the retrieved exemplars as *style/content references*, not to copy them (copying re-introduces prior-reference hallucination).

#### 5.2.6 Evaluation strategy

Benchmark against end-to-end VLMs on the **identical MIMIC test split**, reporting F1-CheXbert and F1-RadGraph side by side — this is exactly the comparison where RAG is competitive on labels but historically weaker on RadGraph (so watch RadGraph closely).

> ⚠️ **Data requirement:** this needs **MIMIC-CXR credentialed access** to build the retrieval corpus. Cannot be prototyped on OpenI alone (too small to retrieve meaningfully).

---

### 5.3 Hybrid C — Classifier → Structured-Template LLM

**Why:** maximal interpretability and hallucination control — the LLM only verbalizes findings the classifier asserts. [LaB-RAG](https://arxiv.org/html/2411.16523v1) and [IHRAS](https://www.mdpi.com/2306-5354/12/8/795) show classifier-derived findings + templated LLM generation is competitive on F1-CheXbert. This is the best **safety floor** and the easiest to clinically validate. **Lowest implementation complexity of the three.**

#### 5.3.1 Architecture diagram

```mermaid
flowchart TD
    A[CXR image] --> B[Preprocess<br/>xrv.datasets.normalize + center crop 224]
    B --> C[TorchXRayVision<br/>DenseNet121-res224-all]
    C --> D[18 pathology probabilities]
    D --> E[Threshold + structure<br/>Pydantic FindingsObject]
    E --> F[Fill structured prompt<br/>+ report template]
    F --> G[LLM generate<br/>Findings + Impression]
    G --> H[Structured report]
```

#### 5.3.2 Component breakdown

| Component | Recommended model | Input → Output | Why |
|---|---|---|---|
| Classifier | [TorchXRayVision `densenet121-res224-all`](https://huggingface.co/torchxrayvision/densenet121-res224-all) (Apache-2.0) | image → 18 probs | Open, 18 pathologies, trivial API, fully differentiable |
| (Ensemble opt.) | [CheXzero](https://github.com/rajpurkarlab/CheXzero) (zero-shot CLIP) | image → label probs | Strong in-distribution AUCs; adds robustness |
| Structurer | Pydantic model | probs → validated JSON | Type-safe, auditable intermediate |
| Generator LLM | [MedGemma-27B-text](https://huggingface.co/google/medgemma-27b-text-it) or [Mistral-7B-Instruct](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | JSON → report | Verbalizes only provided findings |

#### 5.3.3 Reference implementation

This one is shown **in full** because it's the recommended starting baseline. Classifier half verified against the [TorchXRayVision model cards](https://huggingface.co/torchxrayvision/densenet121-res224-all) and [docs](https://mlmed.org/torchxrayvision/models.html) (May 2026).

```python
# pip install torchxrayvision scikit-image torch torchvision pydantic transformers accelerate
import skimage, torch, torchvision, torchxrayvision as xrv
from pydantic import BaseModel, Field
from typing import Literal

# ---------- 1. Classifier: image -> {pathology: probability} ----------
def classify_cxr(img_path: str, model_name: str = "densenet121-res224-all") -> dict[str, float]:
    model = xrv.models.get_model(model_name, from_hf_hub=True).eval()
    img = skimage.io.imread(img_path)
    img = xrv.datasets.normalize(img, 255)            # scale to [-1024, 1024] XRV convention
    if img.ndim > 2:
        img = img[:, :, 0]                            # drop color channels -> 2D
    img = img[None, :, :]                             # add channel dim -> (1, H, W)
    transform = torchvision.transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(224),
    ])
    img = transform(img)
    img = torch.from_numpy(img).unsqueeze(0)          # (1, 1, 224, 224)
    with torch.inference_mode():
        preds = model(img)[0].cpu()
    return {path: float(p) for path, p in zip(model.pathologies, preds) if path}

# ---------- 2. Structure into a validated, auditable object ----------
class Finding(BaseModel):
    name: str
    probability: float
    status: Literal["present", "absent", "uncertain"]

class FindingsObject(BaseModel):
    findings: list[Finding]
    def positive(self) -> list[Finding]:
        return [f for f in self.findings if f.status == "present"]

def structure_findings(probs: dict[str, float], pos=0.5, unc=0.35) -> FindingsObject:
    out = []
    for name, p in probs.items():
        status = "present" if p >= pos else ("uncertain" if p >= unc else "absent")
        out.append(Finding(name=name, probability=round(p, 3), status=status))
    return FindingsObject(findings=out)

# ---------- 3. Build the prompt from the structured findings + template ----------
REPORT_TEMPLATE = """FINDINGS:
[Describe lungs, pleura, heart/mediastinum, bones, and devices. One finding per clause.]

IMPRESSION:
[Numbered, prioritized summary of the clinically significant findings.]"""

def build_prompt(fo: FindingsObject) -> str:
    pos = ", ".join(f"{f.name} (p={f.probability})" for f in fo.findings if f.status=="present") or "none"
    unc = ", ".join(f"{f.name} (p={f.probability})" for f in fo.findings if f.status=="uncertain") or "none"
    neg = ", ".join(f.name for f in fo.findings if f.status=="absent") or "none"
    return f"""You are a radiologist. Write a chest X-ray report using ONLY the detected findings below.
Do NOT invent findings not listed. State pertinent negatives for the absent findings.

DETECTED (present): {pos}
UNCERTAIN: {unc}
NOT DETECTED (negate as appropriate): {neg}

Fill out exactly this template:
{REPORT_TEMPLATE}"""

# ---------- 4. Generate with a frozen instruct LLM ----------
def generate_report(prompt: str, model_id: str = "mistralai/Mistral-7B-Instruct-v0.3") -> str:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id)
    llm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    msgs = [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(llm.device)
    out = llm.generate(ids, max_new_tokens=512, do_sample=False)
    return tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True)

if __name__ == "__main__":
    probs = classify_cxr("cxr.jpg")
    fo = structure_findings(probs)
    print(fo.model_dump_json(indent=2))               # the auditable intermediate
    print(generate_report(build_prompt(fo)))
```

#### 5.3.4 Suggested LLM choices

[Mistral-7B-Instruct](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) (Apache-2.0, easy), [MedGemma-27B-text-it](https://huggingface.co/google/medgemma-27b-text-it) (medical, stronger), or [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct). All stay **frozen** — no training required.

#### 5.3.5 Report template

The `REPORT_TEMPLATE` above is the minimal version; the full sectioned template (Clinical History / Technique / Comparison / Findings-by-anatomy / Impression) is in [Appendix A](#appendix-a--full-report-template).

#### 5.3.6 Evaluation strategy

Generate over the MIMIC test split, score with [§2.3](#23-evaluation-metrics). Expect **competitive F1-CheXbert** (label-driven) but **lower F1-RadGraph** than fine-tuned VLMs (the LaB-RAG finding) — its real advantage is that every asserted finding is traceable to a classifier probability, which you can show a radiologist. The classifier's 18-label ceiling is the main accuracy limit.


---

## 6. Comparative Analysis & Decision Guide

### 6.1 Side-by-side comparison

| Approach | Clinical metrics (RadGraph / CheXbert F1) | Interpretability | Training complexity | Data needs | Clinical validation ease | Dominant failure mode |
|---|---|---|---|---|---|---|
| **End-to-end VLM** (MedGemma/MAIRA-2/CheXagent/MedVersa) | **Best RadGraph** (top ReXrank ~0.27–0.29 RG); strong CheXbert | Low (black box) | High (FT) / Low (zero-shot) | Large (FT) | Hard (no intermediates) | Silent hallucination; omission |
| **VLM + Verifier** (Hybrid A) | VLM-level, with **fewer hallucinations** | Medium (flags visible) | Medium–High | VLM's + judge | Medium (flags help) | Verifier misses (RadFlag recall ~28% flagged) |
| **Fact-aware RAG** (Hybrid B) | **SOTA CheXbert**, RadGraph competitive (FactMM-RAG +2%) | Medium (exemplars visible) | Medium (no LLM FT) | **MIMIC corpus required** | Medium | Retrieved exemplar mismatch; contradiction |
| **Classifier → LLM** (Hybrid C) | Competitive CheXbert; **lower RadGraph** | **High** (per-finding prob) | Low–Medium | Classifier's only | **Easy** (traceable) | Label-set ceiling (14–18); missed rare findings |
| **Agentic** (MedRAX-style) | Strong on agent benchmarks (ChestAgentBench 63.1% vs GPT-4o 56.4%) | **High** (reasoning trace) | High | Per-tool | Medium–High | Error compounding across tools; latency |

Figures from [ReXrank](https://rexrank.ai/), [FactMM-RAG](https://arxiv.org/html/2407.15268v1), [LaB-RAG](https://arxiv.org/html/2411.16523v1), [RadFlag](https://arxiv.org/abs/2411.00299), [MedRAX](https://arxiv.org/html/2502.02673v2).

### 6.2 Decision tree

```mermaid
flowchart TD
    Start[What is your top priority?] --> Acc{Fine-grained<br/>clinical accuracy?}
    Acc -->|Yes| V[Fine-tuned VLM + Verifier<br/>Hybrid A]
    Acc -->|No| Int{Interpretability /<br/>auditability?}
    Int -->|Yes| Tools{Need to swap<br/>specialist tools?}
    Tools -->|Yes| Ag[Agentic pipeline]
    Tools -->|No| C[Classifier to LLM<br/>Hybrid C]
    Int -->|No| Speed{Fastest working<br/>baseline?}
    Speed -->|Yes| MG[MedGemma zero-shot<br/>or LLaVA-Rad]
    Speed -->|No| Label{Best label accuracy,<br/>no VLM training?}
    Label -->|Yes| RAG[Fact-aware RAG<br/>Hybrid B]
    Label -->|No| Ground{Need bounding-box<br/>evidence?}
    Ground -->|Yes| M2[MAIRA-2]
    Ground -->|No| V
```

### 6.3 Where the evidence is strong vs weak

**Strong evidence:**
- BLEU/ROUGE correlate poorly with clinical correctness; RadGraph/RadCliQ/GREEN are better ([Yu et al. 2023](https://www.cell.com/patterns/pdf/S2666-3899(23)00157-5.pdf); [GREEN](https://arxiv.org/abs/2405.03595)).
- Hallucination is the dominant safety failure and is partly recoverable post-hoc ([RadFlag](https://arxiv.org/abs/2411.00299), [FactCheXcker](https://arxiv.org/abs/2411.18672)).
- Classifier/RAG pipelines match VLMs on label-level F1-CheXbert ([LaB-RAG](https://arxiv.org/html/2411.16523v1), [FactMM-RAG](https://arxiv.org/html/2407.15268v1)).

**Weak / conflicting evidence:**
- ⚠️ **MAIRA-2's ranking conflicts across sources.** It reports SOTA grounded reporting + strong RadFact in-house ([paper](https://arxiv.org/abs/2406.04449)), yet sits **mid-table on ReXrank's MIMIC split**. Most likely cause: ReXrank's section-extraction/evaluation protocol and the absence of the contextual inputs (priors, indication) MAIRA-2 was built to use. **Action:** evaluate MAIRA-2 *with full context* yourself before trusting either ranking.
- ⚠️ **Absolute clinical accuracy is low everywhere.** Best RadGraph F1 ≈ 0.25–0.32 → several factual errors per report. No approach is deployment-ready unsupervised.
- ⚠️ **2025–2026 ReXrank leaders** (UniRG-CXR, RadPhi4VisionCXR) lead the board but their **weight availability/licensing is unverified** here — confirm before committing.
- ⚠️ **Metric imperfection:** RadFact penalizes correct findings absent from the reference; CheXbert caps at 14 labels; GREEN/RadFact depend on the judge LLM. Use the *suite*, never a single number.

---

## 7. Open Questions & Risks

### 7.1 Unresolved questions
- **Does any single VLM cross the usefulness threshold?** No public model exceeds ~0.35 RadGraph F1 with calibrated uncertainty on external data. Whether the 2025–2026 leaders do (on external, not in-distribution, data) is unverified.
- **How well does grounding localize?** Grounded reporting exists (MAIRA-2, RGRG) but spatial-accuracy (RadFact spatial) lags text accuracy; treat boxes as advisory.
- **Verifier ceiling.** RadFlag flags ~28% of hallucinated sentences at 73% precision — useful, not complete. The recall ceiling of post-hoc verification is open.
- **Best uncertain-label policy** (CheXpert `-1.0`) for the classifier→LLM path is unsettled (U-Zeros vs U-Ones vs 3-class).

### 7.2 Risks

> ⚠️ **Clinical risk.** Every model here is labeled research-only and **not for clinical decision-making**. Silent hallucination and omission of critical findings (pneumothorax, fracture) are the dangerous failure modes. Any deployment requires radiologist-in-the-loop review.

> ⚠️ **Legal / licensing risk.** MAIRA-2 (MSRLA), LLaVA-Rad (LLaMA/Vicuna/GPT-4 terms), MedVersa, and CheXagent-2-3b (CC-BY-NC-4.0) are **non-commercial / research-only**. CheXagent-8b (MIT) and MedGemma (HAI-DEF terms) are more permissive. Audit every component's license before any product use.

> ⚠️ **Data licensing risk.** MIMIC-CXR, CheXpert, VinDr-CXR are credentialed with DUAs that **prohibit redistribution** and restrict use. Do not commit datasets to repos or share derived images. GPT-4-synthesized reports in training data (LLaVA-Rad) carry OpenAI terms.

> ⚠️ **Dataset bias risk.** Heavy MIMIC reliance overstates performance; external validation on a different institution is mandatory before any conclusion about real-world accuracy ([Rafferty & Rajan 2025](https://arxiv.org/pdf/2509.15107)).

> ⚠️ **PHI / frontier-API risk.** Sending real CXRs or reports to GPT/Gemini/Claude APIs raises PHI/compliance issues and those models underperform specialists on clinical CXR metrics ([ReXrank](https://rexrank.ai/) shows GPT-4V RadGraph ≈ 0.08). Use them as benchmark references only.

### 7.3 Recommended further investigation
1. Stand up the [§2.3](#23-evaluation-metrics) harness first; reproduce one ReXrank number to validate it.
2. Verify weight availability/licensing of the 2025–2026 ReXrank leaders (UniRG-CXR, RadPhi4VisionCXR).
3. Run MAIRA-2 with full context to resolve the ranking conflict.
4. Quantify verifier recall on your own data.
5. Track reasoning-enabled VLMs (CheXOne-R1, ChestX-Reasoner), MoE (MoERad), and grounded datasets (PadChest-GR).

---

## 8. References & Resources

The complete categorized link list — papers, repos (with maintenance notes), model weights (with licenses), datasets (with access portals), evaluation tooling, and background reading — is maintained in **[`references.md`](./references.md)** to keep this file navigable. Every link used above is collected and annotated there.

---

## 9. Appendices

### Appendix A — Full Report Template

The structured output format the system should target. The `Findings` section is organized by anatomy to encourage completeness and to make per-finding auditing straightforward.

```text
EXAM: Chest radiograph, [PA and lateral | AP portable | ...]

CLINICAL HISTORY / INDICATION:
[Free text, e.g., "65F with acute dyspnea, r/o pneumonia."]

TECHNIQUE:
[e.g., "Frontal and lateral views of the chest."]

COMPARISON:
[Prior study date, or "None available."]

FINDINGS:
  Lungs and Airways:
    [Aeration, focal opacity/consolidation, nodule/mass, atelectasis, edema.]
  Pleura:
    [Pleural effusion (laterality, size), pneumothorax, pleural thickening.]
  Cardiomediastinum:
    [Heart size / cardiomegaly, mediastinal contour, hila.]
  Bones / Soft tissues:
    [Fractures, degenerative change, surgical change.]
  Devices / Lines:
    [ETT, NG/OG tube, central line, pacemaker — presence AND position.]

IMPRESSION:
  1. [Most clinically significant finding, with certainty qualifier.]
  2. [Secondary findings.]
  3. [Recommendations / follow-up if applicable.]
```

A machine-readable companion (the Pydantic `FindingsObject` from [§5.3.3](#533-reference-implementation)) should accompany the free text for downstream auditing and metric computation.

### Appendix B — Glossary

| Term | Definition |
|---|---|
| **VLM** | Vision-Language Model — maps image(+text) to text. |
| **RRG** | Radiology Report Generation. |
| **Findings / Impression** | The descriptive section / the prioritized summary-and-recommendation section of a report. |
| **Grounded reporting** | Each finding is linked to image region(s) via bounding boxes. |
| **RadGraph F1** | Overlap of clinical entities + relations extracted by RadGraph; clinical-content metric. |
| **CheXbert / CheXpert F1** | Agreement on the 14 CheXpert observation labels (CheXbert is the labeler model). |
| **RadCliQ** | Composite metric (BLEU + BERTScore + CheXbert + RadGraph) correlating with radiologist error counts; lower = fewer errors. |
| **GREEN** | LLM-based metric that identifies and explains clinically significant errors. |
| **RadFact** | LLM logical-inference metric giving per-claim precision (hallucination) and recall (omission), incl. grounding. |
| **BERTScore** | Contextual-embedding similarity between candidate and reference text. |
| **BLEU / ROUGE / METEOR / CIDEr** | n-gram/lexical overlap NLG metrics; weak proxies for clinical correctness. |
| **Hallucination** | Asserting a finding not supported by the image. |
| **Omission** | Failing to report a finding that is present. |
| **Pertinent negative** | Explicitly stating a clinically relevant finding is absent. |
| **RAG** | Retrieval-Augmented Generation — condition the generator on retrieved similar reports. |
| **LoRA** | Low-Rank Adaptation — parameter-efficient fine-tuning. |
| **DUA** | Data Use Agreement (required for credentialed datasets). |
| **ETT** | Endotracheal tube; its tip position is a common measurement-hallucination target. |
| **Cardiomegaly / Atelectasis / Consolidation / Effusion / Pneumothorax** | Enlarged heart / lung collapse / airspace filling / fluid in pleural space / air in pleural space. |

---

*End of `report.md`. See [`code_snippets.md`](./code_snippets.md) for full runnable code and [`references.md`](./references.md) for the complete link list.*
