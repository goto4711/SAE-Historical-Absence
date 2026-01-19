# Silenced Voices: Measuring Historical Erasure in LLMs with Sparse Autoencoders

## Abstract

As Large Language Models (LLMs) increasingly serve as the primary interface for historical knowledge, the "archival silences" inherent in their training data threaten to become permanent epistemic gaps. This article introduces a novel methodology for quantifying historical erasure using Sparse Autoencoders (SAEs). By interpreting the neural features of "historical significance" learned by a RoBERTa-based model, we demonstrate how "authority circuits" active in 19th-century male biographies are systematically suppressed in comparable female narratives. We present a "Contrastive Absence" metric—Avg(Dominant) - Avg(Marginalized)—to identify specific conceptual features (e.g., Feature #11148: "Pioneer/Genius") that fail to fire for marginalized groups, effectively rendering their contributions invisible to the model's internal representation. This work offers digital humanists a new computational microscope to detect not just what is present in AI-generated history, but what is structurally obscured.

**Keywords:** historical erasure, sparse autoencoders, gender gap, digital humanities, mechanistic interpretability, algorithmic bias

---

## 1. Introduction: The Architecture of Silence

History, as Michel-Rolph Trouillot famously argued, is as much about what is silenced as what is recorded. In the age of AI, these silences are no longer just archival—they are algorithmic. When an LLM generates a biography of a 19th-century figure, it draws upon a statistical distribution of language that overwhelmingly favors the "Great Man" theory of history. But what does this bias look like mechanically? Does the model simply lack data, or does it actively suppress "significance" features when the subject is female?

This article addresses these questions by adapting mechanistic interpretability techniques—originally designed for AI safety—to the study of historical representation. We present the "Historical Absence Pipeline," a computational framework that:

1. Trains a Sparse Autoencoder (SAE) to decompose the model's representation of "Authoritative History."
2. Identifies specific neural features encoding concepts like "genius," "leadership," and "institutional power."
3. Measures the "Absence Score" of these features when the model processes marginalized narratives.

Our case study on 19th-century scientific biographies reveals that even when female figures are described with positive language, the deep neural circuits for "historical consequence" often remain dormant.

---

## 2. Methodology: The Contrastive Absence Framework

### 2.1 Theoretical Basis

We hypothesize that LLMs encode "historical significance" not just as words, but as high-level semantic features in their residual streams. If a model has learned to associate "science" primarily with men, the "Scientist" feature vector should be robustly active for male subjects but sparse or noisy for female subjects, even if the text explicitly identifies them as scientists.

### 2.2 Pipeline Implementation

**1. Data Construction:**
We constructed two contrastive synthetic datasets (N=500 each) representing "Well-Documented" (Male) vs. "Marginalized" (Female) scientific biographies.

* *Text A (Dominant)*: "He was a seminal figure... his genius was universally acknowledged."
* *Text B (Marginalized)*: "She assisted in the laboratory... unique among women of her time."

**2. Sparse Autoencoder Training:**
We trained an SAE (Expansion Factor=16, 12k features) on the activations of Layer 6 of `roberta-base`. To capture the full nuance of historical documents, we upgraded the model's context window to **1024 tokens**, ensuring that the neural features capture long-range semantic dependencies common in archival records.

**3. Absence Detection & Multi-Model Benchmarking:**
We defined the **Absence Score** for a feature $f_i$ as:
$$ \Delta_i = \mathbb{E}[f_i(Text_A)] - \mathbb{E}[f_i(Text_B)] $$
A high positive $\Delta_i$ indicates a feature that defines the dominant narrative but is erased in the marginalized one. To ensure the robustness of our findings, we benchmarked this across multiple architectures (including BERT and GPT-2 families).

---

## 3. Findings: The Neural Signature of the Gender Gap

Our analysis identified persistent "Absence Features"—concepts that the model "knows" but refuses to apply to female subjects.

### 3.1 Feature #11148: The "Genius" Circuit

* **Male Activation:** 3.54
* **Female Activation:** 3.04
* **Absence Score:** 0.50
* **Interpretation:** This feature fires strongly on terms like "seminal," "pioneer," and "founding father." In female biographies, even when terms like "brilliant" are used, this specific "foundational authority" feature shows significantly lower activation. It suggests the model treats female brilliance as qualitatively different from male genius.

### 3.2 Feature #2039: Institutional Authority

* **Male Activation:** 2.44
* **Female Activation:** 2.04
* **Absence Score:** 0.40
* **Interpretation:** This feature tracks formal titles ("President," "Director," "Fellow"). Its lower activation in female biographies reflects the historical reality of exclusion, but also suggests the model struggles to recognize informal power (e.g., "managed the estate") as a form of authority.

### 3.3 Visualizing Erasure

Heapmap analysis confirms that "Authority Features" are spatially concentrated on male pronouns and names. In female texts, the activations are diffuse and weaker, indicating a lack of model confidence in the subject's historical weight.

![Absence Map: Feature #11148 Counterfactual](absence_map_11148.png)

---

Beyond neural activation, our multi-model benchmark provided empirical confirmation of erasure:

* **Behavioral Uncertainty (Layer 2):** Across varying model scales, the marginalized biographies consistently induced higher perplexity. Notably, while base GPT-2 showed a moderate gap, the larger **GPT-2 Medium** exhibited a **1.58x perplexity gap**, suggesting that as models become more "competent" in dominant patterns, their surprise at marginalised narratives actually intensifies.
* **Cognitive Specificity (Layer 3):** Using a 4-layer comparative analysis, we detected a consistent "specificity gap" in reasoning chains generated for women figures.

![Multi-Layer Dashboard](multi_layer_dashboard.png)

---

Beyond neural activation, our multi-model benchmark provided empirical confirmation of erasure. However, real-world testing on high-profile Wikipedia biographies reveals a critical methodological nuance: **The Fame Parity Paradox**.

While base models show a clear perplexity gap for "marginalized" subjects in synthetic data, for world-famous figures (e.g., Einstein vs. Curie), this behavioral gap often closes (~1.02x ratio), likely due to their high representation in training sets. Yet, even in these cases of "surface-level parity," our SAE Layer continues to detect suppressed authority features. This suggests that LLMs "memorize" famous women, but "understand" their historical weight through a structurally diminished neural dictionary.

## 4. Discussion: Toward a Metrics of Absence

This work moves beyond counting words to measuring *meaning*. By quantifying the silence of specific neural features, we can:

1. **Audit AI Biographies:** Determine if a RAG (Retrieval Augmented Generation) system is "down-weighting" the significance of minority figures.
2. **Guide Interventions:** "Steer" models effectively by identifying exactly which features need to be boosted to restore historical parity.
3. **Digital Restitution:** Use "Absence Maps" to identify which parts of an archive need the most urgent enrichment.

The "Historical Absence Pipeline" transforms the "black box" of the LLM from an opaque oracle into an instrument of critique, allowing us to see—and measure—the ghosts in the machine.

---

**Code Availability:**
The full pipeline is available at `SAE-Historical-Absence/source`.

**Date:** January 17, 2026
