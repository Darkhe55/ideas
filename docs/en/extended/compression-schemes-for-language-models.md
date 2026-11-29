# Compression Schemes for Language Models (Extended)

> Stage: **In Progress** (~8 pages) · Status: **WIP** · Last updated: 2026-11-29
> Language: [中文](../../扩展中途版/语言模型的压缩方案.md) · English

## 1. The Problem

Replacing a trained large model with a smaller one usually has two acceptance criteria:

- **Strong-approximation compression**: within the input range the application actually sees, the small model's outputs match the large model's exactly (or with negligible error), including slightly generalized equivalent outputs;
- **Weak-approximation compression**: outputs need not match word for word, but are semantically or effectively equivalent (e.g. identical top-$k$ sequences, or weaker downstream metrics).

Formally, let the teacher be $T$, the student $S$, and the application input range $R$ (a set or distribution of real inputs):

- strong: $\forall x \in R,\ d\big(T(x), S(x)\big) \le \varepsilon$, with the same bound on a small neighborhood outside $R$;
- weak: $\forall x \in R,\ T(x) \sim S(x)$, where $\sim$ is an equivalence relation (same top-$k$ set, semantic equivalence, same task metric, etc.).

One boundary must be stated first: **exact agreement on a continuous input space is usually unattainable**. A finite-parameter model cannot reproduce another model pointwise on uncountably many inputs; strong approximation must be stated as "agreement on a given discrete input set or within a tolerance". This also delimits its use: offline settings, finite input spaces, or error-tolerant applications.

## 2. Existing Schemes

### 2.1 Distillation

The teacher provides output distributions on many inputs, and the student optimizes directly toward them (Hinton et al., 2015; sequence-level distillation, Kim & Rush, 2016).

- Pro: the target is a distribution, so the information per query is high;
- Cost: many "input–teacher output" pairs are needed, and querying the teacher is expensive;
- Position: between strong and weak — it fits the distribution in theory, but with limited student capacity it usually achieves weak approximation.

### 2.2 Quantization

Reduce inference precision (INT8/INT4, mixed precision) while preserving semantics (Jacob et al., 2018; GPTQ, Frantar et al., 2023; AWQ, Lin et al., 2024).

- Small impact: may be treated as strong approximation;
- Large impact: only weak approximation;
- Requires calibration data, but usually does not require querying the teacher.

### 2.3 Pruning, Low Rank, and Early Exit

Structured/unstructured pruning (Han et al., 2015; SparseGPT, Frantar & Alistarh, 2023), low-rank factorization, layer skipping and early exit. They typically need retraining or calibration, with data needs between distillation and quantization.

### 2.4 Summary: Shared Precondition

Distillation needs many queries, quantization needs a calibration set, pruning needs a retraining set. All assume **access to the teacher** or **sufficient data**. When only a few teacher outputs exist and the main asset is a general corpus, each scheme is missing a leg.

### 2.5 Comparing the Original Information

Line up the "information sources" of the three schemes ("training-set information" means the corpus already absorbed by the object being compressed; "teacher information" means the extra signal carried by teacher outputs):

| Scheme | Training-set information | Teacher information | Form | Cost |
| --- | --- | --- | --- | --- |
| Distillation | complete | the teacher's full output distributions | dense soft labels | high (many queries) |
| Quantization | complete (baked into the weights) | none (calibration set only) | weight precision | low |
| Fingerprint | complete (general corpus/model) | teacher fingerprint (statistics of few outputs) | sparse, low-dimensional signal | medium (few queries) |

- Distillation has the most information: beyond the training set it obtains the teacher's full distribution over many inputs, so it comes closest to strong approximation;
- quantization uses only training-set information already frozen in the weights and introduces no new teacher information; the calibration set restores accuracy and adds no teacher signal;
- fingerprint sits between the two: training-set information is used as usual, but on the teacher side only a fingerprint extracted from a few outputs, a low-dimensional signal approximating the "full distribution", so it usually achieves only weak approximation.

> "Amount of information" here is a qualitative comparison. A rigorous comparison requires defining mutual information or description length, and depends on the implementation and sampling protocol. "Complete" in the table is also relative: model weights are only a lossy summary of the training set; the point is whether the source includes teacher signal, not completeness in bits.

## 3. Manifold View: Unused Space, MoE, and Low-Dimensional Structure

### 3.1 Unused Space: Opportunity or Illusion?

In a bounded intermediate representation space, sigmoid/tanh outputs lie in $[0,1]$ or $[-1,1]$, softmax outputs lie on the probability simplex, and layer-normalized vectors lie near the unit sphere. Much of the activation seen by later layers is squeezed into a limited region.

Geometrically, point clouds in high-dimensional spaces usually concentrate near a low-dimensional manifold (the manifold hypothesis), leaving most directions "empty". This suggests:

- quantization, low rank, and sparsification can drop low-energy directions;
- compression potential depends on the **intrinsic dimension**, not merely on "how big the space is".

But one inference must be resisted: **"space unused" does not mean "free to compress"**. If the intrinsic dimension stays high and directions are not separable, compression loses information; only when low-dimensional structure exists and is task-relevant can the vacated directions be used safely.

### 3.2 A Covering Explanation of MoE

Under the manifold hypothesis, data lie on a low-dimensional manifold $\mathcal{M}$. To represent all of $\mathcal{M}$, the standard approach is not a single global coordinate chart but an **open cover** $\{U_i\}$: each region $U_i$ carries a local coordinate $\varphi_i: U_i \to \mathbb{R}^d$, and adjacent regions are glued on overlaps by **transition functions** $\varphi_j \circ \varphi_i^{-1}$.

A large dense model can be viewed as learning a global function on the whole manifold. When it is split into experts (MoE), each expert owns a region and its local coordinates; the router is the decision "which chart does this input fall into", and shared representations/gating between experts play the role of transition functions. This borrows the structure of a cover as an analogy, not an exact decomposition: MoE experts are trained jointly, not obtained by mechanically cutting a dense model. Hence:

- MoE is not merely divide-and-conquer but a discretization of the manifold cover: the number of experts corresponds to the cover's granularity;
- insufficient overlap makes expert switches discontinuous (two experts give different answers near the same input), requiring shared layers, smooth routing, or transition functions;
- too fine a cover under-trains individual experts and amplifies routing errors.

This also explains why MoE usually appears as "sparse activation": each token falls into a few charts, so there is no need to activate the whole cover.

### 3.3 Low-Dimensional Structure of the Output Distribution

A language model's output is a $|\mathcal{V}|$-dimensional probability vector on the probability simplex.

- If outputs are close to **uniform**, the model has learned almost no discriminative information — training is ineffective or capacity is wasted;
- if outputs are **far from uniform**, many components must be near zero; these near-zero components carry no data direction and can be seen as **normals** to the manifold.

The effective output therefore lies in a low-dimensional subset (an approximate sub-simplex) rather than filling the whole $(|\mathcal{V}|-1)$-simplex. This gives another compression argument: low-rank output layers, sparse activation, adaptive softmax, and top-$k$ truncation can all exploit this structure.

Caution: near-zero components are not exactly zero, and long-tail/calibration information may hide in small probabilities; "far from uniform" does not automatically imply "linearly low-dimensional" — verify with singular-value spectra and effective rank.

### 3.4 Per-Dimension Discretization: Finite Fields and Discrete Rings

The discussion above reduces dimensions (low rank, sparsity, covers). Another route is **reducing the value space along a single dimension**: if a dimension's data lie on a discrete set of points (quantized weights, discrete features, finite states), there is no need to parameterize it over the whole real line $\mathbb{R}$; a finite field $\mathbb{F}_q$ or a discrete ring $\mathbb{Z}/n\mathbb{Z}$ suffices.

- quantization is the special case: restrict continuous values to $2^b$ grid points;
- arithmetic becomes modular, making storage and compute cheaper;
- the price is discretization error: the model function after discretization must still approximate the original (with an error bound); otherwise it degrades to weak approximation or distortion;
- the precondition is that the dimension is intrinsically discrete or the quantization error is acceptable; otherwise systematic bias is introduced.

This replaces "continuous parameters" with a "finite alphabet", complementing the cover view: covers manage dimensions, discretization manages the alphabet size of a single dimension.

## 4. A Third Scheme: Few-Shot Teacher Fingerprint

### 4.1 Motivation: The Voiceprint Analogy

Speaker recognition extracts a speaker embedding from a few utterances and uses it for identification or conditioned generation. A language model could have an analogous mechanism: extract a "teacher fingerprint" from a few outputs, then use it to condition generation or to filter and clean a general corpus, training the student in the teacher's direction.

### 4.2 Problem Definition

Given:

- a teacher $T$ trained on an **unknown dataset** $D_T$;
- only a few outputs $O = \{(x_i, y_i)\}_{i=1}^{m}$ of $T$, with $m$ small (tens to thousands), insufficient for distillation;
- a general corpus $G$ (large) and a general model $M$.

Goal: obtain a smaller student $S$ that approximates $T$ on the application range $R$ (strongly or weakly), or first use the fingerprint to classify and clean $G$.

Key difficulty: $O$ is only a projection of $T$ onto some input distribution and may expose only part of its behavior; the fingerprint may capture the prompts and topics rather than the teacher itself.

### 4.3 Fingerprint Extraction

Usable fingerprint signals:

- mean and covariance of output embeddings (style, length, structure);
- token distribution, formatting, refusal patterns, reasoning style;
- a discriminator $C$ trained to distinguish "teacher outputs" from "general-model outputs", whose score measures fingerprint strength;
- perplexity / likelihood-ratio features: relative likelihood of teacher outputs under candidate models.

Confounders to control:

- input distribution: if the prompts in $O$ are narrow, the fingerprint may just be "this topic";
- sampling parameters: temperature, top-$p$, and length limits all change the output distribution;
- prompt and system messages: may be mistaken for teacher traits.

Controls: generate comparison outputs from the same prompt distribution; stratify $O$ by topic/length/difficulty; report fingerprint stability on held-out prompts.

### 4.4 Efficient Sampling: Breadth, Densification, and Curvature

Fingerprint quality depends on which regions of the teacher's behavior the samples cover. Sampling can be one-shot or active: each round uses the samples so far to choose the next queries. With few queries, sampling should satisfy two things at once:

1. **Breadth**: cover different topics, languages, lengths, and difficulties, so the fingerprint does not reflect only one kind of prompt;
2. **Densification**: increase sampling density in the domain that needs specialization (the target application or the teacher's strength) to obtain detail.

A geometric intuition: view the sampled input-output embeddings as a point cloud and fill it with edges, faces, and higher-dimensional simplices to form a complex approximating the data manifold. The manifold's curvature determines the local sampling density that should be expected:

- **positive-curvature** regions (e.g., a sphere) place points closer together, neighborhoods close up quickly, and a few points determine the local shape;
- **negative-curvature** regions (e.g., hyperbolic space) expand neighborhoods exponentially, requiring more neighbors to pin down the local structure.

One can therefore weight sampling by the deviation between the sampled distribution and the curvature expectation:

- upweight regions that violate the relation above: too sparse where curvature is positive, or too few neighbors where curvature is negative;
- downweight regions already satisfied, to avoid redundant sampling.

Two implementation routes:

- **weighted sampling**: estimate local density and curvature proxies (Ollivier-Ricci or Forman-Ricci) on a kNN graph, convert the deviation into sampling probabilities, and draw prompts accordingly in the next round;
- **Ricci flow heuristic**: run discrete Ricci flow on the complex to adjust edge weights and equalize curvature; locations where curvature remains extreme or metric distortion is large become the next round's priority sampling locations.

Caveat: curvature estimated from few points is noisy, and Ricci flow on point clouds is not cheap; this is a heuristic. First verify on a small scale whether "curvature-deviation weighting" saves more queries than uniform/stratified sampling before committing to Ricci flow.

### 4.5 Data Selection and Training (Hard Selection)

A feasible hard-selection pipeline:

```
φ ← Fingerprint(O)                    # output embeddings + discriminator score
for g in G:
    s(g) ← score(g; φ)                # similarity to the fingerprint
G_T ← top-q(G, s)                     # teacher-like general data
S ← train(S0, G_T ∪ anchors)          # pre-training / post-training
validate S on held-out O'
```

Here anchors are a small set of human-confirmed data that prevent selection bias. Training can also add a term pulling the student's outputs toward $\phi$ in embedding space.

### 4.6 Cleaning Scheme 1: Energy-Model Weighting

In contrast to the hard selection of 4.5, this is a soft-weighting scheme: instead of deleting data, assign every general-data item a weight so that all data participate in training:

- build an energy function $E_\phi(g)$ from the fingerprint, e.g. the negative log-likelihood $-\log p_\phi(g)$ or the distance to the fingerprint cluster center;
- set weights $w(g) = \exp\big(-\beta E_\phi(g)\big)$ (or a softmax over relative ranks) and normalize them to $\tilde w(g)$;
- the training objective becomes the weighted loss

$$
\mathcal{L}(\theta) = \sum_{g \in G} \tilde w(g)\, \ell(g; \theta)
$$

Data near the fingerprint gain weight; far data are down-weighted but never fully discarded.

Pros:

- no hard threshold; more stable than top-$q$ selection when data are scarce;
- preserves diversity; borderline samples still participate at low weight;
- consistent with importance weighting / density-ratio estimation: the ideal weight is $w(g) \propto p_T(g)/p_G(g)$; an energy model gives an unnormalized density, and the partition function cancels under normalization.

Risks:

- high-dimensional energy estimation is hard, and energy models train unstably;
- **weight collapse**: a few samples dominate, the effective sample size drops, which is equivalent to training on a small subset;
- the temperature $\beta$ needs calibration; monitor the effective sample size

$$
\mathrm{ESS} = \frac{(\sum_g w(g))^2}{\sum_g w(g)^2}
$$

and apply weight clipping and caps;
- if the fingerprint estimate is biased, out-of-distribution samples are systematically down-weighted, i.e. useful data is systematically dropped.

Engineering advice: first verify on a small scale that the energy ranking agrees with top-$q$ selection; monitor ESS and coverage; if needed, mix the weights with uniform weights ($\tilde w \leftarrow (1-\lambda)\tilde w + \lambda$) to avoid overfitting the fingerprint.

### 4.7 Two Modes of Use

- **Conditioning**: feed the fingerprint vector $\phi$ as a conditioning input (like a speaker embedding), directly influencing the output distribution;
- **Data selection**: score the general corpus with $\phi$, select the teacher-like subset, and train the student on it.

Conditioning is closer to the voiceprint analogy but requires a model that supports conditional injection; data selection is easier to deploy but depends on teacher-like data actually existing in the corpus.

## 5. Relation to Strong/Weak Compression

- Fingerprint methods usually provide only **weak approximation**: they match distribution and style, not pointwise outputs;
- strong compression becomes possible only when the fingerprint is used as a soft label and the teacher is queried on many in-distribution inputs;
- strong compression requires a finite input range, a clear metric, and controlled error; weak compression allows top-$k$ agreement or semantic agreement.

## 6. Evaluation

| Dimension | Metric | Description |
| --- | --- | --- |
| Fidelity (strong) | pointwise agreement, logit distance, top-1 agreement | requires an explicit tolerance |
| Fidelity (weak) | top-$k$ agreement, semantic similarity, downstream metrics | task-dependent |
| Compression ratio | parameter/bit ratio | compare at equal fidelity |
| Data efficiency | number of teacher outputs $m$ needed | lower is better |
| Selection quality | precision/recall of selected data | verifiable if $D_T$ is known |
| Robustness | prompt/topic/adversarial changes | is the fingerprint stable |

Key experiments:

- **E1**: few-shot fingerprint vs random selection vs full distillation, comparing fidelity and data volume;
- **E2**: conditioning vs data selection, comparing implementation difficulty and effect;
- **E3**: after controlling the prompt distribution, can the fingerprint still identify the teacher;
- **E4**: compression-ratio vs fidelity curve;
- **E5**: whether fingerprint-selected data is really teacher-like (checked on held-out data).

## 7. Risks and Limitations

- **Identifiability**: a few outputs may correspond to many teachers; the fingerprint need not be unique;
- **Confounding**: prompts, topics, and sampling parameters contaminate the fingerprint;
- **Selection bias**: selected data may only be "same topic", not "same teacher";
- **Unattainability of strong approximation**: pointwise agreement on continuous inputs is usually impossible;
- **Legal and ethical**: extracting a teacher's behavior may involve model stealing, data licensing, and copyright; fingerprints could also enable unauthorized replication;
- **Fingerprint ≠ watermark**: a watermark is a deliberately embedded signal, while a fingerprint is a statistical property of the behavior distribution, detected differently.

## 8. Related Work

- Knowledge distillation: Hinton et al. (2015), Kim & Rush (2016);
- Quantization: Jacob et al. (2018), GPTQ (Frantar et al., 2023), AWQ (Lin et al., 2024), SmoothQuant (Xiao et al., 2023);
- Pruning: Han et al. (2015), SparseGPT (Frantar & Alistarh, 2023);
- Dataset distillation: Wang et al. (2020);
- Data selection: DoReMi (Xie et al., 2023), DSIR (Xie et al., 2023);
- Model extraction and fingerprinting: Tramèr et al. (2016), Adi et al. (2018), Maini et al. (2021);
- Voiceprints and speaker embeddings: Snyder et al. (2018);
- Watermarking: Kirchenbauer et al. (2023);
- Energy models and importance weighting: LeCun et al. (2006), Du & Mordatch (2019), Sugiyama et al. (2012);
- Discrete curvature and Ricci flow: Ollivier (2009), Forman (2003), Ni et al. (2019).

## 9. Roadmap

| Version | Goal | Criterion |
| --- | --- | --- |
| v0.1 | strong/weak fidelity metrics | reproducible metrics |
| v0.2 | few-shot fingerprint prototype | fingerprint stable on held-out prompts |
| v0.3 | data selection + student training | beats random selection with few samples |
| v0.4 | conditioning fingerprint | conditional injection changes outputs controllably |
| v1.0 | full report | compression ratio, data efficiency, robustness |

## 10. TODO

- [ ] Define a sampling protocol for the "application input range"
- [ ] Build few-shot teacher output sets
- [ ] Implement the fingerprint discriminator
- [ ] Compare conditioning vs data selection
- [ ] Design cleaning scheme 2 (hard filtering, curriculum weighting, etc.)
- [ ] Design curvature-driven sampling strategies
- [ ] Assess legal and ethical boundaries

## 11. Glossary

| Term | Meaning |
| --- | --- |
| Strong-approximation compression | pointwise (or within-tolerance) agreement on the input range |
| Weak-approximation compression | semantic/effective agreement, outputs may differ |
| Teacher fingerprint | statistical behavior features extracted from a few outputs |
| Data selection | filtering a teacher-like subset from a general corpus by fingerprint |
| Conditioning fingerprint | using the fingerprint as a conditioning input to influence generation |

## 12. References

1. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
2. Kim, Y., & Rush, A. M. (2016). Sequence-Level Knowledge Distillation. *EMNLP 2016*.
3. Jacob, B., Kligys, S., Chen, B., et al. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. *CVPR 2018*.
4. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. *ICLR 2023*.
5. Lin, J., Tang, J., Tang, H., et al. (2024). AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. *MLSys 2024*.
6. Xiao, G., Lin, J., Seznec, M., et al. (2023). SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. *ICML 2023*.
7. Han, S., Mao, H., & Dally, W. J. (2015). Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding. *ICLR 2016*.
8. Frantar, E., & Alistarh, D. (2023). SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot. *ICML 2023*.
9. Wang, T., Zhu, J.-Y., Torralba, A., & Efros, A. A. (2020). Dataset Distillation. arXiv:1811.10959.
10. Xie, S. M., Pham, H., Dong, X., et al. (2023). DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining. *NeurIPS 2023*.
11. Xie, S. M., Santurkar, S., Ma, T., & Liang, P. (2023). Data Selection for Language Models via Importance Resampling. *NeurIPS 2023*.
12. Tramèr, F., Zhang, F., Juels, A., Reiter, M. K., & Ristenpart, T. (2016). Stealing Machine Learning Models via Prediction APIs. *USENIX Security 2016*.
13. Adi, Y., Baum, C., Cisse, M., Pinkas, B., & Keshet, J. (2018). Turning Your Weakness Into a Strength: Watermarking Deep Neural Networks by Backdooring. *USENIX Security 2018*.
14. Maini, P., Yaghini, M., & Papernot, N. (2021). Dataset Inference: Ownership Resolution in Machine Learning. *ICLR 2021*.
15. Snyder, D., Garcia-Romero, D., Sell, G., Povey, D., & Khudanpur, S. (2018). X-Vectors: Robust DNN Embeddings for Speaker Recognition. *ICASSP 2018*.
16. Kirchenbauer, J., Geiping, J., Wen, Y., et al. (2023). A Watermark for Large Language Models. *ICML 2023*.
17. LeCun, Y., Chopra, S., Hadsell, R., Ranzato, M., & Huang, F. (2006). A Tutorial on Energy-Based Learning. In *Predicting Structured Data*. MIT Press.
18. Du, Y., & Mordatch, I. (2019). Implicit Generation and Modeling with Energy Based Models. *NeurIPS 2019*.
19. Sugiyama, M., Suzuki, T., & Kanamori, T. (2012). *Density Ratio Estimation in Machine Learning*. Cambridge University Press.
20. Ollivier, Y. (2009). Ricci Curvature of Markov Chains on Metric Spaces. *Journal of Functional Analysis*, 256(3).
21. Forman, R. (2003). Bochner's Method for Cell Complexes and Combinatorial Ricci Curvature. *Discrete & Computational Geometry*, 29(3).
22. Ni, C.-C., Lin, Y.-Y., Luo, F., & Gao, J. (2019). Community Detection on Networks with Ricci Flow. *Scientific Reports*, 9.

## 13. Changelog

| Date | Change |
| --- | --- |
| 2026-11-29 | First draft: strong/weak approximation definitions, existing schemes, the unused-space observation, the few-shot teacher fingerprint scheme, and evaluation |
| 2026-11-29 | v1.1: added 3.2–3.4 on the MoE cover explanation, the low-dimensional output distribution, and per-dimension discretization (finite fields/discrete rings) |
| 2026-11-29 | v1.2: added 2.5 comparing the original information of distillation, quantization, and fingerprinting |
| 2026-11-29 | v1.3: added cleaning scheme 1 (energy-model weighting) and references on energy models and importance weighting |
| 2026-11-29 | v1.4: added 4.4 efficient sampling (breadth, densification, curvature weighting, Ricci flow), renumbered 4.4–4.6 to 4.5–4.7; added discrete-curvature references |
| 2026-11-30 | Review: "complete" made a relative statement; MoE cover marked as an analogy; 4.5/4.6 marked as parallel hard-selection and soft-weighting schemes; 4.4 notes active sampling |
