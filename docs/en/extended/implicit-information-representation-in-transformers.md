# Implicit Information Representation in Transformers (Extended)

> Stage: **In Progress** (~8 pages) · Status: **WIP** · Last updated: 2026-11-28
> Language: [中文](../../扩展中途版/Transformer的隐式信息表示.md) · English

## 1. Observation: Same Structure, Diverging Semantics

Consider three sentences:

- I am a cat.
- I am a doctor.
- I am a driver.

Their syntactic structure is identical (the template "I am + noun"), yet semantically the latter two are much closer: doctor and driver are **professions**, while cat is a **species**.

If the KV projection of a Transformer really encodes semantic structure, one may conjecture:

- "I am a doctor" and "I am a driver" have **more similar shapes** under the KV projection;
- "I am a cat" is only partially similar to them (similar structure, distant semantics);
- unrelated sentences do not share this shape at all.

Here "shape" is not an absolute coordinate but the **relative configuration** of a sentence's representation in KV space: angles, distances, and subspace structure between token vectors. It should be invariant under rotation and translation.

## 2. KV Projections and "Shape"

### 2.1 KV Projections

Each Transformer layer (Vaswani et al., 2017) projects hidden states $X$ into keys and values:

$$
K = X W_K,\qquad V = X W_V
$$

A sentence thus yields a set of key vectors $\{k_t\}$ and a set of value vectors $\{v_t\}$. Attention is determined by their inner products, and the output is a weighted sum of values.

### 2.2 Measuring Shape

View the sentence representation as a point cloud. Its shape can be described by the centered Gram matrix:

$$
G_{ij} = \big\langle k_i - \bar{k},\; k_j - \bar{k} \big\rangle
$$

Distances between two shapes can use:

- **Procrustes distance**: orthogonal alignment followed by a Frobenius comparison;
- **principal angles** between subspaces spanned by the two point clouds;
- **CKA**: linear or kernel similarity between representations.

All of these are insensitive to a global rotation and translation, matching the intuition of "shape".

### 2.3 Conjectures

- **G1**: closer semantics ⇒ smaller KV shape distance;
- **G2**: same structure but different semantics ⇒ only partial shape similarity;
- **G3**: unrelated sentences share no stable shape.

These are directly testable with template sentences (Section 6).

## 3. Uniqueness of the Prior-Free Embedding: the Regular Simplex

### 3.1 The Prior-Free Assumption

Assume words are embedded into Euclidean space with **no prior at all**: all words are equivalent under symmetry, and no word is "naturally closer" to another.

More precisely, "prior-free" means that every permutation of the word set is realized by an isometry of the space (the embedding has the full symmetric group as its symmetry group); Theorem 1 will show that this characterizes the regular simplex uniquely.

### 3.2 Theorem and Proof

**Theorem 1** ($n \ge 2$): If $n$ words are pairwise equidistant, they must be the vertices of a regular $(n-1)$-simplex; the embedding is unique up to isometry.

**Proof**: Let the embedding be $v_1, \dots, v_n \in \mathbb{R}^d$ with all pairwise distances equal to a constant $d_0$, and centroid $\bar{v} = \frac{1}{n}\sum_i v_i$.

For any $i$, the identity

$$
\sum_{j=1}^{n} \|v_i - v_j\|^2 = n\|v_i - \bar{v}\|^2 + \sum_j \|v_j - \bar{v}\|^2
$$

holds. Since all distances are equal, the left side is $(n-1)d_0^2$, and both terms on the right are equal for all $i$; hence $\|v_i - \bar{v}\|^2$ is constant:

$$
\|v_i - \bar{v}\|^2 = \frac{(n-1)d_0^2}{2n}
$$

Therefore, for $i \ne j$,

$$
\langle v_i - \bar{v},\, v_j - \bar{v}\rangle
= \frac{s_i + s_j - d_0^2}{2}
= -\frac{d_0^2}{2n}
$$

The centered Gram matrix $G$ is thus

$$
G = \frac{d_0^2}{2} I - \frac{d_0^2}{2n} J
$$

where $J$ is the all-ones matrix. Its eigenvalues are $d_0^2/2$ (multiplicity $n-1$) and $0$ (multiplicity 1), with rank $n-1$. Hence the points lie in an $(n-1)$-dimensional affine subspace, and the Gram matrix is exactly that of a regular simplex; a Gram matrix determines the point set up to isometry. $\square$

### 3.3 Corollaries

- If the embedding is not equidistant, some pair of words is closer than another pair — this is equivalent to introducing a **prior**;
- so under "no prior", the embedding of $n$ words has essentially one choice (up to isometry): the regular simplex;
- the simplex embedding has dimension $n-1$. Reducing the dimension necessarily requires a prior (which words should be closer, which dimensions can be dropped).

## 4. The Projection Family under the Simplex Embedding

### 4.1 Setup

Take the standard simplex vertices $e_1, \dots, e_n$ (the standard basis of $\mathbb{R}^n$). A vertex subset $S \subseteq \{1, \dots, n\}$ spans the sub-simplex

$$
\operatorname{aff}(S) = \Big\{ \sum_{i \in S} \lambda_i e_i \;:\; \sum_i \lambda_i = 1 \Big\}
$$

of dimension $|S| - 1$.

### 4.2 Proposition

**Proposition 2**: Let the integer $k \ge 1$. For any two vertex subsets $S, T$ with $|S|, |T| > k+1$, there is a family of low-dimensional projections $\mathcal{F}(S, T)$ (projections into $\mathbb{R}^k$) such that:

1. for every $P \in \mathcal{F}(S, T)$, $P(\operatorname{aff}(S)) = P(\operatorname{aff}(T))$;
2. for any vertex subset $U$ with $|U| > k+1$, if $S \nsubseteq U$ and $T \nsubseteq U$, then some $P \in \mathcal{F}(S, T)$ satisfies $P(\operatorname{aff}(U)) \ne P(\operatorname{aff}(S))$.

> Note: $|S| > k+1$ ensures that projecting into $\mathbb{R}^k$ does not exceed the sub-simplex dimension and leaves enough vertices for the construction. Here "projection" means a linear map into a lower-dimensional space, not necessarily an idempotent projection. In the non-degenerate family of Proposition 2, excluding $S \subseteq U$ or $T \subseteq U$ is necessary: since $P(\operatorname{aff}(S)) = \mathbb{R}^k$, in these cases $P(\operatorname{aff}(U)) \supseteq P(\operatorname{aff}(S))$, and all images lie in $\mathbb{R}^k$, so the images must coincide (see 4.4); under degenerate projections, strict containment may be distinguishable. Also, "images coincide" here means **exact coincidence of affine images**, not the Procrustes distance or CKA similarity of §2; the proposition serves the zero-model intuition that geometric similarity is insufficient to carry semantic distinctions, and is not a direct claim about real KV shapes (see the scope caveat in §7).

### 4.3 Construction and Proof

Take the regular simplex $Q = \{q_0, \dots, q_k\}$ in $\mathbb{R}^k$ ($k+1$ vertices). For any pair of surjections

$$
\pi_S: S \to Q,\qquad \pi_T: T \to Q
$$

define a linear map $P$ by, on the standard basis,

$$
P(e_s) = q_{\pi_S(s)}\ (s \in S),\qquad
P(e_t) = q_{\pi_T(t)}\ (t \in T),
$$

with arbitrary values on vertices outside $S \cup T$ (e.g. all mapped to some $q$). Extend linearly to $\mathbb{R}^n$. All such $P$ form the family $\mathcal{F}(S, T)$.

**(1) Coinciding images**: $P(\operatorname{aff}(S))$ is the convex hull of $\{q_0, \dots, q_k\}$, i.e. $\operatorname{aff}(Q)$; likewise $P(\operatorname{aff}(T)) = \operatorname{aff}(Q)$. So the images are equal.

**(2) Distinguishing $U$**: since $S \nsubseteq U$, choose $s^* \in S \setminus U$; since $T \nsubseteq U$, choose $t^* \in T \setminus U$. Fix $q^* \in Q$ and set

$$
\pi_S(s^*) = \pi_T(t^*) = q^*,
$$

and map the remaining elements of $S$, the remaining elements of $T$, and vertices outside $S \cup T$ into $Q \setminus \{q^*\}$. This is a valid surjection: $q^*$ already has preimages $s^*, t^*$, and the other $k$ vertices are covered by $S \setminus \{s^*\}$ (at least $k+1$ elements).

Then no vertex of $U$ coming from $S$ or $T$ maps to $q^*$ (they are not $s^*, t^*$), and the remaining vertices of $U$ are also arranged to avoid $q^*$. Hence $P(\operatorname{aff}(U))$ does not contain $q^*$, while $P(\operatorname{aff}(S)) = \operatorname{aff}(Q)$ does; they differ. $\square$

### 4.4 Degenerate Case: When Containment Is Invisible

In the non-degenerate family $\mathcal{F}(S,T)$ of Proposition 2, $P(\operatorname{aff}(S)) = \operatorname{aff}(Q) = \mathbb{R}^k$. If $S \subseteq U$, then

$$
P(\operatorname{aff}(U)) \supseteq P(\operatorname{aff}(S)) = \mathbb{R}^k,
$$

and since $P(\operatorname{aff}(U)) \subseteq \mathbb{R}^k$, we get $P(\operatorname{aff}(U)) = P(\operatorname{aff}(S))$. Hence within this family, a $U$ containing $S$ cannot be distinguished, and condition 2 of Proposition 2 must exclude $S \subseteq U$.

But "containment is invisible" holds only for the non-degenerate family and does not extend to all projections. If $P(\operatorname{aff}(S))$ is a proper affine subspace of $\mathbb{R}^k$ (e.g. $|S| \le k$, or $P$ is not surjective on $\operatorname{aff}(S)$), strict containment provides a new distinguishable direction: take $u \in U \setminus S$; for vertex subsets $e_u \notin \operatorname{aff}(S)$, so there is a linear functional that is constant on $\operatorname{aff}(S)$ and takes a different value at $u$, giving

$$
P(\operatorname{aff}(U)) \supsetneq P(\operatorname{aff}(S)).
$$

This is exactly the role of "one extra point": **under degenerate projections, strict containment becomes distinguishable**. If we also require $P(\operatorname{aff}(S)) = P(\operatorname{aff}(T))$, the extra vertex must lie outside $\operatorname{aff}(S \cup T)$; otherwise its image is covered by that of $T$ and it still cannot be distinguished. In other words, the key is not "the sets are unequal" but **whether the extra vertex adds a new affine direction**.

So the accurate statement is: containment is invisible in the non-degenerate family of Proposition 2, but may be visible under degenerate projections; the earlier absolute formulation conflated the two and was wrong.

### 4.5 Implication

- in the regular simplex, any two sub-simplices can be flattened into the same shape by a family of projections, while the same non-degenerate family contains projections separating a third one (as long as it does not contain the first two);
- the symmetry is so strong that projections can "erase" any two subsets — **shape similarity alone does not constitute semantic distinction**;
- therefore the "profession shape vs species shape" observed in a Transformer can only be the result of training sculpting the symmetric simplex geometry, not something the embedding geometry provides for free.

## 5. Implications for Implicit Representations in Transformers

### 5.1 Conjecture G4: KV Shape Is an Implicit Semantic Representation

Training gradually sculpts the prior-free simplex geometry into a layered shape: profession sentences form a similar low-dimensional configuration in KV space, species sentences form another cluster. This matches the observation in Section 1.

### 5.2 Possible Training Methods

1. **Shape contrastive learning**: pull Procrustes distances between same-semantic-class sentence pairs closer, push different classes apart;
2. **Hierarchical semantic supervision**: use labels such as "species / profession / other" as a prior to guide embeddings or KV projections;
3. **Simplex initialization**: initialize word embeddings with the regular simplex (equidistant, prior-free), then let training break the symmetry;
4. **Dimensionality reduction**: reduce KV dimension while preserving shape separability (e.g. semantic triplet accuracy), choosing the dimension by performance;
5. **Shape regularization**: constrain the KV Gram matrix to encourage intra-class stability and inter-class separation.

### 5.3 Cautions

- KV shape depends on layer, attention head, and positional encoding; sentence-level shape needs a defined aggregation;
- shape similarity is not causal contribution and needs intervention experiments;
- semantic labels are themselves human priors, at odds with the "no prior" ideal.

## 6. Testable Predictions and Experiments

- **E1 template sentences**: generate a set of "I am X" sentences, measure the KV shape distance matrix, and check whether professions vs species cluster;
- **E2 layer comparison**: shallower layers may reflect structure, deeper layers semantics;
- **E3 random vs trained**: is the shape of random initialization closer to a simplex (equidistant)?
- **E4 simplex initialization**: compare with standard initialization and see whether semantic clustering improves or degrades;
- **E5 dimensionality curve**: project KV to $d'$ dimensions and measure shape-classification accuracy versus $d'$;
- **E6 shape training**: after adding a shape contrastive loss, does the distance matrix follow the semantic hierarchy?

## 7. Limitations

- **The simplex assumption is strong**: real word embeddings are shaped by data, training, and optimization, far from equidistant;
- **Boundary of the zero model**: the simplex is the zero model with minimal assumptions; a real Transformer has positional encodings, layer normalization, training, and data bias, so KV geometry can deviate substantially. Proposition 2 formalizes a geometric intuition and only shows that "shape similarity alone is insufficient to carry semantic distinctions"; it is not a claim about real KV shapes;
- **Shape is not uniquely defined**: Gram, subspace, and Procrustes measures each have biases;
- **Aggregation**: sentence-level shape depends on how tokens are pooled (mean, attention pooling, etc.);
- **Confounders**: positional encodings, layer normalization, and residuals all change the geometry;
- **Causality**: shape similarity is only correlation, and does not directly show that the model "reasons by shape".

## 8. Related Work

- Word-embedding geometry: anisotropy and cone effects (Ethayarajh, 2019; Gao et al., 2019);
- Representation similarity: CKA, Procrustes alignment, subspace methods (Kornblith et al., 2019; Schönemann, 1966);
- Equidistant codes and tight frames: regular simplices, equiangular tight frames (Strohmer & Heath, 2003; Sustik et al., 2007);
- Superposition and the linear representation hypothesis (Elhage et al., 2022; Park et al., 2023);
- Shape and symmetry in geometric deep learning (Bronstein et al., 2021).

## 9. Roadmap

| Version | Goal | Criterion |
| --- | --- | --- |
| v0.1 | Shape-measurement tooling | Procrustes / subspace distances available |
| v0.2 | Template-sentence experiment | professions vs species are shape-separable |
| v0.3 | Complete Proposition 2 | covers general $k$ and all degenerate cases |
| v0.4 | Shape contrastive training | distance matrix follows the semantic hierarchy |
| v1.0 | Full report | positive and negative results, ablations, reproducible |

## 10. TODO

- [ ] Define a standard aggregation for sentence-level KV shape
- [ ] Measure "I am X" shape distances on open models
- [ ] Check whether random initialization is nearly equidistant
- [ ] Implement a shape contrastive loss
- [ ] Generalize Proposition 2 to more general complexes

## 11. Glossary

| Term | Meaning |
| --- | --- |
| KV projection | the linear maps producing keys/values in attention |
| Shape | the geometric configuration of a representation point cloud, invariant to rotation/translation |
| Regular simplex | a simplex whose vertices are pairwise equidistant |
| Procrustes distance | minimum Frobenius distance after orthogonal alignment |
| Principal angles | the sequence of angles between two subspaces |

## 12. References

1. Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention Is All You Need. *NeurIPS 2017*.
2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Distributed Representations of Words and Phrases and their Compositionality. *NeurIPS 2013*.
3. Ethayarajh, K. (2019). How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings. *EMNLP 2019*.
4. Gao, J., He, D., Tan, X., Qin, T., Wang, L., & Liu, T.-Y. (2019). Representation Degeneration Problem in Training Natural Language Generation Models. *ICLR 2019*.
5. Kornblith, S., Norouzi, M., Lee, H., & Hinton, G. (2019). Similarity of Neural Network Representations Revisited. *ICML 2019*.
6. Schönemann, P. H. (1966). A Generalized Solution of the Orthogonal Procrustes Problem. *Psychometrika*, 31(1).
7. Strohmer, T., & Heath, R. W. (2003). Grassmannian Frames with Applications to Coding and Communication. *Applied and Computational Harmonic Analysis*, 14(3).
8. Sustik, M. A., Tropp, J. A., Dhillon, I. S., & Heath, R. W. (2007). On the Existence of Equiangular Tight Frames. *Linear Algebra and its Applications*, 426(2–3).
9. Elhage, N., Hume, T., Olsson, C., et al. (2022). Toy Models of Superposition. *Transformer Circuits Thread*.
10. Park, K., Choe, Y. J., & Veitch, V. (2023). The Linear Representation Hypothesis and the Geometry of Large Language Models. arXiv:2311.03658.
11. Bronstein, M. M., Bruna, J., Cohen, T., & Veličković, P. (2021). Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges. arXiv:2104.13478.
12. Hewitt, J., & Manning, C. D. (2019). A Structural Probe for Finding Syntax in Word Representations. *NAACL 2019*.

## 13. Changelog

| Date | Change |
| --- | --- |
| 2026-11-28 | First draft: shape observation, simplex uniqueness, the projection-family proposition, and implications for Transformers |
| 2026-11-28 | Review: formalized "prior-free" as permutation symmetry; clarified "projection" and the zero-model boundary; added references on representation geometry and coding theory |
| 2026-11-30 | Review: clarified that "images coincide" in Proposition 2 means exact coincidence of affine images, not Procrustes/CKA; fixed the construction to "at least k+1 elements" |
| 2026-12-03 | Fixed 4.4: containment is invisible only in the non-degenerate family of Proposition 2; under degenerate projections strict containment is distinguishable when the extra vertex adds a new affine direction |
