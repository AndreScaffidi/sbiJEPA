# Additive Representations for SBI: JEPA + Learned Residual Summaries

*Working plan for a short paper. Status: draft, 2026-11-23.*

## One-line pitch

Replace the hand-crafted base summary (e.g., the power spectrum) in hybrid summary statistics (Makinen et al., [2410.07548](https://arxiv.org/abs/2410.07548)) with a frozen self-supervised (JEPA) representation, then learn a small neural residual that captures the parameter information the base misses. Frame this as a general **additive-representation** pipeline in which each block's contribution to I(θ; x) can be measured.

## Core claim (stated carefully)

With a frozen base z_B, training q(θ | z_B, f_φ(x)) by NLL maximizes a lower bound on I(θ; z_B, z_S). Because I(θ; z_B) is fixed, this is equivalent to maximizing I(θ; z_S | z_B).

So "concatenate frozen features + trainable embedding + NPE" already *is* the conditional-MI objective. **The paper must not claim that as novel.** The contributions are:

1. **Additive framing via the MI chain rule.**
   I(θ; z_1, …, z_k) = Σ_i I(θ; z_i | z_<i)
   Any stack of representations (physics summary → foundation model / JEPA → learned residual) gives a measurable **information decomposition**. Each term is estimated with Barber–Agakov bounds from NPEs (cf. [2611.21158](https://arxiv.org/html/2611.21158)).
2. **A residual that truly complements the base.** Unconstrained, f_φ re-learns information already in z_B. Add a bottleneck (small dim z_S) and/or a decorrelation penalty between z_S and z_B (HSIC or cross-covariance). Benefits:
   - z_S becomes interpretable as "what the base missed";
   - z_S stays small, so the base's robustness to simulator shift carries over.
3. **The low-labelled-budget regime.** Pretrain the base on abundant unlabelled data (real observations or cheap simulations); add the residual using a small number of expensive labelled simulations. Makinen et al. found hybrids help most at small budgets.

## Method

- **Base representation z_B:** frozen. Candidates:
  - hand-crafted (power spectrum, spectrogram);
  - JEPA, either off-the-shelf pretrained or self-supervised on prior-predictive simulations;
  - stacks of these.
- **Dimension handling:** project z_B linearly down to roughly d_θ dimensions (a shallow NPE or regression head) before conditioning. JEPA features are typically hundreds of dimensions, which makes MI estimation noisy. If LeJEPA's linear identifiability holds, a linear readout loses nothing, which is a testable assumption.
- **Residual z_S = f_φ(x):** small embedding network trained jointly with the NPE head q_ψ(θ | z_B, z_S), with a bottleneck and an optional decorrelation penalty λ · HSIC(z_S, z_B).
- **Decomposition reporting:** train NPEs on z_B alone and on (z_B, z_S); report
  - I(θ; z_B), and
  - I(θ; z_S | z_B) = I(θ; z_B, z_S) − I(θ; z_B),

  with bound-tightness diagnostics.

## Experiments

### Tasks

Use high-dimensional, structured x. sbibm tasks are too low-dimensional for JEPA to be meaningful.

| Task | x | Hand-crafted base | Role |
|---|---|---|---|
| Lognormal / weak-lensing field (Makinen setup) | 2D field | Power spectrum | Headline: direct swap of the power spectrum for JEPA; reproduce their hybrid as an anchor |
| Time series (GW ringdown or full Lotka–Volterra trajectories) | 1D signal | Spectral / engineered features | Generality |
| Images or audio (lensing images or DDSP synth) | Image / waveform | Spectrogram / moments | Non-cosmology, supports the "general SBI" claim |

### Methods compared

1. Base only (frozen) + NPE head
2. End-to-end learned embedding (NPE)
3. Plain concatenation (frozen base + trainable embedding, no regularizer)
4. **Hybrid residual with complementarity regularizer (ours)**
5. Fine-tuned JEPA + NPE
6. Power-spectrum hybrid (Makinen et al.), on the field task

### Sweeps

- Simulation budget: about 10², 10³, 10⁴.
- JEPA source: off-the-shelf (domain gap) vs. self-supervised on simulations.
- Simulator / noise shift: train on one simulator or noise variant, test on another.

### Metrics

- MI lower bound (Barber–Agakov), with tightness diagnostic
- C2ST against reference posteriors, where available
- Coverage (e.g., TARP)
- Posterior bias and coverage under shift

### Key figures

1. **MI vs. simulation budget**, one line per method, one panel per task.
2. **Information decomposition:** stacked bars of I(θ; z_B) + I(θ; z_S | z_B) for each base and task. This is the novel visual.
3. **Robustness under shift:** hybrid vs. end-to-end vs. base-only.

## Risks and mitigations

- **JEPA may already be near-sufficient** (I(θ; z_S | z_B) ≈ 0) on simple fields.
  - This is still a result: it measures JEPA's sufficiency.
  - Make sure at least one task has a meaningful residual, for example small budgets combined with an off-the-shelf JEPA that has a domain gap.
- **"It's just NPE with extra inputs."** Address this head-on with the chain-rule framing, the complementarity regularizer and the decomposition measurements.
- **Noisy MI estimates with high-dimensional z_B.** Use the linear projection, report bound tightness, and repeat with seeds.
- **The residual reintroduces misspecification sensitivity.** Keep z_S small and regularized; test explicitly under shift.

## Out of scope (follow-up papers)

- *Why* JEPA works for SBI:
  - test whether the LeJEPA Gaussian-latent condition matters, by varying Gaussian vs. uniform vs. heavy-tailed priors on θ with the same simulator;
  - probe what z_S captures that JEPA misses.
- **RSBI tie-in:** use (z_B, z_S) as the Phase-1 distance space for differentiable simulators. Add a local pullback-metric conditioning term on the Jacobian of e∘s with respect to θ, to shape the gradient landscape.
- **Score-based noise models (SLIC, Legin et al. 2023)** as an exact, annealable Phase-1 likelihood for additive noise.

## Related work to cite and contrast

- Makinen et al., *Hybrid Summary Statistics* — [2410.07548](https://arxiv.org/abs/2410.07548); weak-lensing version [2407.18909](https://arxiv.org/abs/2407.18909)
- *What does self-supervision add to engineered features for stellar light curves?* — [2610.14283](https://arxiv.org/pdf/2610.14283). Closest in spirit, but the reverse direction (SSL added on top of engineered features, linear probe, not SBI).
- JEPA for reionization SBI (frozen encoder + flow matching) — [2608.26354](https://arxiv.org/html/2608.26354)
- SKATR, a self-supervised summary transformer — [2410.18899](https://arxiv.org/pdf/2410.18899)
- Akhmetzhanova, Mishra-Sharma & Dvorkin, VICReg summaries for cosmology — [2308.09751](https://arxiv.org/abs/2308.09751)
- *Summary Sufficiency in SBI via Mutual Information* — [2611.21158](https://arxiv.org/html/2611.21158)
- *Neural Estimation of Summary Statistics with Non-Asymptotic Guarantees* — [2610.13031](https://arxiv.org/pdf/2610.13031)
- *When Does LeJEPA Learn a World Model?* — [2605.26379](https://arxiv.org/html/2605.26379)
- Fearnhead & Prangle (2012), semi-automatic ABC; Chen et al. (ICLR 2021), neural approximate sufficient statistics

*Note: several 2026 references were found by search and only their abstracts were checked. Verify the details before citing, and run a full arXiv sweep before claiming novelty.*
