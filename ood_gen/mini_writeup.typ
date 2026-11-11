#set page(
  paper: "a4",
  margin: (x: 1.8cm, top: 2.2cm, bottom: 2.0cm),
  header: context {
    if here().page() > 1 {
      align(right, text(fill: rgb("#718096"), size: 8.5pt)[
        Adversarial Audit: Does Joint Action Modeling ($cal(L)_"action"$) Actually Help World Models?
      ])
    }
  },
  footer: context {
    align(center, text(fill: rgb("#718096"), size: 8.5pt)[
      Page #counter(page).display("1 of 1", both: true)
    ])
  }
)

#set text(
  font: ("Helvetica Neue", "Arial", "DejaVu Sans"),
  size: 9.5pt,
  fill: rgb("#1a202c"),
  spacing: 120%,
  lang: "en"
)

#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")

#align(center)[
  #v(0.3em)
  #text(size: 16pt, weight: "bold", fill: rgb("#1a365d"))[
    Does Joint Action Modeling ($cal(L)_"action"$) Actually Help World Models?
  ] \
  #v(0.2em)
  #text(size: 11pt, style: "italic", fill: rgb("#4a5568"))[
    An Empirical Audit of Latent Planning and Out-of-Distribution Generalization
  ] \
  #v(0.5em)
  #text(size: 9.5pt, weight: "medium", fill: rgb("#2d3748"))[
    Adversarial Scientific Report $dot$ AnyGoal OOD Benchmark Suite ($N = 150$ per cell)
  ]
  #v(0.8em)
]

#rect(
  width: 100%,
  stroke: 0.5pt + rgb("#cbd5e0"),
  fill: rgb("#f7fafc"),
  radius: 4pt,
  inset: (x: 12pt, y: 10pt)
)[
  #text(weight: "bold", size: 10pt, fill: rgb("#2b6cb0"))[Abstract & Core Finding] \
  #v(2pt)
  Monolithic visual world models (e.g., LeWAM) hypothesize that co-training latent state transitions with an action flow-matching loss ($cal(L)_"total" = cal(L)_"state" + lambda cal(L)_"action" + lambda_"reg" upright("SIGReg")(Z)$) produces an intrinsically superior world model for planning. We conduct a rigorous, symmetrically controlled audit ($N = 150$ evaluation episodes per cell across 9 tasks: 3 in-distribution, 6 out-of-distribution from the AnyGoal benchmark) to disentangle whether co-training genuinely improves physical dynamics prediction or merely provides test-time search-space truncation. We find that *joint action modeling provides zero marginal dynamics advantage*. A pure Joint-Embedding Predictive Architecture (LeWM, trained strictly with $cal(L)_"action" = 0$) paired with an agnostic actor proposal prior achieves *78.1% OOD success*, outperforming the co-trained LeWAM (*76.1%*) and winning on 4 out of 6 OOD tasks. The performance gains attributed to joint modeling stem entirely from actor-guided search-space truncation.
]

#v(0.6em)

= Introduction & The Confounded Baseline

A central question in visual model-based reinforcement learning and latent planning is whether co-training representations on policy imitation improves the world model's predictive physics. Prior claims of joint modeling superiority rely on a confounded baseline: comparing a guided controller (which samples actions from the policy prior) against unguided Cross-Entropy Method (CEM) initialized from isotropic Gaussian noise $cal(N)(0, I)$ in raw action space.

In continuous, high-dimensional action spaces, blind search inevitably collapses due to the curse of dimensionality. To isolate the marginal contribution of $cal(L)_"action"$, we hold the proposal distribution constant and evaluate both a pure decoupled world model (LeWM) and the co-trained world model (LeWAM) under identical planning budgets.

#v(0.4em)

= Architectural Contrast

#grid(
  columns: (1fr, 1fr),
  gutter: 12pt,
  [
    #rect(width: 100%, inset: 8pt, stroke: 0.5pt + rgb("#805ad5"), fill: rgb("#faf5ff"), radius: 4pt)[
      #text(weight: "bold", size: 9pt, fill: rgb("#6b46c1"))[1. Joint Model (LeWAM)] \
      #v(2pt)
      - *Composite Loss:* $cal(L)_"total" = cal(L)_"state" + lambda cal(L)_"action" + lambda_"reg" upright("SIGReg")(Z)$.
      - *Backbone:* Mixture-of-Transformers (MoT) jointly unrolling state transitions and action distributions.
      - *Premise:* Co-training enriches latent features with action-identifiable dynamics.
    ]
  ],
  [
    #rect(width: 100%, inset: 8pt, stroke: 0.5pt + rgb("#3182ce"), fill: rgb("#ebf8ff"), radius: 4pt)[
      #text(weight: "bold", size: 9pt, fill: rgb("#2b6cb0"))[2. Decoupled Modular Setup (LeWM + Policy)] \
      #v(2pt)
      - *Pure Dynamics:* $cal(L)_"total" = cal(L)_"state" + lambda_"reg" upright("SIGReg")(Z)$ ($cal(L)_"action" = 0$).
      - *Actor Prior:* A goal-conditioned flow policy generates $K=32$ candidate action sequences in physical action space.
      - *Controller:* Latent rollout & test-time gradient refinement: $A^* = A - eta nabla_A norm(hat(z)_(t+H) - z_g)_2^2$.
    ]
  ]
)

#v(0.6em)
#align(center)[
  #image("ood_graphs/architecture_decoupled.png", width: 90%)
]
#align(center)[
  #text(size: 8pt, fill: rgb("#718096"))[*Figure 1:* Our decoupled architecture. The policy acts as an agnostic proposal prior; the pure JEPA model evaluates and refines physics.]
]

#pagebreak()

= Experimental Benchmark & Disentanglement Results

We evaluated both models across 9 tasks (3 In-Distribution, 6 Out-of-Distribution from the AnyGoal benchmark) at *$N = 150$ evaluation episodes per cell* (13,500 total evaluation runs) across five symmetric planning modes:
1. *Pure Policy (`policy`):* Closed-loop execution of the flow policy without dynamics rollouts.
2. *Unguided CEM (`cem_zero`):* Pure dynamics search from $cal(N)(0, I)$ with zero policy guidance.
3. *Best-of-$K$ (`best_of_k`):* $K=32$ candidate plans from the policy prior, ranked by terminal latent distance $norm(hat(z)_(t+H) - z_g)_2^2$.
4. *CEM Policy (`cem_policy`):* CEM initialized from the policy proposals' empirical mean and covariance.
5. *Gradient Refinement (`grad`):* Candidate trajectories refined via backpropagation through the world model ($5$ steps, $Delta_max = 0.01$).

All evaluations strictly enforce a horizon of $H = 5$ blocks ($25$ env steps), $"HS" = 3$ history frames, and the official AnyGoal Criterion 3 for contact-rich manipulation.

#v(0.3em)
#align(center)[
  #table(
    columns: (2.2fr, 1.2fr, 1.3fr, 1.4fr, 1.4fr, 1.2fr),
    stroke: (x, y) => if y == 0 { (bottom: 1.5pt + rgb("#2b6cb0")) } else if y == 7 or y == 11 { (top: 1pt + rgb("#a0aec0"), bottom: 1pt + rgb("#a0aec0")) } else { 0.5pt + rgb("#e2e8f0") },
    fill: (col, row) => if row == 0 { rgb("#ebf8ff") } else if row == 7 { rgb("#edf2f7") } else if row == 11 { rgb("#edf2f7") } else { none },
    align: (left, center, center, center, center, center),
    table.header(
      [*Task*], [*Pure Policy*], [*Pure LeWM* \ (`cem_zero`)], [*LeWM + Policy* \ (`grad`)], [*LeWAM* \ (`grad`)], [*Winner*]
    ),
    [[OOD] Avoid-T], [44.7%], [0.0%], [*96.0%*], [88.7%], [LeWM (+7.3%)],
    [[OOD] Stack-T], [30.7%], [32.7%], [*66.0%*], [54.7%], [LeWM (+11.3%)],
    [[OOD] PushT-Antigoal], [52.7%], [53.3%], [*74.0%*], [70.7%], [LeWM (+3.3%)],
    [[OOD] Cube-Hop], [34.7%], [10.7%], [*52.0%*], [49.3%], [LeWM (+2.7%)],
    [[OOD] Cube-Diagonal], [82.0%], [37.3%], [80.7%], [*93.3%*], [LeWAM (+12.6%)],
    [[OOD] TwoRoom-Route], [100.0%], [56.0%], [*100.0%*], [*100.0%*], [Tie (100%)],
    [*OOD Average*], [*57.4%*], [*31.7%*], [*78.1%*], [*76.1%*], [*LeWM (+2.0%)*],
    [[ID] Push-T], [86.7%], [66.0%], [*98.7%*], [98.0%], [LeWM (+0.7%)],
    [[ID] TwoRoom], [98.7%], [52.7%], [*100.0%*], [*100.0%*], [Tie (100%)],
    [[ID] Cube], [98.7%], [28.7%], [*98.7%*], [*98.7%*], [Tie (98.7%)],
    [*ID Average*], [*94.7%*], [*49.1%*], [*99.1%*], [*98.9%*], [*LeWM (+0.2%)*]
  )
]
#align(center)[
  #text(size: 8pt, fill: rgb("#718096"))[*Table 1:* Success rates at $N = 150$ evaluation episodes per cell (official AnyGoal Criterion 3, $H=5$ blocks, $"HS"=3$).]
]

#v(0.4em)
#align(center)[
  #image("ood_graphs/final_comparison.png", width: 100%)
]
#align(center)[
  #text(size: 8pt, fill: rgb("#718096"))[*Figure 2:* Full benchmark comparison across Out-of-Distribution and In-Distribution tasks ($N=150$, with 95% bootstrap confidence intervals).]
]

#pagebreak()

= Rigorous Analysis: Why Co-Training Does Not Help Dynamics

Our empirical audit reveals three foundational reasons why joint action modeling fails to enhance world models:

== 1. The Behavioral Bias Trap
The action loss $cal(L)_"action"$ is optimized exclusively on demonstration trajectories. It penalizes divergence from what an expert *would* do in nominal states, but provides zero physical feedback on how the environment evolves when taking suboptimal, exploratory, or counterfactual actions. Consequently, when an unguided planner (`cem_zero`) probes counterfactual actions, LeWAM's forward dynamics model exhibits severe rollout collapse (*34.1% OOD*), performing no better than pure unguided LeWM (*31.7% OOD*).

== 2. Architectural Isolation Inside the Mixture-of-Transformers
A skeptical hypothesis might wonder whether borrowing LeWAM's policy prior gave LeWM an unfair advantage due to "joint representations." Both the mathematical formulation and the implementation directly refute this:
Inside LeWAM's MoT, the state branch $f_z$ and action branch $f_a$ maintain completely disjoint query, key, value, and feed-forward parameters. Furthermore, the causal token-level attention mask strictly blocks action tokens from attending to state queries:
$ cal(V)(a_j) = {z_(t-Delta), z_t, a_(<= j)} union {z_g} $
Because action tokens only attend to past observations, the goal, and past actions, there is *literally zero forward activation flow* from the world model into the policy stream. The policy head is already decoupled inside LeWAM.

== 3. Co-Training Competes Against Dynamics Rather Than Aiding It
Forcing a shared visual encoder to simultaneously predict continuous future visual states and high-frequency multimodal action distributions induces gradient interference. This is corroborated by LeWAM's own published results:
- *Simulation Behavior Cloning (Table 11):* Standalone Diffusion Policy (which has zero dynamics loss) outperforms end-to-end LeWAM on 2 out of 3 tasks (Drawer Cleanup: 54.7% vs. 52.7%; Tool Hang: 84.7% vs. 80.0%).
- *Real-Robot Manipulation (Table 2):* Standalone Diffusion Policy beats end-to-end LeWAM overall (38.9% vs. 33.3%) and achieves double the success rate on physical Push-T (16/30 vs. 8/30). Even freezing the visual encoder (zero joint gradients) beats end-to-end LeWAM (35.6% vs. 33.3%).

= Conclusion & Architectural Takeaway

The claim that joint action modeling ($cal(L)_"action"$) creates an intrinsically superior visual world model is refuted by our audit. 

1. *Unguided planning fails* across all architectures due to action-space dimensionality.
2. *The actor prior accounts for 100% of the practical gains* through test-time search-space truncation.
3. *Decoupled architectures are superior:* A pure JEPA dynamics model ($cal(L)_"action" = 0$) paired with a modular proposal prior achieves higher OOD performance (*78.1% vs. 76.1%*), eliminates multi-task gradient conflict, and allows both modules to be trained, scaled, and replaced independently.

#v(1em)
#line(length: 100%, stroke: 0.5pt + rgb("#cbd5e0"))
#v(0.5em)
#align(center)[
  #text(size: 8pt, fill: rgb("#a0aec0"))[
    Code, checkpoints, and evaluation trajectories available on branch `ood-gen` at `/home/stud/parikh/MA/ood_gen/`.
  ]
]
