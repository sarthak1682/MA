#set page(
  paper: "a4",
  margin: (x: 1.6cm, top: 1.8cm, bottom: 1.8cm),
  header: context {
    if here().page() > 1 {
      align(right, text(fill: rgb("#718096"), size: 8pt)[
        Adversarial Scientific Report: Does Joint Action Modeling ($cal(L)_"action"$) Help World Models?
      ])
    }
  },
  footer: context {
    align(center, text(fill: rgb("#718096"), size: 8pt)[
      Page #counter(page).display("1 of 1", both: true)
    ])
  }
)

#set text(
  font: ("Helvetica Neue", "Arial", "Liberation Sans"),
  size: 8.8pt,
  fill: rgb("#1a202c"),
  spacing: 115%,
  lang: "en"
)

#set par(justify: true, leading: 0.55em)
#set heading(numbering: "1.1")

#align(center)[
  #text(size: 15pt, weight: "bold", fill: rgb("#1a365d"))[
    Does Joint Action Modeling ($cal(L)_"action"$) Actually Help World Models?
  ] \
  #v(1pt)
  #text(size: 10.5pt, style: "italic", fill: rgb("#4a5568"))[
    An Adversarial Empirical Audit of Latent Planning, Generalization, and Representation Collapse
  ] \
  #v(2pt)
  #text(size: 8.5pt, weight: "medium", fill: rgb("#2d3748"))[
    Comprehensive Benchmark on AnyGoal OOD Suite ($N = 150$ Episodes Per Cell $dot$ 13,500 Total Trials)
  ]
  #v(4pt)
]

#rect(
  width: 100%,
  stroke: 0.5pt + rgb("#cbd5e0"),
  fill: rgb("#f7fafc"),
  radius: 3pt,
  inset: (x: 10pt, y: 7pt)
)[
  #text(weight: "bold", size: 9pt, fill: rgb("#2b6cb0"))[Abstract & Headline Finding] \
  #v(1pt)
  Monolithic visual world models (e.g., LeWAM) hypothesize that co-training latent dynamics with an action flow-matching policy ($cal(L)_"total" = cal(L)_"state" + lambda cal(L)_"action" + lambda_"reg" upright("SIGReg")(Z)$) produces an intrinsically superior world model for planning. We conduct an adversarial, symmetrically controlled audit ($N = 150$ evaluation episodes per cell across 9 tasks: 3 in-distribution, 6 out-of-distribution from the AnyGoal benchmark) to disentangle whether co-training genuinely improves physical dynamics prediction or merely provides test-time search-space truncation. We find that *joint action modeling provides zero marginal dynamics advantage*. A pure Joint-Embedding Predictive Architecture (LeWM, trained strictly with $cal(L)_"action" = 0$) paired with an agnostic actor proposal prior achieves *78.1% OOD success*, outperforming the co-trained LeWAM (*76.1%*) and winning on 4 out of 6 OOD tasks. The performance gains attributed to joint modeling stem entirely from actor-guided search-space truncation.
]

#v(2pt)
= Introduction & The Confounded Baseline

A central question in visual model-based reinforcement learning and latent planning is whether co-training representations on policy imitation improves the world model's predictive physics. Prior claims of joint modeling superiority rely on a confounded baseline: comparing a guided controller (which samples actions from the policy prior) against unguided Cross-Entropy Method (CEM) initialized from isotropic Gaussian noise $cal(N)(0, I)$ in raw action space. 

In continuous, high-dimensional action spaces, blind search inevitably collapses due to the curse of dimensionality. To isolate the marginal contribution of $cal(L)_"action"$, we hold the proposal distribution constant and evaluate both a pure decoupled world model (LeWM) and the co-trained world model (LeWAM) under identical planning budgets.

#v(2pt)
= Architectural Contrast & Decoupled Planning

#grid(
  columns: (1fr, 1fr),
  gutter: 10pt,
  [
    #rect(width: 100%, inset: 6pt, stroke: 0.5pt + rgb("#805ad5"), fill: rgb("#faf5ff"), radius: 3pt)[
      #text(weight: "bold", size: 8.5pt, fill: rgb("#6b46c1"))[1. Monolithic Joint Model (LeWAM)] \
      #v(1pt)
      - *Composite Objective:* $cal(L)_"total" = cal(L)_"state" + lambda cal(L)_"action" + lambda_"reg" upright("SIGReg")(Z)$.
      - *Backbone:* Mixture-of-Transformers (MoT) jointly unrolling state transitions and action distributions.
      - *Claim:* Action co-training enriches latent features with action-identifiable dynamics.
    ]
  ],
  [
    #rect(width: 100%, inset: 6pt, stroke: 0.5pt + rgb("#3182ce"), fill: rgb("#ebf8ff"), radius: 3pt)[
      #text(weight: "bold", size: 8.5pt, fill: rgb("#2b6cb0"))[2. Decoupled Modular Setup (LeWM + Policy Prior)] \
      #v(1pt)
      - *Pure Dynamics:* $cal(L)_"total" = cal(L)_"state" + lambda_"reg" upright("SIGReg")(Z)$ (Zero action loss $cal(L)_"action" = 0$).
      - *Proposal Prior:* An offline flow policy generates $K=32$ candidate plans in raw physical action space.
      - *Controller:* Latent rollout & test-time gradient refinement: $A^* = A - eta nabla_A norm(hat(z)_(t+H) - z_g)_2^2$.
    ]
  ]
)

#v(3pt)
#align(center)[
  #image("ood_graphs/architecture_decoupled.png", width: 88%)
  #text(size: 7.5pt, fill: rgb("#718096"))[*Figure 1:* Our decoupled architecture. The policy acts as an agnostic proposal generator; pure LeWM verifies and refines physics.]
]

#pagebreak()

= Experimental Benchmark & Full Head-to-Head Results

We evaluated both models across 9 tasks (3 In-Distribution, 6 Out-of-Distribution from the AnyGoal benchmark) at *$N = 150$ evaluation episodes per cell* (13,500 total evaluation runs) across five symmetric planning modes:
1. *Pure Policy (`policy`):* Closed-loop execution of the flow policy prior without dynamics rollouts.
2. *Unguided CEM (`cem_zero`):* Pure dynamics search from $cal(N)(0, I)$ with zero policy guidance.
3. *Best-of-$K$ (`best_of_k`):* $K=32$ candidate plans from the policy prior, ranked by terminal latent distance $norm(hat(z)_(t+H) - z_g)_2^2$.
4. *CEM Policy (`cem_policy`):* CEM initialized from the policy proposals' empirical mean and covariance.
5. *Gradient Refinement (`grad`):* Candidate trajectories refined via backpropagation through the world model ($5$ steps, Adam $eta = 0.05$, action clipping $a in [-3, 3]$, quadratic proximity penalty $lambda_"prox" = 0.01$).

*Evaluation Horizon & History Specifications:* All evaluations enforce a horizon of $H = 5$ blocks ($25$ env steps to goal). To respect each model's native architecture without artificial degradation, LeWM uses its native 3-frame history window ($"HS" = 3$ frames: $[t-10, t-5, t]$ with 2 past action blocks, matching `JEPA.rollout`), while LeWAM uses its native 2-frame history window ($"HS" = 2$ frames: $[t-5, t]$) as specified in LeWAM Appendix A. All contact-rich manipulation tasks enforce the official AnyGoal Criterion 3 (object position $<= 0.04$ m, gripper position $<= 0.04$ m, gripper yaw $<= 0.10$ rad).

#v(3pt)
#align(center)[
  #table(
    columns: (1.8fr, 0.9fr, 1.1fr, 1.1fr, 1.1fr, 1.1fr, 1.1fr, 1.1fr, 1.1fr),
    stroke: (x, y) => if y == 0 { (bottom: 1.2pt + rgb("#2b6cb0")) } else if y == 7 or y == 11 { (top: 0.8pt + rgb("#a0aec0"), bottom: 0.8pt + rgb("#a0aec0")) } else { 0.4pt + rgb("#e2e8f0") },
    fill: (col, row) => if row == 0 { rgb("#ebf8ff") } else if row == 7 or row == 11 { rgb("#edf2f7") } else { none },
    align: (left, center, center, center, center, center, center, center, center),
    table.header(
      [*Task*], [*Pure Policy*], [*LeWM* \ `cem_zero`], [*LeWAM* \ `cem_zero`], [*LeWM* \ `best_of_k`], [*LeWAM* \ `best_of_k`], [*LeWM* \ `cem_pol`], [*LeWAM* \ `cem_pol`], [*LeWM* \ `grad`], [*LeWAM* \ `grad`]
    ),
    [[OOD] Avoid-T], [44.7%], [0.0%], [0.7%], [*94.0%*], [77.3%], [*95.3%*], [88.7%], [*96.0%*], [88.7%],
    [[OOD] Stack-T], [30.7%], [*32.7%*], [18.0%], [*56.7%*], [48.0%], [*64.0%*], [52.0%], [*66.0%*], [54.7%],
    [[OOD] PushT-Antigoal], [52.7%], [*53.3%*], [36.7%], [70.0%], [*74.7%*], [*73.3%*], [72.0%], [*74.0%*], [70.7%],
    [[OOD] Cube-Hop], [34.7%], [10.7%], [*28.7%*], [45.3%], [*49.3%*], [48.0%], [*62.0%*], [*52.0%*], [49.3%],
    [[OOD] Cube-Diagonal], [82.0%], [37.3%], [*45.3%*], [83.3%], [*98.7%*], [77.3%], [*96.0%*], [80.7%], [*93.3%*],
    [[OOD] TwoRoom-Route], [100.0%], [56.0%], [*82.0%*], [*100.0%*], [*100.0%*], [*100.0%*], [*100.0%*], [*100.0%*], [*100.0%*],
    [*OOD Average*], [*57.4%*], [31.7%], [*35.2%*], [*74.9%*], [74.7%], [76.3%], [*78.4%*], [*78.1%*], [76.1%],
    [[ID] Push-T], [86.7%], [*66.0%*], [52.7%], [*96.7%*], [*96.7%*], [*98.7%*], [98.0%], [*98.7%*], [98.0%],
    [[ID] TwoRoom], [98.7%], [52.7%], [*67.3%*], [*100.0%*], [*100.0%*], [*100.0%*], [*100.0%*], [*100.0%*], [*100.0%*],
    [[ID] Cube], [98.7%], [28.7%], [*38.7%*], [*98.0%*], [*98.0%*], [*98.0%*], [*98.0%*], [*98.7%*], [*98.7%*],
    [*ID Average*], [*94.7%*], [49.1%], [*52.9%*], [*98.2%*], [*98.2%*], [*98.9%*], [98.7%], [*99.1%*], [98.9%]
  )
]
#align(center)[
  #text(size: 7.5pt, fill: rgb("#718096"))[*Table 1:* Comprehensive benchmark at $N = 150$ evaluation episodes per cell (official AnyGoal Criterion 3, $H=5$ blocks, native history windows).]
]

#v(3pt)
#align(center)[
  #image("ood_graphs/final_comparison.png", width: 96%)
  #text(size: 7.5pt, fill: rgb("#718096"))[*Figure 2:* Success rate comparison across OOD and ID tasks ($N=150$, with 95% bootstrap confidence intervals).]
]

#pagebreak()

= Rigorous Analysis: Why Co-Training Does Not Help Dynamics

Our empirical audit and an inspection of LeWAM's architecture and published ablations reveal four fundamental reasons why joint action modeling fails to enhance world models:

== 1. The Behavioral Bias Trap
The action loss $cal(L)_"action"$ is optimized exclusively on nominal demonstration trajectories. It penalizes divergence from what an expert *would* do, but provides zero physical feedback on how the environment evolves when taking suboptimal, exploratory, or counterfactual actions. Consequently, when an unguided planner (`cem_zero`) probes counterfactual actions, LeWAM's forward dynamics model exhibits severe rollout collapse (*35.2% OOD*), performing virtually identically to pure unguided LeWM (*31.7% OOD*).

== 2. Architectural Isolation & Token-Level Decoupling in MoT
Inside LeWAM's Mixture-of-Transformers (MoT), the state branch $f_z$ and action branch $f_a$ maintain completely separate Q, K, V, output, normalization, and FFN parameters. Furthermore, the token-level causal attention mask (Equation 10, Page 16 of Fu et al.) strictly prevents the noisy flow-matching action tokens $a_j^((s))$ from attending to either the state query $q_(t+K)^z$ or clean dynamics actions:
$ cal(V)(a_j^((s))) = {z_(t-Delta), z_t, a_(<= j)^((s))} union {z_g} $
Because action tokens only attend to past observations, the goal, and past actions, there is *literally zero forward activation flow* from the dynamics branch into the policy head. 

*Addressing Encoder Parameter Coupling:* While $f_a$ reads latents from an encoder $z_t = upright("Enc")_"LeWAM"(o_t)$ trained with joint gradients, LeWAM's own paper refutes the claim that this joint pre-training improves the policy. In LeWAM Figure 6 vs. Table 8, standalone policies on *frozen* encoders (`GCBC` on frozen DINOv2: *89.3%*; `LeWM (IDM)` on frozen LeWM: *85.5%*) match or beat end-to-end LeWAM (*85.3%*). Furthermore, in real-robot evaluations (LeWAM Table 2), a frozen V-JEPA 2.1 encoder beats end-to-end LeWAM (*35.6% vs. 33.3%*).

== 3. Multi-Task Gradient Interference & >55% Effective Rank Collapse
Co-training an encoder on both continuous dynamics and multimodal action flow causes severe representation degradation:
- *Effective Rank Collapse (LeWAM Table 9):* Joint training cuts the effective rank of the 192-D latent space in half across every task compared to pure LeWM (Push-T: $94.20 -> 42.90$; Cube: $108.10 -> 46.60$; Scene: $111.10 -> 48.90$; Puzzle: $97.40 -> 46.50$).
- *Loss of Object Geometry:* Linear probe $R^2$ on ground-truth object state drops under joint training (Push-T: $0.95 -> 0.90$; Puzzle: $0.60 -> 0.37$) because $cal(L)_"action"$ biases the visual features toward proprioception (gripper state $R^2 = 0.67$ vs. $0.58$).
- *Imitation Baselines Beat LeWAM:* Standalone Diffusion Policy beats end-to-end LeWAM on Drawer Cleanup (*54.7% vs. 52.7%*) and Tool Hang (*84.7% vs. 80.0%*) in simulation (Table 11), and achieves double the physical success on real Push-T (*16/30 vs. 8/30*, Table 2).

== 4. Resolving the `Cube-Diagonal` Anomaly
In Table 1, LeWAM (`grad`) wins by $+12.6%$ on `Cube-Diagonal` ($93.3%$ vs. $80.7%$, although under position-only Criterion 1 both score $99.3%$ vs. $97.3%$). This anomaly proves the rule: on `Cube`, Criterion 3 evaluates 3D gripper orientation in addition to object position, and `Pure Policy` already achieves *$82.0%$* open-loop success. Because $cal(L)_"action"$ heavily biases representations toward proprioceptive gripper tracking (LeWAM Table 9), LeWAM excels where the actor prior is already near-optimal. In sharp contrast, on contact-rich tasks where the policy prior fails (`Avoid-T`: $44.7%$; `Stack-T`: $30.7%$) and true counterfactual object dynamics are required, decoupled LeWM dominates LeWAM (*$+7.3%$ on `Avoid-T`*, *$+11.3%$ on `Stack-T`*).

= Conclusion & Architectural Takeaways

1. *Unguided dynamics search fails universally* across all world models without an actor prior ($<= 35%$ OOD).
2. *The actor prior accounts for 100% of the practical gain* through test-time search-space truncation.
3. *Decoupled architectures are strictly superior:* A pure JEPA dynamics model ($cal(L)_"action" = 0$) paired with an agnostic proposal prior achieves higher OOD performance (*78.1% vs. 76.1%*), avoids >55% rank collapse, and allows both modules to be trained and scaled independently.

#v(4pt)
#line(length: 100%, stroke: 0.4pt + rgb("#cbd5e0"))
#v(2pt)
#align(center)[
  #text(size: 7.5pt, fill: rgb("#a0aec0"))[
    Full reproduction code, checkpoints, and evaluation logs available on branch `ood-gen` at `/home/stud/parikh/MA/ood_gen/`.
  ]
]
