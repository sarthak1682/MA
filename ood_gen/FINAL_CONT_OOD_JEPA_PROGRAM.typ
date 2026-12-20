#set page(
  paper: "a4",
  margin: (x: 1.28cm, top: 1.02cm, bottom: 1.02cm),
)
#set text(
  size: 8.0pt,
  fill: rgb("#1a202c"),
  lang: "en",
)
#set par(justify: true, leading: 0.42em, spacing: 0.46em)

#align(center)[
  #text(size: 12.6pt, weight: "bold", fill: rgb("#1a365d"))[
    Tangent Gauge-Anchored JEPA: Continual Multi-Skill Learning for OOD World Models
  ] \
  #v(0.8pt)
  #text(size: 7.95pt, style: "italic", fill: rgb("#4a5568"))[
    Final Merged Research Program · Branch `cont_ood_jepa` · BN-Free, Task-ID-Free Objective Geometry + Action-Contrast OOD Verification
  ]
]

#v(1pt)
#rect(
  width: 100%,
  stroke: 0.6pt + rgb("#2b6cb0"),
  fill: rgb("#f7fafc"),
  radius: 2.5pt,
  inset: (x: 7.5pt, y: 4.6pt),
)[
  #text(weight: "bold", fill: rgb("#2b6cb0"))[Thesis & Exact Problem.]
  Single-task expert rollouts lie on a narrow manifold $cal(C)_1 subset.neq cal(C)^times$, violating action positivity (`AnyGoal`; `CWM` Thm.\ 2.2) so world models learn policy shortcuts $hat(T)(s,a) approx T^pi (s)$. Given a sequential stream $cal(D)_1 -> dots.c -> cal(D)_K$—*across skills in one arena* (Track B) or *across domains* (Track A)—can *one shared-encoder, shared-predictor* JEPA $(f_theta, g_psi)$ *(i)* preserve object *content* and smooth *geometry* on all past tasks without task IDs, and *(ii)* compose sequential skills to restore *counterfactual action-contrast accuracy* and zero-shot OOD planning (`cem_zero` & `grad`)?
]

#v(1pt)
#text(size: 8.8pt, weight: "bold", fill: rgb("#1a365d"))[1. Diagnosis: Why `LeWAM`, `MoE`, `LeWM + SADL`, `CWM`, and Vanilla `Slow SVReg` Each Fall Short]
#v(0.3pt)

- *Ruled out empirically:* *(a)* Policy co-training (`LeWAM`, $cal(L)_"act" > 0$) cuts latent erank by $>55%$ and loses to decoupled `LeWM + policy` OOD (`76.1%` vs.\ `78.1%`, $N=150$). *(b)* Factored Sparse-MoE (`mul_task`: $K=4$ slots, 4 experts) fails to beat monolithic $K=1$ (`85.5%` vs.\ `85.3%` OOD3; `Stack-T` MSE `12.86x`). *(c)* `CWM` residual reuse (`Balestriero & LeCun, Nov 2026`) requires observing $z_(t+1)$ and *provably fails at contacts* (`Push-T` block $rho in [1.49, 1.89] > 1$).
- *Root fix vs.\ patching (`Ren et al. & LeCun, 2026` vs.\ `SADL`):* `LeWM`'s `SIGReg-BN` suffers BatchNorm null-space collapse (`SADL`), warps contact manifolds into Gaussians, and drops resting objects (`Push-T` free-block $R^2 = -0.92$, `cem_zero` `60.4%`). GroupNorm (no BN projector) + one-sided `SVReg` + gated residual ($c_0 = 0.1$) eliminates BN collapse *at the root* (`87.3%` `Push-T`, `89.1%` `Cube`), yet *still fails continual multi-task OOD via three mechanisms:*
  1. *Multi-Task Static Collapse (Failure I):* Batch-level $cal(R)_"SVReg"(z_t)$ and $cal(R)_"slow"(b) = EE norm(Delta b_t)_2^2 slash (2 upright("tr") thin upright("Var")(b))$ pool variance across tasks: a static task-appearance encoder $z_t = h(e)$ ($Delta z_t equiv 0$, $upright("Cov")(h(e)) = I_d$) attains *exact global minimum* $0 + 0 + 0$ while encoding *zero* dynamics.
  2. *Static-Within-Episode Blind Spot:* Conversely, pure episode-differencing $tilde(z)_t = (z_t - z_"anc") slash sqrt(2)$ gives *zero* variance floor to static-within-episode scene geometry (`TwoRoom` doorways/walls, untouched blocks where $z_t - z_"anc" equiv 0$), pressuring all $d$ dims toward moving features unless weakly floored on $z_t$.
  3. *Continual $O(d)$ Gauge Drift & Predictor Starvation (Failure II):* `SVReg` is $O(d)$- and shift-invariant; sequential updates rotate $f_theta$ on $cal(D)_(<k)$, while tiny uniform replay starves the shared predictor $g_psi$ of rare contact transitions.

#v(1pt)
#text(size: 8.8pt, weight: "bold", fill: rgb("#1a365d"))[2. Method: Tangent Gauge-Anchored JEPA (`TG-JEPA` — Monolithic $K=1$, BN-Free, Task-ID-Free)]
#v(0.3pt)

Use one GroupNorm encoder $f_theta$ (no BN projector) + one shared AdaLN Transformer $g_psi$ ($cal(L)_"act" = 0$). Sample one random intra-episode anchor $o_"anc"$, set $Delta z_t colon.eq z_(t+1) - z_t$, $tilde(z)_t colon.eq (z_t - z_"anc") slash sqrt(2)$, and $upright("SVReg")(X) colon.eq EE_(u tilde.op bb(S)^(d-1)) [(1 - upright("std")(X u))_+^2]$:
$ hat(z)_(t+1) = z_t + c dot.o g_psi (z_(t-h:t), a_(t-h:t)), quad cal(R)_alpha (Z) colon.eq (1 - alpha) upright("SVReg")(tilde(z)_t) + alpha thin upright("SVReg")(z_t) quad (alpha = 0.1), $
$ cal(L)_(upright("TG"))(theta, psi, c) = norm(c dot.o g_psi (z_(t-h:t), a_(t-h:t)) - Delta z_t)_2^2 + lambda thin cal(R)_alpha (Z) + beta frac(EE norm(Delta z_t)_2^2, EE norm(tilde(z)_t)_2^2) + gamma norm(f_theta (o_cal(M)) - z_cal(M)^star)_2^2 . $

#grid(
  columns: (1fr, 1fr, 1fr),
  gutter: 6pt,
  rect(width: 100%, inset: 4.5pt, stroke: 0.4pt + rgb("#cbd5e0"), radius: 2pt)[
    *1. Gated Tangent + Chord Smoothness.* LayerScale $c$ ($c_0 = 0.1$) keeps resting objects cheap to carry (`Prop. A.2`); dividing $EE norm(Delta z_t)_2^2$ by *intra-episode chord energy* $EE norm(tilde(z)_t)_2^2$ damps early jitter with no `1/8` channel split and no static-distractor loophole.
  ],
  rect(width: 100%, inset: 4.5pt, stroke: 0.4pt + rgb("#cbd5e0"), radius: 2pt)[
    *2. Safeguarded `EC-SVReg` ($cal(R)_alpha$).* $(1-alpha) upright("SVReg")(tilde(z)_t)$ cancels task/scene identity *without task IDs* (blocking Failure I), while $alpha upright("SVReg")(z_t)$ ($alpha=0.1$, one-sided hinge!) floors static layout (`TwoRoom` walls) with zero bimodal Gaussian penalty.
  ],
  rect(width: 100%, inset: 4.5pt, stroke: 0.4pt + rgb("#cbd5e0"), radius: 2pt)[
    *3. Gauge-Locked & Surprise Replay.* Buffer $cal(M)$ (`1–2%` episodes, `~2k` windows) caches $z^star = f_(theta_"past")(o)$ (`<3` MB): $norm(f_theta (o) - z^star)_2^2$ locks $Q = I_d$ *without* distilling old predictor shortcuts, while *Surprise Replay* ($p_i prop norm(c dot.o g_psi - Delta z_t)_2^2$) oversamples rare contacts.
  ],
)

#v(1pt)
#text(size: 8.8pt, weight: "bold", fill: rgb("#1a365d"))[3. Concise Experiment Matrix (7 Rows $times$ 2 Tracks, $N=150$ Episodes, 3 Seeds)]
#v(0.3pt)

- *Track B (Intra-Domain OOD Skill Composition — Leave-One-Out):* *Split B1:* `Push-T` $->$ `Avoid-T` $->$ `Stack-T` $==>$ zero-shot *`PushT-Antigoal`* (pure action-positivity test, 100% visual support); *Split B2:* `Push-T` $->$ `Avoid-T` $->$ `Antigoal` $==>$ zero-shot *`Stack-T`* (novel contact recombination); plus `Cube` $->$ `Cube-Hop` $==>$ *`Cube-Diagonal`*.
- *Track A (Cross-Domain Generalist Stream):* `TwoRoom` $->$ `Push-T` $->$ `Cube` ($->$ `Insert-Peg` / `SurRoL`) evaluated on all seen ID + AnyGoal OOD tasks.

#v(0.8pt)
#table(
  columns: (0.38fr, 1.62fr, 0.78fr, 1.12fr, 0.98fr, 2.22fr),
  stroke: (x, y) => if y == 0 { (bottom: 1pt + rgb("#2b6cb0"), top: 0.8pt + rgb("#2b6cb0")) } else if y == 7 { (bottom: 0.8pt + rgb("#2b6cb0"), top: 0.4pt + rgb("#cbd5e0")) } else { 0.35pt + rgb("#e2e8f0") },
  fill: (c, r) => if r == 0 { rgb("#ebf8ff") } else if r == 7 { rgb("#f0fff4") } else { none },
  inset: (x: 3.6pt, y: 2.7pt),
  align: (center, left, center, center, center, left),
  [*\#*], [*Method Variant*], [*Predictor*], [*Regularizer*], [*Memory $cal(M)$*], [*Exact Hypothesis / Failure Mode Tested*],
  [0a], [Single-Task `LeWM` / `Slow SVReg`], [$z_(t+1)$ / $c dot.o g_psi$], [`SIGReg` / `SVReg`], [—], [Single-policy baseline: lifts ID `cem_zero`, fails OOD positivity],
  [0b], [`CWM` Residual Reuse *(0-train)*], [Offset-free], [Base ckpt], [1-step $r_(t-1)$], [Tests `2611.24778`: hindsight transport fails contact OOD ($rho > 1$)],
  [1], [Joint `LeWM` & Joint `Slow SVReg`], [$z_(t+1)$ / $c dot.o g_psi$], [Batch `SIG`/`SVReg`], [All data], [Tests Failure I: batch stats starve dynamic variance ($eta_"dyn" -> 0$)],
  [2], [Joint `Gated Tangent + EC-SVReg`], [$z_t + c dot.o g_psi$], [$cal(R)_alpha$ ($alpha in {0, 0.1}$) + ch.], [All data], [*Oracle ceiling:* checks wall/block $R^2$ ($alpha$) & multi-skill OOD gain],
  [3], [Sequential Finetune], [$z_t + c dot.o g_psi$], [$cal(R)_(0.1)$ + chord], [$emptyset$], [Tests Failure II: $O(d)$ gauge drift rotates past maps ($D_"gauge" >> 0$)],
  [4], [Experience Replay (`ER`)], [$z_t + c dot.o g_psi$], [$cal(R)_(0.1)$ + chord], [`1–2%` raw], [Matched-buffer control (no $z^star$): encoder drifts on off-buffer OOD],
  [*5*], [*`TG-JEPA` (Ours: Unif / Surprise)*], [*$z_t + c dot.o g_psi$*], [*$cal(R)_(0.1)$ + chord*], [*`1–2%` $+ z^star$*], [*Locks $O(d)$ gauge & retains contacts: matches Row 2 & beats Row 0 OOD*],
)

#v(1pt)
*Four Diagnostics:* *(1) Dynamic Share* $eta_"dyn"$ (Failure I); *(2) Content & Geometry* (`TwoRoom` wall & resting-block $R^2$, jaggedness $J$, cost-to-goal $rho$); *(3) Gauge Drift* (raw vs.\ Procrustes $min_(Q in O(d)) norm(Z_j^((k)) Q - Z_j^((j)))_F^2$); *(4) Counterfactual Action-Contrast $R^2$* on $Delta hat(z)(s, a', a) = hat(z)(s,a') - hat(z)(s,a)$ (`CWM` Tab.\ 7 shows factual MSE can drop while $Delta mu$ worsens!) + 5-step OOD/ID MSE. *(Buffer ablation: decouple `256` $z^star$ anchors vs.\ $|cal(M)| in {0.5%, 2%, 5%}$ dynamics replay.)*

#v(1pt)
#rect(width: 100%, stroke: 0.5pt + rgb("#2f855a"), fill: rgb("#f0fff4"), radius: 2pt, inset: (x: 7pt, y: 3.8pt))[
  #text(weight: "bold", fill: rgb("#276749"))[Day-1 Go / No-Go Gate (~1 GPU-day on `madeira`):]
  Run *Row 0a* vs.\ *Row 0b (`CWM`)* vs.\ *Row 2 (`Joint Oracle`, $alpha=0$ vs.\ $0.1$)* on Track B Splits B1 & B2 *first*. *Gate 1:* Verify $alpha = 0.1$ preserves `TwoRoom` wall & resting-block $R^2$. *Gate 2:* Confirm multi-skill Row 2 beats single-task Row 0a on zero-shot OOD (`Antigoal` / `Stack-T`) and action-contrast $Delta mu$ $R^2$ before launching sequential Rows 3–5.
]
