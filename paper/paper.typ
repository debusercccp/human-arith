#set document(title: "Where Does the Model Do the Arithmetic?")
#set page(paper: "a4", margin: (x: 2.1cm, y: 2.2cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true, leading: 0.58em)
#set heading(numbering: "1.1")
#show heading: set block(above: 1.2em, below: 0.6em)
#show heading.where(level: 1): set text(size: 11.5pt)
#show raw: set text(size: 9pt)
#show figure.caption: set text(size: 8.5pt)
#set figure(gap: 0.6em)
#show table: set text(size: 8.5pt)

#align(center)[
  #text(size: 16pt, weight: "bold")[Where Does the Model Do the Arithmetic?]
  #v(0.15em)
  #text(size: 12pt)[Human-Style Reasoning Traces, Latent Computation and\ Faithfulness in a Tiny Transformer]
  #v(0.6em)
  #text(size: 10pt)[debusercccp]
  #v(0.1em)
  #text(size: 9pt)[Independent researcher · #link("https://github.com/debusercccp/human-arith")[github.com/debusercccp/human-arith]]
  #v(0.2em)
  #text(size: 9pt, style: "italic")[December 2026]
]

#v(0.6em)
#block(inset: (x: 1.2cm))[
  #set par(justify: true)
  #text(weight: "bold")[Abstract.]
  We train a 0.8M-parameter character-level transformer to add two numbers in
  $[0, 99]$ under five supervision formats: the bare answer (`direct`) and four
  written "reasoning traces" modelled on strategies taught to children: place-value
  decomposition (`split`), making ten on the number line (`jump`), compensation
  (`comp`) and a random mixture of the three (`mixed`). With 8 seeds per strategy
  and exact permutation tests (Holm-corrected) we find that (i) with 7,200
  training problems, traces do not improve accuracy, and the sequential
  ones slightly but reliably hurt it (99.8% for `direct` vs 98.6% for `comp`);
  (ii) linear probes show that only the `direct` model encodes the carry before
  it starts writing (90% vs. 57–68% for trace models, chance 55%), so trace
  models compute _in_ the trace rather than ahead of it; (iii) a causal
  intervention that corrupts the last trace step reveals that faithfulness
  depends strongly on the trace's shape: `jump`, `mixed` and `comp`
  models copy the corrupted value 69–88% of the time, whereas `split` models
  almost never do (1.3%) even though they demonstrably have not
  computed the answer before writing the trace. In unperturbed generation, all trace models
  are almost perfectly consistent (answer = last step), so this difference is
  invisible without intervention.
]

= Introduction

Chain-of-thought (CoT) traces @nye2021 @wei2022 are often read as an explanation of how a model
reaches its answer. Two questions are entangled in that reading: whether the
computation actually _happens in_ the trace (rather than being performed
silently and then narrated), and whether the final answer _causally depends_ on
what the trace says, i.e. whether the trace is faithful @jacovi2020. Large models make both questions hard to
study @turpin2023 @lanham2023, because the task, the trace format and the training data are not under
control.

We study them in a setting where everything is under control: two-digit
addition, a tiny transformer trained from scratch, and five supervision
formats that differ _only_ in the trace written between the prompt and the
answer. Addition is attractive because its key intermediate variable, the
carry from the units column, is known exactly, and because human
pedagogy offers several qualitatively different written strategies for it.

We ask three questions:
+ *Do traces help?* Does supervising a human-style trace improve test accuracy over the bare answer?
+ *Where is the computation?* Is the carry linearly decodable from the residual stream _before_ the model writes anything?
+ *Is the trace faithful?* If we corrupt the last step of the trace, does the answer follow the trace or the truth?

*Related work.* Writing out intermediate steps improves multi-step computation
in language models, whether the steps are trained as a scratchpad @nye2021 or
elicited by prompting @wei2022. Whether such steps reflect the process that
actually produces the answer is a separate property @jacovi2020: CoT
explanations can rationalise answers driven by input features they never
mention @turpin2023, and the extent to which an answer changes when its CoT is
truncated or corrupted varies widely across tasks and model sizes
@lanham2023. Our intervention is a minimal version of the latter test.
Conversely, transformers can exploit extra tokens that carry no visible
content at all @pfau2024, so the presence of a trace does not by itself
locate the computation. Closest to our setting,
#cite(<lee2024>, form: "prose") train small transformers from scratch on
addition and show that the target format, including detailed scratchpads,
strongly affects accuracy and sample efficiency, and
#cite(<quirke2024>, form: "prose") reverse-engineer how a one-layer
transformer splits multi-digit addition into parallel per-digit computations.
Our trace formats follow the mental strategies for two-digit addition studied
in Dutch mathematics education, where the place-value strategy ("1010", our
`split`) is contrasted with counting on by tens from the first operand
("N10", our `jump`) @beishuizen1993, typically supported by the empty number
line @klein1998. To locate the carry we use linear probes @alain2016, with
the usual caveats about what a probe can and cannot show @belinkov2022.

= Setup

== Task and trace formats

Every example is the string `a+b|` followed by a completion `TRACE>c$`, where
`;` separates trace steps, `>` introduces the answer $c = a+b$ and `$` ends
the sequence. Operands range over $[0, 99]$ (10,000 problems). @tab:strategies
shows the five formats.

#figure(
  placement: auto,
  table(
    columns: (auto, auto, auto),
    stroke: none,
    table.hline(),
    table.header([*strategy*], [`47+36`], [`13+8`]),
    table.hline(stroke: 0.5pt),
    [`direct`], [`>83`], [`>21`],
    [`split`], [`40+30=70;7+6=13;70+13=83>83`], [`10+0=10;3+8=11;10+11=21>21`],
    [`jump`], [`47+30=77;77+3=80;80+3=83>83`], [`13+7=20;20+1=21>21`],
    [`comp`], [`47+40=87;87-4=83>83`], [`13+10=23;23-2=21>21`],
    [`mixed`], table.cell(colspan: 2)[one of `split` / `jump` / `comp`, sampled uniformly per example],
    table.hline(),
  ),
  caption: [Trace formats. `split` adds tens and units separately and then combines
  them; `jump` adds the tens of $b$ and then the units, bridging through the next
  multiple of ten when needed ("making ten"); `comp` rounds $b$ up to the next ten
  and subtracts the excess (only when the units digit of $b$ is $>= 6$, otherwise
  it falls back to `jump`: 41% of test problems use compensation). Mean trace
  lengths: 3.0 / 2.2 / 1.9 steps for split / jump / comp.],
) <tab:strategies>

== Model and training

A decoder-only transformer @vaswani2017 (4 layers, $d = 128$, 4 heads, MLP ratio 4,
learned absolute position embeddings, pre-LayerNorm @xiong2020, 0.80M parameters, vocabulary
of 18 characters, context 41). The loss is next-token cross-entropy on the
completion only (teacher forcing). AdamW @loshchilov2019 (lr $10^(-3)$, weight decay 0.1),
one-cycle schedule @smith2019 over at most 3,000 steps, batch 128, gradient clipping 1.0.

The 10,000 problems are split once (fixed seed) into 8,000 train and 2,000
test; 800 train problems are held out for validation. *The split is identical
for every strategy and seed*, so all models are tested on the same unseen
problems. Training uses early stopping: validation accuracy (free greedy
generation) is measured every 200 steps, training stops after 3 evaluations
without improvement, and the best checkpoint is kept. We train 8 seeds for each of the 5
strategies (40 models). Each run takes 1.5–2.5 minutes on a laptop GPU.

== Measurements

/ Accuracy: the answer after `>` equals $a+b$, under free greedy generation on the 2,000 test problems.
/ Trace correctness: every step `x±y=z` of the generated trace is arithmetically true.
/ Carry probe: a linear classifier @alain2016 on the residual stream at the `|` token (before the model writes anything), predicting whether the units digits sum to $>= 10$. One probe per layer (embeddings + 4 blocks), fit on training problems with the canonical sequence, evaluated on test problems; we report the best layer. The majority-class baseline is *0.553* (44.7% of test problems carry).
/ Units-sum probe: same, for $a mod 10 + b mod 10$ (19 classes, majority baseline *0.105*).
/ Follow rate: we feed the canonical trace with the result of its _last_ step increased by one (e.g. `…;80+3=84>`) and let the model write the answer. The follow rate is the fraction of answers equal to the corrupted value rather than the true sum (first 1,000 test problems; `mixed` models receive `jump` traces). This is a minimal form of the "adding mistakes" test of #cite(<lanham2023>, form: "prose").
/ Best step: the step selected by early stopping, a proxy for learning speed.

Each metric is averaged over the 8 seeds of each strategy. Strategies are compared pairwise with an
exact two-sided permutation test on the difference in means, and $p$-values
are Holm-corrected @holm1979 within each metric. We call a difference significant when
$p_"Holm" < 0.05$. With 8 vs 8 seeds the smallest attainable raw
$p$ is $2 slash binom(16, 8) approx 1.6 dot 10^(-4)$.

= Results

#figure(
  image("fig_main.svg", width: 100%),
  caption: [Each dot is one seed; bars are means. (a) Test accuracy. (b, c) Best-layer
  linear-probe accuracy at the `|` token, before any output; dotted lines are
  majority-class baselines.],
) <fig:main>

#figure(
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    table.hline(),
    table.header([*metric*], [`direct`], [`split`], [`jump`], [`comp`], [`mixed`]),
    table.hline(stroke: 0.5pt),
    [test accuracy], [*.9977*], [*.9973*], [.9919], [.9858], [.9938],
    [trace correct], [–], [*.9974*], [.9943], [.9882], [.9949],
    [carry probe at `|` (chance .553)], [*.896*], [.641], [.565], [.681], [.644],
    [units-sum probe at `|` (chance .105)], [*.348*], [.105], [.096], [.097], [.091],
    [follow rate (+1 on last step)], [–], [*.013*], [.690], [.878], [.800],
    [best step], [1500], [*850*], [1425], [1625], [2125],
    table.hline(),
  ),
  caption: [Means over 8 seeds. 95% confidence intervals and all pairwise tests are in
  `runs/full/report.txt` of the repository.],
) <tab:results>

== Traces do not help accuracy when data is plentiful

`direct` and `split` are indistinguishable (99.77% vs 99.73%, $p_"Holm" = 0.57$)
and both beat `jump`, `comp` and `mixed` ($p_"Holm" <= 0.002$ for all six
comparisons). `comp` is the worst strategy and is significantly below every
other one; `jump` and `mixed` do not differ. The gaps are small (at most 1.2
points) but consistent: the 8 seeds of `comp` and of `direct` do not overlap
(@fig:main a). Trace correctness follows the same order (`split` > `jump` ≈
`mixed` > `comp`, all significant except `jump`–`mixed`), so the extra errors
come from the trace itself: a longer sequence of operations to get right, with
`comp` adding a subtraction that no other format requires. In the example
failures printed in the training logs, a single trace step is usually wrong
(often by one or by ten, and often on a small operand:
`13+6=20`, `3+8=10`, `5+15|5+10=15;15+5=10`) and the answer then copies that step.

== Only the direct model computes the carry ahead of time

At the `|` token the `direct` model must already prepare the answer, and it
does: the carry is linearly decodable with 0.896 accuracy on average (up to
0.98) against a 0.553 baseline. Every trace model is far lower (0.57–0.68),
and the `direct` vs. trace difference is significant for all four comparisons
($p_"Holm" in [0.008, 0.048]$). The `jump` model, whose trace is built
around the carry ("bridge through ten"), is barely above chance (0.565).
For the units sum, trace models sit exactly at chance (0.09–0.11);
`direct` reaches 0.35 on average, but with very high variance across seeds
(0.08–0.88), so this difference does not survive Holm correction
($p_"Holm" approx 0.06$).

Trace models therefore do _not_ plan the answer and then narrate it: at the
moment they start writing, the key intermediate quantity is not (linearly)
present. In this setting the trace is a working memory that the model uses,
not an explanation it writes after having already decided. In the direct
model the same computation does take place, but silently.

#figure(
  image("fig_follow.svg", width: 100%),
  caption: [(a) Fraction of answers that copy a last trace step corrupted by +1. (b)
  Step at which early stopping selected the checkpoint.],
) <fig:follow>

== Faithfulness depends on the shape of the trace

The intervention produces the largest effect in the study (@fig:follow a).
When the last step is corrupted, `jump`, `mixed` and `comp` models output the
corrupted value 69%, 80% and 88% of the time. `split` models almost never do
(1.3%, at most 4.4% for a single seed): they write the true sum. All six pairwise
comparisons are significant ($p_"Holm" <= 0.023$).

Taken together with the probe result, this is the most informative finding. The
`split` model does not know the carry when it starts writing, so it relies on the
trace to compute the answer. Yet its answer is insensitive to the trace's final
line. The simplest explanation compatible with the data is that in `split`
the earlier, independent steps (`40+30=70;7+6=13`) already contain all
the information needed, and the answer is read off them (or from the left-hand side
of the final step) rather than copied from the final result. In the sequential
formats (`jump`, `comp`) the running total exists _only_ in the latest step, so the
answer must follow it. We have not yet tested this hypothesis (@sec:limits).

Under ordinary generation every trace model is almost perfectly consistent
(the answer equals the last step's result in $approx 100%$ of cases), so an observer
reading the outputs would judge all four trace formats equally "faithful".
The difference only appears under intervention.

== Trace format changes learning speed

`split` reaches its best validation accuracy at about 850 steps, significantly earlier
than all other strategies (@fig:follow b). `mixed`, which must learn three
formats and choose between them, is the slowest (≈2,125 steps; significant against `direct`,
`split` and `jump`). `direct`, `jump` and `comp` do not differ.

= Discussion

The three results fit one picture. Supervising a trace _moves_ the computation
from the hidden state at the prompt into the generated tokens: the carry
disappears from the residual stream at `|` exactly in the models that are
given a place to write it down. Moving the computation into the trace does not, however, make the
trace a faithful account of the answer. Whether the answer causally
depends on the trace's conclusion is decided by the structure of the trace:
a sequential chain, where each step consumes the previous result, forces
dependence. A decomposition into independent parts lets the model
route around the final line. A trace can thus be _useful_ (the model needs it)
and _unfaithful_ (its stated conclusion is not what determines the answer) at
the same time, and the two properties have to be measured separately. This parallels the
observation of #cite(<lanham2023>, form: "prose") that reliance on the CoT varies
widely across tasks; here the variation is produced by the trace format alone,
with task, model and data held fixed.

For the accuracy question, the result is negative but unsurprising: two-digit
addition is easy enough for 0.8M parameters to solve in a single forward pass,
and with 7,200 examples the model has no need for scaffolding. In that case the trace is
just a longer output with more opportunities for error. Its strongest
justification, sample efficiency, where detailed scratchpads do help small
transformers @lee2024, is not tested in this regime.

= Limitations and next steps <sec:limits>

- *One data regime, close to ceiling.* All accuracies exceed 98.5%. The repository
  includes a low-data regime (1,800 training problems, 8,000 test) that has not
  been run yet; it is the natural test of whether traces help when data is scarce.
- *One small architecture* with absolute positions, and one task family.
- *Probe selection.* We report the best of five layers evaluated on the test set,
  which slightly favours higher numbers for every model equally. Probes are
  linear @belinkov2022: a non-linear readout might find more in trace models at `|`.
- *A narrow intervention.* Only "+1 on the last step", on 1,000 problems, and
  `mixed` models are always probed with `jump` traces.
- *The `split` mechanism is a hypothesis.* The direct test is to corrupt an
  _intermediate_ step (e.g. `7+6=14`) and check whether the answer moves.
  Probing at `>` (after the trace, `probe.py --pos answer`) would show where
  the carry appears in trace models. Neither has been run yet.

= Reproducibility

All code (`train.py`, `probe.py`, `sweep.py`), per-run logs, per-seed
metrics (`runs/full/metrics.json`) and the full statistical report
(`runs/full/report.txt`) are at
#link("https://github.com/debusercccp/human-arith")[github.com/debusercccp/human-arith].
The full experiment is `make sweep-full` (about 70 minutes on a Quadro T2000).

#bibliography("refs.yml", title: "References", style: "apa")
