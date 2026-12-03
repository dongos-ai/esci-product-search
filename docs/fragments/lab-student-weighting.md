# What the matched student contrast identifies

Interpretation clarified2026-10-31 before canonical primary student development/test scores.
No source, weights, hypothesis, margin, selection rule or experiment was changed.

The primary MarginMSE student and label twin share architecture, initial pretrained scalar
head, seed, candidate pool, text and batch order, optimizer and schedule. Their supervision
recipes differ in two linked ways. KD uses cross-fitted teacher expected-gain margins and
uniform pair weights. The label arm uses human gains plus explicitly assumed-zero unjudged
targets; any pair involving an assumed-unjudged item receives relative weight0.1, while a
human–human pair receives weight1. Pair weight is the minimum row weight, so two assumed
items still receive0.1, rather than0.01.

The loss divides weighted squared margin error by total pair weight. These are relative
weights;0.1 is not a claim that every affected batch's absolute gradient is reduced by90%.
The teacher target is `P(E) + .1 P(S) + .01 P(C)`. It is not a raw class logit. Temperature
and alpha belong to the separate KL/BCE path and do not enter this MarginMSE branch.

F1.6 compares the two specified supervision recipes as a package. It does not separately
identify the effect of teacher targets while holding unjudged weighting fixed. The judged-only
distilled control supplies additional context but does not resolve that separate causal
question. Report the actual positive or negative recipe contrast with this scope.

This was checked against the actual training call, weighted loss and pool constructor in
[`student.py`](../../src/esci_search/student.py), frozen SHA256
`7fd04221d2b6128b4811703f87e78c586c1da8d3c64fd6cd2abdc4d29b54350c`,
and independently reviewed. The existing implementation and completed fits remain unchanged.
