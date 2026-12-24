# RGB gamut compression at Output

Decode the closed cone responses to signed linear color first. Output operates
in the selected linear RGB space. Resolve and the reference XYZ adapter offer
AP1, Rec.2020 and Rec.709. The AP1 conversion uses Bradford adaptation between
D65 and ACES white. Blender uses the scene working space. Open Forward in
Resolve and disabling **Limit to Gamut** in Blender preserve signed values.

## Measure each channel against the peak

Let \(A=\max(R,G,B)\). With limiting enabled, a nonpositive peak maps to
black. Otherwise, for each channel \(c\), define its deficit as \(d=1-c/A\).
A peak channel has deficit zero, a zero channel has deficit one, and negative
channels have deficits above one.

| Threshold | Channel | RGB at deficit one with both other channels at one |
|---|---|---|
| Cyan | Red | (0, 1, 1) |
| Magenta | Green | (1, 0, 1) |
| Yellow | Blue | (1, 1, 0) |

Each channel is processed independently against the same peak. Every peak channel is preserved, including ties.
Multiplying the input by a positive scalar scales the result by the same
factor. There is no upper gamut ceiling. Hue and perceptual lightness can
change as the weaker channels rise.

## Shared A02 shoulder

The three thresholds \(T\) share a single limit \(L\). Set \(w=1-T\),
\(r=L-1\) and \(v=c/A\). If either width is zero, or if \(v\) lies
outside \((-r,w)\), the result is \(\max(c,0)\). Inside the interval,
two quadratics meet at zero with equal value and slope.

$$
c'=\max(c,0)+A\frac{wr}{2(w+r)}
\begin{cases}
(1+v/r)^2 & v<0,\\
(1-v/w)^2 & v\geq 0.
\end{cases}
$$

The implementation compares \(c\) with \(Aw\) and \(A(1-L)\) before dividing.
This keeps a tiny positive peak paired with a large negative channel out of
the ratio calculation. The maximum protects positive channels against
roundoff at the join.

![Red deficit before and after RGB Output](../assets/figures/output-rgb-compression.svg)

<p class="figure-caption">Green and blue stay at one. The three Cyan Threshold curves use Shared Limit 1.25. Lowering the threshold starts the lift sooner. At the default Limit of 1, negative red clips to zero.</p>

## Apply Output once

The float64 evaluator accepts a destination gamut at the end of an open
grade. Use `evaluate_stage("output", xyz, controls, gamut="ap1")` for the
isolated operation in XYZ D65. A Blender Grade or Stack node owns the final settings. Its shared
Grade resources and Stack LUT therefore remain reusable across Output edits.
Clipping loses information, so [inverse grading](../development/forward-inverse-math.md)
works on the open transform and never reverses Output.
