# Tone and Black Level

Tone maps the nonnegative H–K magnitude \(M=\sqrt{J_A^2+66C}\).
Its five destination knots in neutral nits are 0, 203 × 2⁻⁸·⁵, 50.75, 203 and 1,000.
Black and White are fixed. Each editable source is its destination
multiplied by \(2^{\mathrm{EV}}\). A source of 2,000 nits at Highlights,
for instance, maps to 1,000 nits when the input offset is +1 EV.

## Build a monotone curve

Convert source and destination nits to neutral \(J_A\), which equals \(M\)
on positive neutrals. Keep the Midtones source at least 0.1 lightness units
above Low Midtones. Write \(x_i,y_i\) for the resulting knots and
\(d_i=(y_{i+1}-y_i)/(x_{i+1}-x_i)\) for the four positive secant slopes.
The outer derivatives equal the adjacent secants. At Low Midtones and Midtones,
let \(a,b\) be the neighboring secant slopes and \(p,q\) the left and right
source interval widths. The weighted harmonic tangent with local adjustment
\(s\) in stops is

$$
m_i=\frac{3(p+q)}{(p+2q)/a+(2p+q)/b}\,2^s.
$$

Use Shadow Contrast at Low Midtones and Midtone Contrast at Midtones.
At White the tangent is \(\sqrt{ab}\,2^s\) using White Contrast.
All derivatives remain positive. On interval \(i\) put
\(u=(M-x_i)/(x_{i+1}-x_i)\) and \(v=1-u\). The exact spline is

$$
F(M)=y_i+(y_{i+1}-y_i)
\frac{u(d_i u+m_i v)}{d_i(u^2+v^2)+(m_i+m_{i+1})uv}.
$$

Adjacent segments share their knot and derivative. The tail above
Highlights continues linearly at the final secant. The inverse locates
the destination interval and solves one quadratic for its source fraction.

![Tone curves at several White Contrast settings](../assets/figures/tone-curves.svg)

<p class="figure-caption">Four curves pass through the same five anchors. The example uses source luminances of 0.5, 85 and 1,400 nits for Low Midtones, Midtones and Highlights.</p>

## Preserve saturation through the H–K relation

For this fixed dark surround, signed modCAM16 saturation is \(s=75C/J_A\), defined when \(J_A\ne0\). The positive-branch H–K relation is:

$$
s=75\frac{C}{J_A},\qquad H^2=J_A^2+66C.
$$

On the positive branch, to reach a desired \(H_2\) while preserving \(k=C_1/J_{A,1}\), solve the positive quadratic root:

$$
J_{A,2}=\sqrt{H_2^2+(33k)^2}-33k,
\qquad C_2=kJ_{A,2},\qquad h_2=h_1.
$$

The implementation evaluates a rationalized, scaled version to avoid cancellation and division by tiny \(J_A\). Its equivalent form scales the pair by a single gain rather than recomputing \(J_A\):

$$
g=\frac{2H_2^2}{\operatorname{hypot}(66C_1,\ 2J_{A,1}H_2)+66C_1},
\qquad J_{A,2}=gJ_{A,1},\qquad C_2=gC_1.
$$

Both expressions select the same root on this branch; the second keeps \(C/J_A\) exact by construction. A neutral naturally keeps \(C=0\). Black uses the zero output limit.

The signed reference applies the same saturation-preserving scale to either sign. Let \(M_1=\sqrt{J_{A,1}^2+66C_1}\) and let the curve map it to \(M_2\). Then

$$
g=\frac{2M_2^2}{\operatorname{hypot}(66C_1,\ 2J_{A,1}M_2)+66C_1},\qquad
J_{A,2}=gJ_{A,1},\qquad (a_2,b_2)=g(a_1,b_1),\qquad C_2=gC_1.
$$

The gain is positive for a nonblack output, preserving the sign of \(J_A\), hue and \(C/|J_A|\) when defined. Black maps to the zero output, including the zero-denominator limit. The open chart retains signed \(J_A\) and its opponent pair.

![Tone remaps chroma while preserving saturation across a chroma sweep](../assets/figures/tone-saturation.svg)

<p class="figure-caption">With fixed \(J_A=50\), input chroma sweeps from 0 to 160. Tone remaps chroma while preserving \(C/|J_A|\) along the ray.</p>

## Regional saturation

Tone preserves the ray. The next stage changes saturation independently in
shadows and highlights, using the mapped H–K magnitude. This separates
curve steepness from [regional color adjustments](color.md#regional-saturation).

## Black Level

Let \(P=55\) in lightness units, \(t=J_A/P\), \(L\) the lift
in chart units, \(b=L/P\), and \(k=2-b\). Leave \(|t|\ge1\) unchanged.
Inside the fade interval, add the following lift to \(J_A\).

$$
\Delta J_A=L\begin{cases}
(1+t)^2(1-(2+k)t),&-1<t<0,\\
(1-t)^2/(1-bt),&0\le t<1.
\end{cases}
$$

At black the full lift applies. Its upper limit \(P(1-\sqrt{0.1})\)
keeps the minimum slope at least 0.1. The opponent coordinates stay
unchanged. [Toning](color.md#toning) reads the resulting lightness.
