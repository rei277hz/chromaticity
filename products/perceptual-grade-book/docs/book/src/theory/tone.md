# Tone and Black Level

Tone maps absolute lightness \(j=|J|\). Its five destination knots in
neutral nits are 0, 203 × 2⁻¹³·²⁵, 36.54, 203 and 1,000. The middle
destination is 18% grey. Black and White stay fixed in this spline.
A separate Black Level operation lifts the floor after regional saturation.

**Toe Lift EV** \(e\) places the first interior source at
\(203\cdot2^{-13.25-e}\) nits. Raising Toe Lift therefore moves the
input left and brightens the shadows. Input Midtones and Input Highlights
use the opposite convention, multiplying their destinations by
\(2^{\mathrm{EV}}\). A +1 EV Highlights setting maps 2,000 nits to 1,000.

## Build a monotone curve

Convert nits to [neutral lightness](structure.md). Write \(x_i,y_i\)
for source and destination and \(d_i=(y_{i+1}-y_i)/(x_{i+1}-x_i)\)
for the four positive secants, starting at index zero. The two editable
sources below White must be separated by at least 0.1 J. Endpoint
derivatives equal their adjacent secants.

Write \(x=x_1,\ m=x_2,\ y=y_1,\ Y=y_2\).
The low tangent follows the toe automatically. With
\(u=x/m,\ u_0=y/Y,\ t=\max(0,(u_0-u)/(u_0+u))\),

$$
B=\left(\frac{1}{1-u_0}-\frac78u_0\right)
  \frac{1/8+u_0}{1/8+u},\qquad
m_1=\frac{Y-y}{m}\left[B(1+t^2)+\frac78u\right].
$$

For the Midtones derivative, use the unshifted low fraction \(u_0\)
so that Toe Lift cannot change the tangent at Midtones.
Put \(p=(1-u_0)m,\ q=100-m\). For Midtone Contrast \(s\)
and White Contrast \(w\) in stops,

$$
m_2=\frac{3(p+q)}{(p+2q)/(Y/m)+(2p+q)/d_2}\,2^s,
\qquad m_3=\sqrt{d_2 d_3}\,2^w .
$$

On interval \(i\), let \(v=(j-x_i)/(x_{i+1}-x_i)\) and \(z=1-v\).
The rational quadratic is

$$
F(j)=y_i+(y_{i+1}-y_i)
\frac{v(d_i v+m_i z)}{d_i(v^2+z^2)+(m_i+m_{i+1})vz}.
$$

Adjacent segments share their knot and positive derivative. The tail
above Highlights continues linearly at the final secant. The inverse
selects the destination interval and solves one quadratic for its source
fraction.

![Tone curves at several White Contrast settings](../assets/figures/tone-curves.svg)

<p class="figure-caption">Four curves pass through the same five anchors. The three editable source luminances are 0.5, 85 and 1,400 nits.</p>

## Preserve saturation along a ray

For \(j>0\) multiply \((J,a,b)\) by \(F(j)/j\). The gain preserves
hue, the sign of lightness and \(M/|J|\). At zero lightness use the
limiting gain \(d_0\), including on nonzero opponent coordinates.
Black remains black. The inverse at zero uses \(1/d_0\).

![Tone remaps chroma while preserving saturation](../assets/figures/tone-saturation.svg)

<p class="figure-caption">At input J of 50 the chroma sweep runs from 0 to 160. Both saturation traces coincide.</p>

## Regional saturation

[Regional saturation](color.md#regional-saturation) reads the mapped
lightness and changes only the opponent coordinates. This leaves the
neutral lightness curve unchanged.

## Black Level

Let \(L\) be the lift in J, \(L_{\max}=45(1-\sqrt{0.1})\),
and \(E=36+9L/L_{\max}\). The fade endpoint expands from 36 to 45 J.
For \(t=J/E\) and \(b=L/E\), leave \(|t|\ge1\) unchanged. Inside
the interval add this amount to signed lightness, keeping both opponent
coordinates fixed.

$$
\Delta J=L\begin{cases}
(1+t)^2(1-(4-b)t),&-1<t<0,\\
(1-t)^2/(1-bt),&0\le t<1.
\end{cases}
$$

At zero the full lift applies. The minimum slope \((1-b)^2\) stays
at least 0.1. The inverse splits at the lifted floor \(J'=L\).
Below it the inverse uses the real root of the monotone cubic. Above it,
write \(z=(J'-L)/E\) and recover \(t=z/((1-b)^2+bz)\) inside the fade.

![Combined Tone and Black Level curves](../assets/figures/toe-lift.svg)

<p class="figure-caption">Left, Toe Lift shapes the shadows while keeping the floor fixed. Right, Black Level raises the left endpoint and extends its fade as lift grows.</p>

Both host plots show Black Level applied to the Tone result. In Blender
drag the shadow arc vertically for Toe Lift, or move the left endpoint
vertically for Black Level. The arc marker is a gesture cue on the
curve. Its location is independent of the very dark first interior knot.
