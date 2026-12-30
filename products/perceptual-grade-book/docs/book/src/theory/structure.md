# Appearance coordinates and grading

PG 0.1.1 grades in a signed version of the ACES 2 JMh input coordinates.
Lightness \(J\) measures the achromatic response. Colorfulness \(M\) is the
radius in the opponent plane and hue \(h\) is its direction. In Cartesian
form the Grade stores \(a=M\cos h\) and \(b=M\sin h\). Throughout this report,
“chroma” means that radius. Saturation is \(M/|J|\) wherever the ratio exists.

The model uses the Academy's
[JMh conversion](https://github.com/aces-aswf/aces-core/blob/069b0bc3e1f6c62820f19fdae2fecec3f4fc0f80/lib/Lib.Academy.OutputTransform.ctl)
with a signed extension for grading. There is no additional lightness
correction for chroma. The Grade can be used independently of any ACES
display transform. In particular, the open chart preserves negative
values and colors with \(J=0\) and nonzero \(M\).

## From linear light to cone response

After [Linear](linear.md), convert the pixel to the adapted cone basis.
In ACEScg the matrix comes from the three sharpened primaries
\((0.8336,0.1735)\), \((2.3854,-1.4659)\) and \((0.087,-0.125)\).
Form a matrix with columns \((x,y,1-x-y)\), apply its inverse to the
AP1-to-XYZ matrix and normalize each row to sum to one. The XYZ D65
interface includes white adaptation. A neutral with scene value one
represents 203 nits and maps to \(J=100\).

The fixed viewing parameters are adapting luminance 100, background 20
on a reference scale of 100, and dim surround with \(c=0.59\) and
\(N_c=0.9\). Define

$$
k=(1+500)^{-4},\quad F_L=0.2k\,500+0.1(1-k)^2\,500^{1/3},
\quad \gamma=0.59(1.48+\sqrt{0.2}).
$$

For each signed cone value \(v\), put \(t=(F_L|v|)^{0.42}/27.13\).
At half response the function continues along its tangent in \(t\).

$$
q(v)=\operatorname{sgn}(v)
\begin{cases}t/(1+t),&t\le1,\\(1+t)/4,&t>1.\end{cases}
$$

The continuation gives an inverse for arbitrarily large response values.
Recover \(t=|q|/(1-|q|)\) below or at half response and \(t=4|q|-1\)
above it. Then \(v=\operatorname{sgn}(q)(27.13t)^{1/0.42}/F_L\).

## Separate lightness and color

Let \(r,g,b_c\) be the three responses, \(x=r-g\), \(z=b_c-g\),
\(A=g+(2x+0.05z)/3.05\) and \(A_w=q(1)\). With \(K=400\cdot43\cdot0.9\),

$$
J=100\operatorname{sgn}(A)|A/A_w|^\gamma,\qquad
a=K(x+z/11),\quad b=K(x-2z)/9.
$$

Normalized lightness is \(j=J/100\). Recover \(M=\sqrt{a^2+b^2}\) and
\(h=\operatorname{atan2}(b,a)\) for a chromatic point. A neutral has
zero radius and needs no hue. To decode, recover \(A\) by signed reciprocal
power, invert the linear response combinations, expand each cone and
return to the requested working space.

## How the stages use the coordinates

[Warp](color.md) changes direction and radius at fixed lightness.
[Tone](tone.md) maps absolute lightness and scales the opponent pair
with it. Regional Saturation then adjusts radius. Black Level changes only
lightness. Toning adds a lightness-dependent opponent offset, global
saturation remaps radius and Warp Exposure scales the entire triple.

[Output](hk-guard.md) can compress the result into a destination gamut.
[Evaluation and interpolation](evaluation.md) describes how these operations
run in the hosts and [Architecture and runtime](../development/architecture.md)
identifies the reference and product implementations.
