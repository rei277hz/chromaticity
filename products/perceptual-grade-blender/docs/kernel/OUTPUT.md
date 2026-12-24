# RGB Output

A Grade decodes its open result to the scene's linear RGB space. A Stack
interpolates its open ACEScg LUT and converts back to the working space.
Each consuming node then applies its own Output once. The mapping uses channel
arithmetic and preserves alpha.

## Channel transform

Disable **Limit to Gamut** to retain signed RGB. Otherwise take the peak
`A = max(R, G, B)`. If the peak is nonpositive, return black. For a positive
peak, process each channel `c` by its relative deficit `d = 1 − c/A`. Cyan
controls the red deficit, Magenta the green deficit and Yellow the blue
deficit.

Each channel has its own Threshold `T`. All three share Limit `L`. Let
`w = 1 − T` and `r = L − 1`. The default `L = 1` clips negatives to zero.
For a positive peak, use the following piecewise quadratic shoulder.

1. If `w = 0` or `r = 0`, return `max(0, c)`.
2. Return `c` when `c ≥ A w` and zero when `c ≤ −A r`.
3. Between them, set `x = c/A` and `j = 0.5 w r / (w + r)`.
   Use `t = 1 + x/r` for negative `x` and `t = 1 − x/w` otherwise.
   Return `max(0, c) + A j t²`.

This preserves every peak channel and never decreases a positive channel.
There is no upper gamut bound. Hue and perceptual lightness may change.
Clipping discards information, so inverse Stack entries only invert open
Grades. The 1024 endpoint of the Stack sampling grid is independent of Output.

## Binding and inspection

The switch and four controls are static properties of the consuming node.
The node policy's output effect binds private inputs and checks their values.
A change affects the node's scope, capture and Bake signatures while leaving
shared Grade banks and the Stack LUT available. Preflight checks the bindings
again before rendering. An invalid kernel follows the visible error path.

**Affected Only** compares the candidate result with open RGB even during
bypass. Changed pixels display the candidate when limiting is on and the
original color when it is off. The remaining pixels display black. See the
[Gizmo diagram](../GIZMO_DESIGN.md#output-chromaticity-diagram) for the
projection used to edit each deficit.

## Implementation and checks

- [Portable Output](../../src/kernel/output.py) uses the NumPy
  channel transform for analysis and inspection.
- [Native Output](../../tools/template_build/output_graph.py) supplies safe
  operands to inactive branches because Blender can evaluate both.
- [Numerical tests](../../tests/numerical/test_output.py) cover signed bypass,
  asymmetric shoulders, inspection, alpha and peak preservation.
- [Template parity](../../tests/native/test_template_parity.py) exercises
  both node types in the Shader and Compositor.
