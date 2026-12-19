# RGB Output

A Grade decodes its open result to the scene's linear RGB space. A Stack
interpolates its open ACEScg LUT and converts back to the working space.
Each consuming node then applies its own Output once. No gamut lookup image
is required. The Stack LUT and the Grade's Tone table have separate purposes.

## Channel transform

Disable **Limit to Gamut** to retain signed RGB. Otherwise take the peak
`A = max(R, G, B)`. If the peak is nonpositive, return black. For a positive
peak, process each channel `c` by its relative deficit `d = 1 − c/A`. Cyan
controls the red deficit, Magenta the green deficit and Yellow the blue
deficit. Preserve alpha in every case.

Each channel has its own Threshold `T` and Limit `L`. All share Roll-off `p`.
For `T = 1` or `L = 1`, return `max(0, c)`. Otherwise, let `w = 1 − T`.
Compare the endpoints before dividing to avoid evaluating an unbounded ratio.

1. Return `c` when `c ≥ A w`.
2. Return zero when `c ≤ A (1 − L)`.
3. Between them compute `e = w − c/A`, `k = 1 − (w/(L − T))^p` and
   `s = e / (1 + k (e/w)^p)^(1/p)`. Return `max(0, c, A (w − s))`.

This preserves every peak channel and never decreases a positive channel.
There is no upper gamut bound. Hue and perceptual lightness may change.
Clipping discards information, so inverse Stack entries only invert open
Grades. The 1024 endpoint of the Stack sampling grid is independent of Output.

## Binding and inspection

The switch and seven controls are static properties of the consuming node.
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

- [Portable Output](../../src/kernel/output.py) uses the shared NumPy
  channel transform for analysis and inspection.
- [Native Output](../../tools/template_build/output_graph.py) supplies safe
  operands to inactive branches because Blender can evaluate both.
- [Numerical tests](../../tests/numerical/test_output.py) cover signed bypass,
  asymmetric shoulders, inspection, alpha and peak preservation.
- [Template parity](../../tests/native/test_template_parity.py) exercises
  both node types in the Shader and Compositor.
