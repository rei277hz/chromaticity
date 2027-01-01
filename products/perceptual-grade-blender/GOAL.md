# PG 0.1.4 Output Gizmo

Let the grader inspect the final result in CIE 1931 xy and adjust the three
[Output sliders](docs/kernel/OUTPUT.md) with independent Gamut Compression and Clip Negative
switches on the consuming node. The same interface works on Grade and Grade
Stack nodes, including an empty Stack. Affected Only isolates pixels changed
by the actual mapping. Measure Relative Chroma in the signed JMh chart
using the matching scene gamut's calibrated capacity.

Use the existing interaction policy to group each edit into one undo step.
Keep page resets disjoint, preserve alpha and end inspection before saving,
baking or rendering. Output changes must leave the open Grade and Stack
composition unchanged. See [interaction details](docs/GIZMO_DESIGN.md) and
[verification](CHECKLIST.md).
