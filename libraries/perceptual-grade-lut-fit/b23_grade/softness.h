// Compute p once per render. q=.75 gives p=.5 and exactly the
// Shape=0 Pivot curve, so run the original code for that control arm.
static float power;

static inline float study_excess(float excess, float width, float shape) {
    if (power == .5f) return pg_pivot_excess(excess, width, shape);
    // x/(1+x^p)^(1/p) in dimensional coordinates. Using the reciprocal
    // above the boundary avoids overflow for high chroma or narrow knees.
    float small = fminf(excess, width), large = fmaxf(excess, width);
    return small / powf(1.f + powf(small / large, power), 1.f / power);
}
