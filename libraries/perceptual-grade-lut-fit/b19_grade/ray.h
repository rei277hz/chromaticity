// B21 host-only experiment. Boundary lookup and all Grade stages come from
// the DCTL used for this stream. A table for each (gamut, Density) inverts
// C'/(C'+C_b) to P(u') along the ray without solving per pixel.
enum ReviewGeometry { DCTL, RAY, SHARED };
static ReviewGeometry geometry = DCTL;

namespace ray {
constexpr int hues = 384, levels = 64, positions = 64;
constexpr int stride = (levels+1)*(positions+1), size = hues*stride;
constexpr float scale = 960.f;
constexpr float density_limit = .35f;
#ifdef GENERATING_GEOMETRY
static unsigned char samples[4*size];
#else
#include "ray_samples.h"
#endif

inline int slice(int gamut, float d) {
    return gamut + (d > 0.f);
}

inline float blend(float a, float b, float t) {
    return a + t*(b-a);
}

struct Inverse {
    const unsigned char *a, *b;
    float hue_mix, level_mix;

    Inverse(int gamut, float density, float hue, float level) {
        float r = (PG_AW/3.05f)*powf(.01f*level, 1.f/PG_GAMMA);
        float x = r/(r+200.f)-.5f;
        // Add samples near the opening of the cone response, around r=200.
        float y = levels*(.5f + x/(.4f+1.2f*fabsf(x)));
        int j = (int)fminf(y, levels-1);
        level_mix = y-j;
        float h = (hue+180.f)*(hues/360.f);
        int i = (int)fminf(h, hues-1);
        hue_mix = h-i;
        const unsigned char *start = samples + size*slice(gamut, density) + (positions+1)*j;
        a = start + stride*i;
        b = start + stride*((i+1)%hues);
    }

    float operator()(float y) const {
        float z = y*positions;
        int k = (int)fminf(z, positions-1);
        auto column = [&](const unsigned char *p) {
            float low = blend(p[k], p[k+1], z-k);
            float high = blend(p[k+positions+1], p[k+positions+2], z-k);
            return blend(low, high, level_mix);
        };
        return y + (blend(column(a), column(b), hue_mix)-128.f)/scale;
    }
};

inline float shoulder(float c, float cb, PGShoulder s) {
    float start = s.knee*cb;
    float excess = c-start;
#if PG_HOST_VARIANT == 16
    float span = sqrtf((1.f-s.knee)*cb);
    float ratio = span/(span+sqrtf(excess));
    float target = start + ratio*ratio*excess;
#else
    float retained = pg_shoulder_excess(excess, s.span*cb, s);
    float target = fminf(cb, start+retained);
#endif
    return (1.f-s.strength)*c + s.strength*target;
}

inline float3 apply(float3 q, PGSettings s) {
    float c = pg_hypot(q.y, q.z), j = fabsf(q.x);
    if (c == 0.f) return q;
    int gamut = s.mode-2;
    float h = 57.2957795131f*atan2f(q.z,q.y);
    float b = pg_gamut_capacity(gamut,h,j);
    if (b == 0.f) return pg_output_chart(q,s);
    float p = c/(c+b);
    float jb = j*exp2f(4.f*s.density*(.5f-p));
    float cb = pg_gamut_capacity(gamut,h,jb);
    if (c <= s.shoulder.knee*cb) return q;
    float out = shoulder(c, cb, s.shoulder);
    if (out >= c) return q;

    Inverse inverse(gamut,s.density,h,jb);
    float after = inverse(out/(out+cb));
    // Enforce exact identity at the knee. Interpolate the correction
    // between the input and the next fixed point toward neutral. Below
    // the boundary use zero, as extrapolating from .5 amplifies errors.
    if ((c-cb)*(out-cb) > 0.f) {
        float before = inverse(c/(c+cb));
        float base = c < cb ? 0.f : .5f;
        if (before-base>1.e-6f) after = base + (after-base)*(p-base)/(before-base);
    }
    after = fminf(after, p);
    float moved = jb*exp2f(4.f*s.density*(after-.5f));
    return make_float3(copysignf(moved,q.x), q.y*(out/c), q.z*(out/c));
}
}

inline float3 review_output(float3 q, PGSettings s) {
    if (geometry == RAY && s.density != 0.f) return ray::apply(q,s);
    if (geometry == SHARED) s.shoulder.densityPath = 1;
    return pg_output_chart(q,s);
}
