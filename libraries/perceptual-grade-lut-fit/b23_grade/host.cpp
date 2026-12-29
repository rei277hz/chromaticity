// Stream signed scene-linear XYZ D65 through the B23 study control.
#include "float3.h"
#include "grade.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static_assert(sizeof(float3) == 12 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

static bool slider(const char *arg, float &value, float lo, float hi) {
    char *end;
    value = strtof(arg, &end);
    return end != arg && !*end && value >= lo && value <= hi;
}

#define SLIDER(index, name) slider(argv[index], ui_##name, ui_##name##_min, ui_##name##_max)

static bool configure(int argc, char **argv) {
    if (argc != 6) return false;
    if (!strcmp(argv[1], "rec709")) ui_mode = PG_FORWARD_REC709;
    else if (!strcmp(argv[1], "ap1")) ui_mode = PG_FORWARD_AP1;
    else return false;
    float q;
    if (!SLIDER(2, compression_strength) || !SLIDER(3, compression_knee) ||
        !slider(argv[4], q, .01f, .875f) || !SLIDER(5, compression_density)) return false;
    power = q == .75f ? .5f : -logf(2.f) / log1pf(-q);
    ui_clip_negative = ui_tone_curve_overlay = 0;
    ui_compression_shape = 0.f;
    return true;
}

int main(int argc, char **argv) {
    if (!configure(argc, argv)) {
        fprintf(stderr, "Expected rec709|ap1 strength knee softness[.01,.875] density\n");
        return 2;
    }
    float3 block[4096];
    size_t bytes;
    while ((bytes = fread(block, 1, sizeof(block), stdin))) {
        if (bytes % sizeof(float3)) {
            fprintf(stderr, "Truncated float32 XYZ input\n");
            return 3;
        }
        for (size_t i = 0; i < bytes / sizeof(float3); ++i) {
            float3 p = block[i];
            block[i] = transform(1, 1, 0, 0, p.x, p.y, p.z);
            if (grade_failed || !color_finite3(block[i])) {
                fprintf(stderr, "B23 failed at XYZ %.9g %.9g %.9g\n", p.x, p.y, p.z);
                return 4;
            }
        }
        if (fwrite(block, 1, bytes, stdout) != bytes) return 5;
    }
    return ferror(stdin) || fflush(stdout) != 0;
}
