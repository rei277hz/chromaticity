// Binary XYZ D65 stream for evaluating standalone T17 DCTL builds.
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

#if PG_HOST_VARIANT == 16 || PG_HOST_VARIANT == 17
static bool density_path(const char *arg) {
    if (!strcmp(arg, "original")) ui_density_path = PG_ORIGINAL_LIGHTNESS;
    else if (!strcmp(arg, "shared")) ui_density_path = PG_SHARED_PATH;
    else return false;
    return true;
}
#endif

#if PG_HOST_VARIANT == 16
static constexpr int arg_count = 7;
static const char *const usage = "gamut original|shared strength knee density saturation";

static bool output(char **argv) {
    return density_path(argv[2]) && SLIDER(3, compression_strength)
        && SLIDER(4, compression_knee) && SLIDER(5, compression_density)
        && SLIDER(6, saturation_stops);
}
#elif PG_HOST_VARIANT == 17
static constexpr int arg_count = 10;
static const char *const usage = "gamut A|B|C|D 0|1 knee edge shape density saturation original|shared";

static bool output(char **argv) {
    if (!strcmp(argv[2], "A")) ui_compression_model = PG_SHOULDER_A;
    else if (!strcmp(argv[2], "B")) ui_compression_model = PG_SHOULDER_B;
    else if (!strcmp(argv[2], "C")) ui_compression_model = PG_SHOULDER_C;
    else if (!strcmp(argv[2], "D")) ui_compression_model = PG_SHOULDER_D;
    else return false;
    if (!strcmp(argv[3], "0")) ui_enable_compression = 0;
    else if (!strcmp(argv[3], "1")) ui_enable_compression = 1;
    else return false;
    return SLIDER(4, compression_knee) && SLIDER(5, compression_edge)
        && SLIDER(6, compression_shape) && SLIDER(7, compression_density)
        && SLIDER(8, saturation_stops) && density_path(argv[9]);
}
#elif PG_HOST_VARIANT == 18
static constexpr int arg_count = 8;
static const char *const usage = "gamut original|power|pivot|tail|full|bypass strength knee shape density saturation";

static bool output(char **argv) {
    if (!strcmp(argv[2], "original")) ui_compression_model = PG_B16_ORIGINAL;
    else if (!strcmp(argv[2], "power")) ui_compression_model = PG_POWER;
    else if (!strcmp(argv[2], "pivot")) ui_compression_model = PG_PIVOT_SHAPE;
    else if (!strcmp(argv[2], "tail")) ui_compression_model = PG_TAIL;
    else if (!strcmp(argv[2], "full")) ui_compression_model = PG_FULL_STRENGTH;
    else if (!strcmp(argv[2], "bypass")) ui_compression_model = PG_BYPASS;
    else return false;
    return SLIDER(3, compression_strength) && SLIDER(4, compression_knee)
        && SLIDER(5, compression_shape) && SLIDER(6, compression_density)
        && SLIDER(7, saturation_stops);
}
#else
#error Unsupported review host
#endif

static bool configure(int argc, char **argv) {
    if (argc != arg_count && argc != arg_count + 1) return false;
    if (!strcmp(argv[1], "rec709")) ui_mode = PG_FORWARD_REC709;
    else if (!strcmp(argv[1], "ap1")) ui_mode = PG_FORWARD_AP1;
    else return false;
    ui_clip_negative = ui_tone_curve_overlay = 0;
    if (!output(argv)) return false;
    if (argc == arg_count) return true;
    if (!strcmp(argv[arg_count], "ray")) {
        // This experiment has two fixed density slices, plus the identity.
        if (ui_compression_density != 0.f && fabsf(ui_compression_density) != .35f)
            return false;
        geometry = RAY;
        return true;
    }
#if PG_HOST_VARIANT == 18
    if (!strcmp(argv[arg_count], "shared")) {
        geometry = SHARED;
        return true;
    }
#endif
    return false;
}

int main(int argc, char **argv) {
    if (!configure(argc, argv)) {
        fprintf(stderr, "Expected %s within B%d limits, optionally followed by ray"
                        " (D = 0 or +/-0.35) or shared (B18 only)\n", usage, PG_HOST_VARIANT);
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
                fprintf(stderr, "B%d failed at XYZ %.9g %.9g %.9g\n", PG_HOST_VARIANT, p.x, p.y, p.z);
                return 4;
            }
        }
        if (fwrite(block, 1, bytes, stdout) != bytes) return 5;
    }
    return ferror(stdin) || fflush(stdout) != 0;
}
