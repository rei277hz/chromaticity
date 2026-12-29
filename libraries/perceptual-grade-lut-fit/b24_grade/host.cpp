// Float32 XYZ D65 in and out. Compile the same UI defaults and transform as Resolve.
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

int main(int argc, char **argv) {
    if (argc != 5 || !SLIDER(1, compression_strength) || !SLIDER(2, compression_knee) ||
        !SLIDER(3, compression_density) || (strcmp(argv[4], "0") && strcmp(argv[4], "1"))) {
        fprintf(stderr, "Expected strength knee density clip[0|1]\n");
        return 2;
    }
    ui_mode = PG_FORWARD_AP1;
    ui_clip_negative = argv[4][0] - '0';
    float3 block[4096];
    while (size_t bytes = fread(block, 1, sizeof(block), stdin)) {
        if (bytes % sizeof(float3)) return 3;
        for (size_t i = 0; i < bytes / sizeof(float3); ++i) {
            float3 p = block[i];
            float3 q = transform(1, 1, 0, 0, p.x, p.y, p.z);
            if (grade_failed || !color_finite3(q)) {
                fprintf(stderr, "Grade failed at XYZ %.9g %.9g %.9g\n", p.x, p.y, p.z);
                return 4;
            }
            block[i] = q;
        }
        if (fwrite(block, 1, bytes, stdout) != bytes) return 5;
    }
    return ferror(stdin) || fflush(stdout);
}
