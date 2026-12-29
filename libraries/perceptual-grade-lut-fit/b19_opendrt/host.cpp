// CPU adapter for Jed Smith's unmodified OpenDRT v1.1.0 release (GPLv3).
#include <stdio.h>
#include <string.h>
#include "float3.h"

struct float2 { float x, y; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float3 operator+(float3 a, float b) { return {a.x+b, a.y+b, a.z+b}; }
inline float3 operator+(float a, float3 b) { return b+a; }
inline float3 operator-(float3 a, float b) { return {a.x-b, a.y-b, a.z-b}; }
inline float3 operator-(float a, float3 b) { return {a-b.x, a-b.y, a-b.z}; }
inline float3 operator*(float a, float3 b) { return b*a; }
inline float3& operator+=(float3& a, float b) { return a = a+b; }
inline float3& operator+=(float3& a, float3 b) { return a = a+b; }
inline float3& operator*=(float3& a, float b) { return a = a*b; }
inline float _exp10f(float x) { return powf(10.0f, x); }
#define _log2f log2f
#define _fmod fmodf

// Use the release defaults (Standard, 100 nits, Rec.1886, overlay off).
#define DCTLUI_COMBO_BOX int
#define DCTLUI_CHECK_BOX int
#define DCTLUI_SLIDER_FLOAT float
#define DEFINE_UI_PARAMS(name, label, type, value, ...) static type name = value;
#include "OpenDRT.dctl"

int main(int argc, char** argv) {
    in_gamut = 2;  // ACEScg
    in_oetf = 0;   // linear
    if (argc == 2 && strcmp(argv[1], "--hdr") == 0) {
        tn_Lp = 1000.0f;
        display_encoding_preset = 6;  // Rec.2100 PQ, P3-limited Rec.2020
    } else if (argc != 1) {
        fprintf(stderr, "Usage: %s [--hdr]\n", argv[0]);
        return 2;
    }
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(float3) == 12);
    float3 pixels[1024];
    while (size_t bytes = fread(pixels, 1, sizeof(pixels), stdin)) {
        if (bytes % sizeof(float3)) {
            fprintf(stderr, "Truncated float32 ACEScg input\n");
            return 2;
        }
        for (size_t i = 0; i < bytes / sizeof(float3); ++i) {
            float3& p = pixels[i];
            if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) {
                fprintf(stderr, "Nonfinite ACEScg input\n");
                return 3;
            }
            p = transform(1, 1, 0, 0, p.x, p.y, p.z);
        }
        if (fwrite(pixels, 1, bytes, stdout) != bytes) return 4;
    }
    return ferror(stdin) || fflush(stdout);
}
