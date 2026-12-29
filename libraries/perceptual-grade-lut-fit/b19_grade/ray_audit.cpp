// Standalone B21 diagnostic. Only this offline check solves for the exact
// output along a ray. The host itself interpolates the precomputed inverse.
#include "float3.h"
#include "grade.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

static double level(double x) {
    x = fmax(1.e-8, fmin(1.-1.e-8, x));
    return 100.*pow(200.*x/(1.-x)*(3.05/PG_AW), PG_GAMMA);
}

static const char *name(int g) { return g == 0 ? "ap1" : "rec709"; }

// A sign change of C(p)-C_b away from p=1/2 implies extra crossings.
// A fold alone already precludes a single-valued inverse at some C.
static void probe(FILE *report, int g, double d) {
    constexpr int hues=256, levels=64, steps=256;
    int folds=0, extra=0;
    double min_slope=1.;
    for (int h=0;h<hues;++h) for (int j=0;j<=levels;++j) {
        double hue = h*360./hues-180., jb = level(double(j)/levels);
        double cb = pg_gamut_capacity(g,hue,jb);
        bool folded=false, wrong_side=false;
        double prev=0.;
        for (int i=1;i<=steps;++i) {
            double p=double(i)/steps;
            double c=p*pg_gamut_capacity(g,hue,jb*exp2(4.*d*(p-.5)));
            double y=c/(c+(1.-p)*cb);
            min_slope=fmin(min_slope,(y-prev)*steps);
            folded |= y<=prev;
            wrong_side |= (p-.5)*(y-.5)<0.;
            prev=y;
        }
        folds+=folded;
        extra+=wrong_side;
    }
    fprintf(report, "{\"gamut\":\"%s\",\"density\":%.2f,\"rays\":%d,\"steps\":%d,"
            "\"folded\":%d,\"bad_crossings\":%d,\"min_slope\":%.9g}",
            name(g),d,hues*(levels+1),steps,folds,extra,min_slope);
}

// The signed input and post-shoulder absolute chroma determine a unique
// |J_A'| for the two approved slices. Compare final host output, including
// the input anchor correction, to direct bisection of the path equation.
static bool audit(FILE *report, int g, float d, float strength, float knee) {
    int count=0, sign_errors=0, direction_errors=0, histogram[10001]={};
    double max_error=0., worst_hue=0., worst_level=0., worst_ratio=0.;
    double worst_exact=0., worst_output=0.;
    constexpr float ratios[]={.30f,.45f,.55f,.66f,.75f,.85f,.95f,.99f,.9999f,
                              1.f,1.0001f,1.01f,1.1f,1.4f,2.f,4.f,20.f};
    PGSettings s = {};
    s.mode=g+2;
    s.density=d;
    geometry=RAY;
    for (int h=0;h<256;++h) for (int j=0;j<64;++j) {
        float hue=360.f*(h+.5f)/256.f-180.f;
        float radians=hue*(3.14159265358979323846f/180.f);
        float height=level((j+.5)/64.);
        float b=pg_gamut_capacity(g,hue,height);
        for (float ratio:ratios) {
            float c=ratio*b;
            float3 q=make_float3((j+h)%2 ? height : -height, c*cosf(radians), c*sinf(radians));
            double jb=height*exp2(4.*d*(.5-ratio/(1.+ratio)));
            for (int model=0;model<7;++model) {
                s.shoulder = pg_shoulder((model+1)/2,strength,knee,model%2 ? -.75f : .75f);
                float3 out=review_output(q,s);
                if (!color_finite3(out)) {
                    fprintf(stderr,"Nonfinite result at hue=%f level=%f\n",hue,height);
                    exit(2);
                }
                sign_errors+=signbit(q.x)!=signbit(out.x);
                direction_errors+=(fabsf(out.x)/height-1.f)*d>1.e-6f;
                double target=pg_hypot(out.y,out.z);
                double lo=0., hi=1.;
                for(int n=0;n<24;++n) {
                    double p=.5*(lo+hi);
                    double light=jb*exp2(4.*d*(p-.5));
                    if (p*pg_gamut_capacity(g,hue,light)<(1.-p)*target) lo=p;
                    else hi=p;
                }
                double exact=jb*exp2(4.*d*(.5*(lo+hi)-.5));
                double error=fabs(fabs(out.x)/exact-1.);
                ++count;
                ++histogram[(int)fmin(10000.,ceil(error*1.e5))];
                if (error>max_error) {
                    max_error=error;
                    worst_hue=hue;
                    worst_level=height;
                    worst_ratio=ratio;
                    worst_exact=exact;
                    worst_output=fabsf(out.x);
                }
            }
        }
    }
    int n=0, p99=0;
    for (;p99<10000;++p99) {
        n+=histogram[p99];
        if (n>=count*.99) break;
    }
    fprintf(report, "{\"gamut\":\"%s\",\"density\":%.2f,\"strength\":%.2f,\"knee\":%.2f,"
            "\"samples\":%d,\"sign_errors\":%d,"
            "\"direction_errors\":%d,\"max_relative\":%.9g,\"p99_relative\":%.9g,"
            "\"worst_hue\":%.9g,\"worst_level\":%.9g,\"worst_ratio\":%.9g,"
            "\"worst_exact\":%.9g,\"worst_output\":%.9g}",
            name(g),d,strength,knee,count,sign_errors,direction_errors,max_error,p99/1.e5,
            worst_hue,worst_level,worst_ratio,worst_exact,worst_output);
    if (sign_errors || direction_errors || max_error>=.01) {
        fprintf(stderr,"Ray error in %s at density %.2f strength %.2f knee %.2f: "
                "%d sign, %d direction, %.9g worst relative error at h=%.9g J=%.9g C/B=%.9g\n",
                name(g),d,strength,knee,sign_errors,direction_errors,max_error,
                worst_hue,worst_level,worst_ratio);
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc!=3) return 2;
    mkdir(argv[2],0755);
    char path[4096];
    snprintf(path,sizeof(path),"%s/audit.json",argv[2]);
    FILE *report=fopen(path,"w");
    if (!report) return 3;
    fprintf(report,"{\n  \"probes\":[\n");
    for (int g=0;g<=2;g+=2) for (int sign=-1;sign<=1;sign+=2) {
        if (g || sign>0) fprintf(report,",\n");
        probe(report,g,sign*.65);
    }
    fprintf(report,"\n  ],\n  \"b18_ray_lightness_vs_bisection\":[\n");
    // Match B21's three (strength, knee) presets and exercise the original,
    // Power, Pivot and Tail shoulders at every preset.
    constexpr float presets[][2]={{.45f,.35f},{.72f,.55f},{.90f,.70f}};
    bool ok=true, first=true;
    for (const auto &preset:presets) {
        for (int g=0;g<=2;g+=2) for (int sign=-1;sign<=1;sign+=2) {
            if (!first) fprintf(report,",\n");
            first=false;
            ok &= audit(report,g,sign*ray::density_limit,preset[0],preset[1]);
        }
    }
    fprintf(report,"\n  ]\n}\n");
    if (fclose(report)) return 4;
    return ok ? 0 : 5;
}
