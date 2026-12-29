// Offline inversion and independent off-grid checks of the host-only B21 rays.
#define GENERATING_GEOMETRY
#include "float3.h"
#include "grade.h"
#include <stdio.h>
#include <sys/stat.h>

using namespace ray;

static double lightness(double x) {
    x = fmax(1.e-8,fmin(1.-1.e-8,x));
    return 100.*pow(200.*x/(1.-x)*(3.05/PG_AW), PG_GAMMA);
}

struct Path {
    int gamut;
    double density, hue, jb, cb;
    Path(int g, double d, double h, double x)
        : gamut(g), density(d), hue(h), jb(lightness(x)), cb(pg_gamut_capacity(g,h,jb)) {}

    // Evaluate the DCTL's own boundary at a known position p=P(u') on the
    // ray. The independent variable of the inverse is y=C'/(C'+C_b).
    double forward(double p) const {
        double j = jb*exp2(4.*density*(p-.5));
        double a = p*pg_gamut_capacity(gamut,hue,j);
        return a/(a+(1.-p)*cb);
    }
};

struct Errors {
    int count=0, folded=0, crossings=0, overflow=0;
    double max_error=0., worst_hue=0., worst_level=0., worst_p=0., slope=1.;
    int histogram[10001]={};
    void add(double error, const Path &path, double p) {
        ++count;
        ++histogram[(int)fmin(10000.,ceil(error*1.e5))];
        if (error > max_error) {
            max_error=error;
            worst_hue=path.hue;
            worst_level=path.jb;
            worst_p=p;
        }
    }
    double p99() const {
        int seen=0;
        for(int i=0;i<=10000;++i) {
            seen+=histogram[i];
            if (seen>=count*.99) return i/1.e5;
        }
        return 1.;
    }
};

static void calibrate(int g, double d, Errors &errors) {
    constexpr int steps=256;
    unsigned char *row = samples+size*slice(g,d);
    for (int h=0;h<hues;++h) for (int j=0;j<=levels;++j) {
        double t=double(j)/levels-.5;
        Path path(g,d,360.*h/hues-180.,.5+.4*t/(1.-1.2*fabs(t)));
        bool folded=false, bad_crossing=false;
        double prev=0.;
        int k=0;
        for(int i=1;i<=steps;++i) {
            double p=(double)i/steps;
            double y=path.forward(p);
            if (y<=prev) folded=true;
            if ((p-.5)*(y-.5)<0.) bad_crossing=true;
            errors.slope=fmin(errors.slope,(y-prev)*steps);
            // If a ray folds, retain the first crossing for the diagnostic
            // table and flag the slice as unsuitable for comparisons.
            while (k<=positions && y>=double(k)/positions) {
                double z=double(k)/positions;
                double inverse=(i-1+(z-prev)/(y-prev))/steps;
                int code=lround((inverse-z)*scale)+128;
                if (code<0 || code>255) ++errors.overflow;
                *row++=(unsigned char)fmax(0,fmin(255,code));
                ++k;
            }
            prev=y;
        }
        errors.folded+=folded;
        errors.crossings+=bad_crossing;
    }
}

static void validate(int g, double d, Errors &errors) {
    // Forward-parametrize off-grid points. Each p gives exact lightness,
    // independent of the interpolation and without a second inverse solver.
    for (int j=0;j<128;++j) for (int h=0;h<512;++h) {
        Path path(g,d,360.*(h+.5)/512.-180.,(j+.5)/128.);
        Inverse inverse(g,d,path.hue,path.jb);
        for(int i=0;i<64;++i) {
            double p=(i+.5)/64.;
            double estimate=inverse(path.forward(p));
            errors.add(fabs(exp2(4.*d*(estimate-p))-1.),path,p);
        }
    }
}

int main(int argc, char** argv) {
    if (argc!=3) return 2;
    mkdir(argv[2],0755);
    char path[4096];
    snprintf(path,sizeof(path),"%s/geometry.json",argv[2]);
    FILE *f=fopen(path,"w");
    if (!f) return 3;
    fprintf(f,"{\n  \"shape\":[4,%d,%d,%d], \"bytes\":%zu, \"slices\":[\n",hues,levels+1,positions+1,sizeof(samples));
    for (int g=0;g<=2;g+=2) for (int sign=-1;sign<=1;sign+=2) {
        double d=sign*.35;
        Errors errors;
        calibrate(g,d,errors);
        validate(g,d,errors);
        fprintf(f,"    {\"gamut\":\"%s\", \"density\":%.2f, \"rays\":%d, \"folded\":%d, "
                  "\"bad_crossings\":%d, \"quantization_overflows\":%d, \"min_slope\":%.8g, "
                  "\"samples\":%d, \"max_relative\":%.9g, \"p99_relative\":%.9g, "
                  "\"worst_hue\":%.9g, \"worst_level\":%.9g, \"worst_p\":%.9g}%s\n",
                g==0?"ap1":"rec709",d,hues*(levels+1),errors.folded,errors.crossings,errors.overflow,
                errors.slope,errors.count,errors.max_error,errors.p99(),
                errors.worst_hue,errors.worst_level,errors.worst_p,slice(g,d)==3?"":",");
    }
    fprintf(f,"  ]\n}\n");
    if (fclose(f)) return 4;

    snprintf(path,sizeof(path),"%s/ray_samples.h",argv[2]);
    f=fopen(path,"w");
    if (!f) return 5;
    fprintf(f,"static const unsigned char samples[] =\n");
    for (size_t i=0;i<sizeof(samples);++i) {
        if (i%128==0) fprintf(f,"\"");
        fprintf(f,"\\%03o",samples[i]);
        if (i%128==127 || i+1==sizeof(samples)) fprintf(f,"\"\n");
    }
    fprintf(f,";\nstatic_assert(sizeof(samples)==4*size+1);\n");
    return fclose(f);
}
