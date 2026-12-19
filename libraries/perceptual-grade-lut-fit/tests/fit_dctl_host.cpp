#include <stdio.h>
#include "float3.h"
#include "grade.dctl"

int main() {
    float xyz[3];
    while (fread(xyz, sizeof(float), 3, stdin) == 3) {
        float3 output = transform(256, 256, 0, 0, xyz[0], xyz[1], xyz[2]);
        float result[] = {output.x, output.y, output.z};
        if (fwrite(result, sizeof(float), 3, stdout) != 3) return 1;
    }
    return ferror(stdin) ? 1 : 0;
}
