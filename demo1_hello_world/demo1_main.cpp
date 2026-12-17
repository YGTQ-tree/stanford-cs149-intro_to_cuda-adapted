#include <stdlib.h>
#include <stdio.h>
#include <getopt.h>
#include <string>

void my_launcher();
void my_launcher_2D();
void printCudaInfo();

static void usage(const char* progname) {
    printf("Usage: %s [1d|2d|all]\n", progname);
    printf("  1d   run the 1-D kernel <<<2, 2>>>\n");
    printf("  2d   run the 2-D kernel <<<(1,1), (4,3)>>>\n");
    printf("  all  run both (default)\n");
}

int main(int argc, char** argv)
{
    printCudaInfo();

    std::string mode = (argc > 1) ? argv[1] : "all";
    if (mode == "1d") {
        my_launcher();
    } else if (mode == "2d") {
        my_launcher_2D();
    } else if (mode == "all") {
        printf("\n=== 1-D launch: my_kernel<<<2, 2>>> ===\n");
        my_launcher();
        printf("\n=== 2-D launch: my_kernel_2D<<<1, dim3(4,3)>>> ===\n");
        my_launcher_2D();
    } else {
        usage(argv[0]);
        return 1;
    }
    return 0;
}
