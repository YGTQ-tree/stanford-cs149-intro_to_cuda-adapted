#include <stdlib.h>
#include <stdio.h>
#include <getopt.h>
#include <string>

void my_launcher(bool useSharedMemory);
void printCudaInfo();

int main(int argc, char** argv)
{
    printCudaInfo();
    bool useSharedMemory = true;
    if (argc > 1 && std::string(argv[1]) == "naive") {
        useSharedMemory = false;
    } else if (argc > 1 && std::string(argv[1]) != "smem") {
        printf("Usage: %s [naive|smem]\n", argv[0]);
        printf("  naive  read input from global memory 3 times per thread\n");
        printf("  smem   load the input window into shared memory once (default)\n");
        return 1;
    }
    printf("\nRunning the %s version\n", useSharedMemory ? "shared-memory" : "naive");
    my_launcher(useSharedMemory);
    return 0;
}
