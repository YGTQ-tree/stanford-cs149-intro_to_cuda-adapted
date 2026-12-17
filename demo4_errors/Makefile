EXECUTABLE := error

include ../common/cuda.mk

.PHONY: clean run

default: $(EXECUTABLE)

clean:
		rm -rf $(EXECUTABLE)

run: $(EXECUTABLE)
		./$(EXECUTABLE)

$(EXECUTABLE): error.cu
		$(NVCC) $(NVCCFLAGS) $< -o $@ $(CUDA_NVCC_LDFLAGS)
