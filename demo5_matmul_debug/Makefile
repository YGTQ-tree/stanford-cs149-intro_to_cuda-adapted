EXECUTABLE := matmul

include ../common/cuda.mk

.PHONY: clean run

default: $(EXECUTABLE)

clean:
		rm -rf $(EXECUTABLE)

run: $(EXECUTABLE)
		./$(EXECUTABLE)

$(EXECUTABLE): matmul.cu
		$(NVCC) $(NVCCFLAGS) $< -o $@ $(CUDA_NVCC_LDFLAGS)
