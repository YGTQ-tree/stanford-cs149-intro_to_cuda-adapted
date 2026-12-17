EXECUTABLE := demo2

OBJDIR=objs
CXX=g++ -m64
CXXFLAGS=-O3 -Wall
include ../common/cuda.mk

LIBS := -lcudart

OBJS=$(OBJDIR)/demo2_main.o $(OBJDIR)/demo2.o

.PHONY: dirs clean

default: $(EXECUTABLE)

dirs:
		mkdir -p $(OBJDIR)/

clean:
		rm -rf $(OBJDIR) *.ppm *~ $(EXECUTABLE)

$(EXECUTABLE): dirs $(OBJS)
		$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(CUDA_LDFLAGS) $(LIBS)

$(OBJDIR)/%.o: %.cpp
		$(CXX) $< $(CXXFLAGS) -c -o $@

$(OBJDIR)/%.o: %.cu
		$(NVCC) $< $(NVCCFLAGS) -c -o $@
