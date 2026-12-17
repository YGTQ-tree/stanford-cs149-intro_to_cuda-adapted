# CUDA 入门实验（CS149 `intro_to_cuda` 本地 / legion 适配版）

本仓库改编自 Stanford CS149 的 [intro_to_cuda](https://github.com/stanford-cs149/intro_to_cuda) 课堂演示代码。原仓库只有 5 个演示程序和几个 `solutions/` 参考文件，没有 README，Makefile 也写死了 `/usr/local/cuda` 和早已废弃的 `compute_35` 架构。本改编版把它整理成一套**可以在本机（Intel i5-11300H + NVIDIA MX450 2 GB）或远端 `ssh legion`（Core Ultra 9 275HX + RTX 5060 Laptop 8 GB，WSL2）上直接编译运行**的 CUDA 入门实验，并补上详细的新手引导。

适合在开始 [asst3](../asst3/) 的 CUDA 渲染器作业之前，用 1–2 小时把这些演示逐个跑一遍、看懂并动手改一改。学完之后你应该能回答：

1. kernel 启动时 `<<<grid, block>>>` 到底创建了多少线程？`threadIdx`、`blockIdx`、`blockDim`、`gridDim` 如何算出全局下标？
2. 为什么 kernel 启动是异步的？怎么正确地给它计时？
3. shared memory 解决什么问题？`__syncthreads()` 为什么不能省？
4. CUDA 错误如何检查？kernel 里 `assert` 失败后错误会在哪里报告？
5. 写 CUDA 矩阵乘时，为什么“一个线程算一个输出元素”的朴素写法慢？shared memory 分块为什么能加速？

## 支持的机器

| | 本机（`ygtqtree-Yoga`） | `ssh legion` 远端 |
|---|---|---|
| CPU | i5-11300H，4 核 / 8 线程 | Core Ultra 9 275HX，24 逻辑核（WSL2） |
| GPU | NVIDIA GeForce MX450，2 GB，compute capability **7.5**（`sm_75`） | NVIDIA GeForce RTX 5060 Laptop，8 GB，compute capability **12.0**（`sm_120`） |
| 驱动 / CUDA 运行时 | 595.99.02 / 13.2 | WSL 驱动 616.56 / CUDA UMD 13.4 |
| 本仓库使用的编译器 | mamba 环境 `cuda` 中的 CUDA **12.9**（`nvcc 12.9.86`） | 同左 |

- 两台机器都没有系统级 `nvcc`，也不需要 root：用 mamba 在 `~/miniforge3/envs/cuda` 安装 CUDA 12.9 即可（脚本见下）。CUDA 12.9 同时支持 `sm_75` 与 `sm_120`。
- 本机的 MX450 只有 2 GB 显存，demo3 默认的 8192×8192 float 矩阵需要约 3×256 MB ≈ 768 MB 显存，可以跑但会比较慢（实测约 3 秒）；demo5 的 1024×1024 只需要约 12 MB，很快。
- 所有 Makefile 都通过 `../common/cuda.mk` 自动寻找 nvcc，并用 `scripts/cuda_arch.sh` 从 `nvidia-smi` 读取 GPU 架构生成 `-gencode`。**换机器后请 `make clean && make`**，不要拷贝另一台机器的可执行文件。

## 环境搭建（mamba 管理 CUDA）

以下命令在本仓库根目录运行：

```bash
./scripts/install_cuda.sh     # 用 mamba 创建名为 cuda 的环境，安装 CUDA 12.9 的 nvcc+cudart+CCCL/Thrust
source ./scripts/env.sh       # 把 nvcc、CUDA 库放进当前 shell
./scripts/machine_info.sh     # 打印 CPU/GPU/驱动/nvcc/工具链（写报告时用）
```

- 如果之前跑过 asst3 的脚本，`install_cuda.sh` 会检测到 `~/miniforge3/envs/cuda/bin/nvcc` 并直接跳过安装。
- **每个新开的 shell（包括 `ssh legion` 之后）都要重新 `source ./scripts/env.sh`**。
- 手动指定环境变量：`CUDA_HOME=/path/to/cuda`、`CUDA_ARCH=75` 或 `CUDA_ARCH=75,120`、`CUDA_VERSION=12.9`。
- 如果 mamba 报缓存损坏，先 `mamba clean -a`，或参考脚本报错提示用显式 channel 创建。

## 从这里开始（5 分钟冒烟测试）

```bash
source ./scripts/env.sh
make -C demo1_hello_world -j && make -C demo2_convolution -j && \
make -C demo3_matmul -j && make -C demo4_errors -j && make -C demo5_matmul_debug -j

./demo1_hello_world/demo1              # 默认同时跑 1D 和 2D 两个 kernel
./demo2_convolution/demo2 smem         # 和 ./demo2_convolution/demo2 naive 对比
./demo5_matmul_debug/matmul            # 1024x1024 朴素矩阵乘（不打印结果，直接返回）
./demo3_matmul/matmul                  # 8192x8192（本机几秒）
./demo4_errors/error                   # 演示错误检查（见下文说明，退出码可能是 0）
```

演示代码都很短（几十行），建议一边跑一边对照源码阅读。每个 demo 的源码只有 2–3 个文件，下面逐节说明该看什么、可以改什么。

## 在远程主机 `legion` 上工作

`legion` 是 24 逻辑核 + RTX 5060 8 GB 的 WSL2 机器，通过 `ssh legion` 访问。推荐流程：

1. 在**本机**仓库根目录运行同步脚本（需要 `ssh legion` 可登录、两端有 `rsync`）：

   ```bash
   ./scripts/check_legion.sh
   ```

   它把当前源码复制到远端一个**新的** `/tmp/intro_to_cuda.XXXXXXXX` 快照（不复制 `.git`、本地二进制），远端没有 `cuda` 环境时会先运行 `scripts/install_cuda.sh`，打印 `machine_info.sh`，编译 5 个 demo，并依次运行 demo1/demo2/demo5 和 demo4（demo4 故意制造错误）。脚本最后打印快照路径。

2. 登录并在快照目录里工作：

   ```bash
   ssh legion
   cd /tmp/intro_to_cuda.XXXXXXXX
   source ./scripts/env.sh
   make -C demo1_hello_world -j
   ./demo1_hello_world/demo1
   ```

3. 在本机改完代码后重新运行 `./scripts/check_legion.sh` 会生成新快照；`/tmp` 不适合存唯一一份源码，真正的仓库以本机为准。若在远端改了代码并想保留，先 `rsync` 回本机仓库再提交，例如：

   ```bash
   rsync -av legion:/tmp/intro_to_cuda.XXXXXXXX/demo1_hello_world/demo1.cu demo1_hello_world/
   ```

远端 Shell 里用 `nvidia-smi` 或 `./scripts/machine_info.sh` 确认 GPU；不要用本机的 `CUDA_ARCH=75` 编译产物去远端跑。

## Demo 1：Hello World 与线程编号（`demo1_hello_world/`）

文件：`demo1.cu`（kernel 和 launcher）、`demo1_main.cpp`（入口）、`Makefile`。

构建并运行：

```bash
make -C demo1_hello_world
./demo1_hello_world/demo1          # 等价于 ./demo1 all
./demo1_hello_world/demo1 1d       # 只跑一维 kernel: my_kernel<<<2, 2>>>
./demo1_hello_world/demo1 2d       # 只跑二维 kernel: my_kernel_2D<<<1, dim3(4,3)>>
```

先看 `my_kernel`：

```cpp
__global__ void my_kernel() {
    int myThreadID = blockIdx.x * blockDim.x + threadIdx.x;
    printf("ThreadID %d: I am thread %d from block %d \n", myThreadID, threadIdx.x, blockIdx.x);
}
// 启动: my_kernel<<<2, 2>>>();  即 2 个 block × 每 block 2 个线程 = 4 个线程
```

你会看到 4 行输出，`ThreadID` 0..3，来自 2 个 block。**输出顺序不确定**：4 个线程并发执行，谁先写 printf 缓冲取决于调度。不要依赖打印顺序判断执行顺序。

再看 2D 版本 `my_kernel_2D`：

```cpp
int columnID = blockIdx.x * blockDim.x + threadIdx.x;
int rowID    = blockIdx.y * blockDim.y + threadIdx.y;
int numCols  = blockDim.x * gridDim.x;
int myThreadID = rowID * numCols + columnID;   // 行主序的线性编号
```

`my_launcher_2D` 用 `dim3 threadsPerBlock(4, 3); dim3 numBlocks(1, 1);`，共 12 个线程，每个线程打印自己的 `(rowID, columnID)`、block/grid 大小和线性编号。观察：

- `x` 方向是列、`y` 方向是行，`dim3(dx, dy, dz)` 的三个分量顺序是 `(x, y, z)`。
- 线性编号 = `rowID * numCols + columnID`，这就是二维线程网格映射到一维下标的常见写法（asst3 渲染器里也会用到）。
- `my_launcher` 里启动 kernel 后有 `cudaGetLastError()` 和 `cudaDeviceSynchronize()`；后者既等待 kernel 完成，也要靠它才能返回异步错误。

**动手改一改**

1. 把 `my_launcher` 里的 `threadsPerBlock` 改成 4，`numBlocks` 改成 3，预测输出有几行、`blockIdx.x` 范围是多少，然后验证。
2. 在 `my_kernel_2D` 里把 `numRows` 也打印出来，确认 `rowID` 最大为 `numRows-1`。
3. 去掉 `cudaDeviceSynchronize()` 再运行一次，观察输出有没有丢失（本题 kernel 很短，可能仍然打印完整；说明为什么不能依赖这一点：程序可能在 kernel 完成前退出）。
4. 思考：如果把 `<<<2, 2>>>` 改成 `<<<1, 1024>>>`，是同一个 block 还是两个 block？1024 有什么含义（提示：`maxThreadsPerBlock`）？

## Demo 2：卷积与 shared memory（`demo2_convolution/`）

文件：`demo2.cu`、`demo2_main.cpp`、`Makefile`。它演示一个宽度为 3 的一维盒式滤波（每个输出是输入 `input[i], input[i+1], input[i+2]` 的平均），对比两种写法：

- `naive`：每个线程直接从全局内存读 3 个输入，写 1 个输出。
- `smem`（默认）：一个 block 的 128 个线程合作把输入窗口（128+2 个 float，多出的 2 个是相邻 block 的“光环” halo 元素）搬进 `__shared__ float support[THREADS_PER_BLK+2]`，`__syncthreads()` 之后每个线程只从 shared memory 读 3 次。

```bash
make -C demo2_convolution
./demo2_convolution/demo2 naive
./demo2_convolution/demo2 smem
```

关键代码：

```cpp
__global__ void convolve_shared_memory(int N, float* input, float* output) {
    __shared__ float support[THREADS_PER_BLK+2];        // 每个 block 一份共享内存
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    support[threadIdx.x] = (index < N + 2) ? input[index] : 0.f;
    if (threadIdx.x < 2) {
        int extra = index + THREADS_PER_BLK;
        support[THREADS_PER_BLK + threadIdx.x] = (extra < N + 2) ? input[extra] : 0.f;
    }
    __syncthreads();          // 必须等所有线程把 support 写完，才能开始读

    if (index >= N) return;
    float result = 0.0f;
    for (int i=0; i<3; i++)
        result += support[threadIdx.x + i];
    output[index] = result / 3.f;
}
```

观察与思考：

- 程序默认 `N = 10`（第 41 行 `const int N = 10;`），只有 1 个 block、128 个线程，大部分线程 `index >= N` 什么都不做。所以打印的两个时间都是 `0.000`，看不出差别。把 `N` 改成 `1024*1024`（把注释掉的那行取消、删掉 `N=10` 那行）再分别跑 `naive` 和 `smem`，比较 `Kernel Completion Time`（单位秒）。也可以改成 `N = 128*1024*4` 之类更大的值。
- **`__syncthreads()` 不能省**：如果删掉，线程可能在别人写完 `support` 之前就读它，结果取决于调度（数据竞争）。注意 `if (index >= N) return;` 要放在 `__syncthreads()` 之后，否则部分线程提前返回、永远到不了 barrier，会导致未定义行为/死锁。
- 为什么 `naive` 和 `smem` 对这么小的 N 差别不大？因为数据量小，计算本身很短，计时分辨率不够；数据量大时，每个元素从 DRAM 读 3 次 vs 只读 1 次（加上 block 间 halo 的少量重复读取）的差别才会显现。可以用 `nvidia-smi` 观察带宽，或者按 asst3 Part 1 的方法计算有效带宽。
- **本改编版修了一个原仓库的越界 bug**：原版当 `N` 不是 128 的倍数时（包括默认的 `N=10`），`naive` 里 `index>=N` 的线程仍然读写全局内存，`smem` 里也有越界读取（`input[128]` 之类）。现在加了边界判断；`N=10` 的输出与原版意图一致，但不再依赖未定义行为。
- 输入是 `input[i] = i % 2`（0,1,0,1,...），所以每个输出约等于 0.333 或 0.667；`demo2.cu` 里打印结果的 `printf` 被注释了，可以取消注释来核对结果。

**动手改一改**

1. 把滤波宽度从 3 改成 5，相应的 `support` 大小、halo 线程数和循环次数都要改，验证结果正确。
2. 试着让每个线程处理多于 1 个输出（例如 2 个），看能否减少 halo 比例；思考这在 asst3 渲染器 tile 划分里对应什么。
3. 把 `THREADS_PER_BLK` 改成 64 或 256，注意 `convolve_shared_memory` 里 `if (threadIdx.x < 2)` 和 `+2` 的关系。

## Demo 3：矩阵乘（`demo3_matmul/`）

文件：`matmul.cu`、`Makefile`。这是从 Leimao 的 CUDA 矩阵乘文章改编的教学代码，包含两个 kernel：

- `mm_kernel`：二维 block（32×32），每个线程计算 C 的一个元素，对 K 维做点积，直接从全局内存读 A、B。
- `mm_kernel_shared_memory`：每个线程同样算 C 的一个元素，但把 A、B 按 32×32 的 tile 分块搬到 shared memory，`__syncthreads()` 后做 tile 内乘加，循环覆盖整个 K 维。这是分块/循环分块（loop tiling）的经典例子，也是 asst3 渲染器“按 tile 组织数据”的先修知识。

```bash
make -C demo3_matmul
./demo3_matmul/matmul        # 默认 M=K=N=8192（本机 MX450 约 3 秒）
```

程序会打印 `Kernel Call Time` 和 `Kernel Completion Time`：

- **Kernel Call Time ≈ 0.000**：kernel 启动是异步的，`CycleTimer` 只量到了把任务放进队列的 API 调用时间。
- **Kernel Completion Time**：在 `cudaDeviceSynchronize()` 之后停止计时，这才是真正的执行时间。

这是 asst3 Part 1 要求你理解的核心现象。

注意：

- 代码里 `const size_t M{1024*8}, K{1024*8}, N{1024*8};` 是 8192³；本机 2 GB 显存刚好够（三块 256 MB 的 float 数组 ≈ 768 MB），CPU 端还有三个 `std::vector` 各 256 MB。显存更紧张时可以把 8 改成 2 或 1（例如 2048 或 1024），但请保持 `BLOCK_DIM=32` 能整除它们。
- 结果验证代码（CPU 版 `mm()` 和 `allclose`）默认是注释掉的：8192³ 的 CPU 矩阵乘要很久。把矩阵改小（比如 512）后取消注释即可验证正确性。也可以用它检查 shared-memory 版本在 K 不是 32 倍数时靠 `ceilf` 补零是否正确。
- `mm_kernel_shared_memory` 里第二次 `__syncthreads()` 是为了下一轮 tile 覆盖 shared memory 前，确保所有线程都用完了当前 tile；两个 `__syncthreads()` 缺一不可。

**动手改一改**

1. 把启动的 kernel 从 `mm_kernel_shared_memory` 换成 `mm_kernel`，在相同尺寸下比较时间（8192 上 `mm_kernel` 会明显慢，请耐心等待；也可以先把尺寸改成 512 或 1024 再比）。
2. 把 `BLOCK_DIM` 改成 16 和 64（注意 `TL`、`TR`、`TC` 模板参数在 kernel 里用 `BLOCK_DIM` 定义了吗？读一下：模板参数是固定 16？确认后尽量只改 Makefile 或尺寸），记录时间变化并解释 shared memory 用量和 occupancy 的取舍。
3. 把 `threads_per_block` 改成非方形（例如 8×32），观察是否有影响。
4. 用 `nvidia-smi dmon` 或 `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 1` 在另一个终端观察运行期间 GPU 利用率和显存占用。

## Demo 4：CUDA 错误检查（`demo4_errors/`）

文件：`error.cu`、`Makefile`；`../solutions/demo4_errors/error.cu` 是带大量注释的完整版。

```bash
make -C demo4_errors
./demo4_errors/error
```

这个演示想说明三件事：

1. **同步错误**（如 `cudaMalloc` 参数不合法）会立刻由 API 返回错误码，`CHECK_CUDA_ERROR` 宏会打印 `CUDA Runtime Error ...`。
2. **异步错误**（kernel 运行中出错、非法内存访问、`assert(false)`）不会在 kernel 启动时报告，而会在之后某个同步点（`cudaDeviceSynchronize()`、`cudaStreamSynchronize()` 或返回错误的 API 调用）以“粘性”错误的形式出现；并且错误一旦被报告，会一直粘着直到被 `cudaGetLastError()` 或 `cudaDeviceSynchronize()` 清除。原版 `error.cu` 里 `bad_kernel<<<1,1>>>(10)` 之后直接 `cudaMalloc`，**在部分驱动/环境下这两个 `cudaMalloc` 都会显示 ok**，因为错误还没被同步到 host。本机（MX450，驱动 595）实测就是这样：输出两行 `... is ok!`，退出码 0。
3. 正确的查错写法见 `solutions/demo4_errors/error.cu`：它增加了 `cudaMalloc` 超大内存（必定失败）、`cudaDeviceSynchronize()` 来捕获 kernel 的异步错误、以及 `cudaGetLastError()` 的清除行为示例。把它复制到 `demo4_errors/` 里编译运行观察输出：

   ```bash
   cp ../solutions/demo4_errors/error.cu error.cu   # 先看原版再覆盖，Git 可以恢复
   make -C demo4_errors && ./demo4_errors/error
   git checkout error.cu
   ```

  （注意：`bad_kernel` 里的 `assert(false)` 在 device 端会触发 trap；在 WSL2/某些驱动上可能导致后续 CUDA 调用持续报错，跑完后重新开一个进程即可。）

**动手改一改**

1. 在 `error.cu` 里给 `cudaMalloc` 传一个负数或极大值，看看错误码；再在 kernel 里访问越界地址（如 `int* p; p[threadIdx.x + 1000000] = 0;`），观察错误直到哪一次调用才出现。
2. 写出一个 `CUDA_CHECK(call)` 宏版本，并把 demo1–demo3 的所有 CUDA 调用包起来。

## Demo 5：调试矩阵乘（`demo5_matmul_debug/`）

文件：`matmul.cu`（1024³ 的朴素矩阵乘）、`Makefile`；`../solutions/demo5_matmul_debug/matmul.cu` 是调试示例版（4096³、`cudaEvent` 计时、`printf`/`assert` 示例）。

```bash
make -C demo5_matmul_debug
./demo5_matmul_debug/matmul
```

演示本身没有输出（CPU 验证被注释掉）。它配合课堂的“调试 CUDA”环节，`solutions/` 版本展示了常用手段：

- 在 kernel 里只让 `(threadIdx.x == 0 && threadIdx.y == 0)` 的线程 `printf`，避免几百个线程刷屏也无法定位；
- 用 `assert(i < M && j < N)` 做边界检查（错误信息会显示在 stderr，并可能让 CUDA 上下文报错）；
- 用 `cudaEventRecord` / `cudaEventSynchronize` / `cudaEventElapsedTime` 测 kernel 时间（另一种计时方式，和 `CycleTimer + cudaDeviceSynchronize` 等价）；
- 先用小尺寸（如 256×256）在 CPU 上验证结果，再放大到性能测试尺寸。

**动手改一改**

1. 把 `solutions/demo5_matmul_debug/matmul.cu` 复制过来（或对照阅读）运行，观察 `cudaEvent` 计时和 `CycleTimer` 计时的数值差异。
2. 把 `matmul.cu` 的 `mm_kernel` 故意改错（比如把 `B[k * N + j]` 写成 `B[k * N + i]`），用 CPU 验证（取消注释）在小尺寸上找出错误。
3. 本仓库的 mamba CUDA 环境没有包含 `compute-sanitizer`/`cuda-gdb`；如果你需要它们，可以在本机用系统 CUDA 工具或另行安装。平时调试用 `printf` + 边界 `assert` + 小尺寸 CPU 对拍已经足够。

## 常见错误

- 新开 shell 没 `source ./scripts/env.sh` → `make` 报 `CUDA toolkit not found`，或运行时报找不到 `libcudart.so.12`。
- 用旧示例里的 `--gpu-architecture compute_35` 或 `LDFLAGS=-L/usr/local/cuda/lib64` → 本改编版已改用 `../common/cuda.mk`，不要手动加回去。
- 在另一台机器上编译好的二进制直接拿到本机/远端跑 → `no kernel image is available for execution on the device`（架构不匹配），请重新 `make clean && make`。
- `nvcc` 编译 `demo1/demo2` 时找不到 `driver_functions.h`：在 mamba 的 CUDA 12.9 包里它是存在的（`targets/x86_64-linux/include/driver_functions.h`）；如果你换了别的 CUDA 安装且没有这个头文件，删掉这行无关的 include 即可。
- 计时只看到 0.000：忘了 `cudaDeviceSynchronize()`，或者任务太小（如 demo2 默认 N=10）。
- 删掉 `__syncthreads()` / 把提前 `return` 放在 barrier 之前 → 结果随机错误或死锁（见 Demo 2）。
- 8192³ 矩阵乘在 2 GB MX450 上内存不足 → 改小矩阵尺寸；检查 `cudaMalloc` 返回值。
- demo4 看起来“一切正常”但其实 kernel 已经 assert 失败 → 错误是异步的，用 `cudaDeviceSynchronize()` 或 `cudaGetLastError()` 检查；`cudaGetLastError()` 会清除错误，之后调用就看不到了。
- 在 WSL2 上 `nvidia-smi` 可用但 `nvidia-smi dmon` 无权限/无输出 → 换用 `nvidia-smi --query-gpu=...` 轮询或 Windows 任务管理器观察。

## 与原版的差异

- 新增 `scripts/`（mamba 安装/环境/机器信息/远端同步）和 `common/cuda.mk`（自动寻找 CUDA、按 `nvidia-smi` 检测架构生成 `-gencode`，不再写死 `/usr/local/cuda` 和 `compute_35`）。
- 5 个 Makefile 统一接入 `../common/cuda.mk`；demo3/4/5 链接时带 rpath，无需手动设置 `LD_LIBRARY_PATH`。
- `demo1_main.cpp` 支持 `1d`/`2d`/`all` 参数（默认两个都跑）；`demo2_main.cpp` 支持 `naive`/`smem` 参数。
- 修复 `demo2.cu` 在 `N` 不是 block 倍数时的全局内存越界读写（加边界判断），并补充了注释。
- 新增本 README（原仓库没有 README）；`solutions/` 目录保持原样，作为 demo4/demo5 的参考。
- 删除了原仓库中预编译的 `demo4_errors/error` 二进制（已加入 `.gitignore`，请用 `make` 重新生成）。

## 资料

- CUDA C++ Programming Guide：<https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- CUDA C++ Best Practices Guide：<https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>
- 原仓库：<https://github.com/stanford-cs149/intro_to_cuda>
- 同目录的 [asst3](../asst3/) 有配套的 CUDA 十分钟入门（`tutorial/`）和更完整的渲染器作业说明。
- CUDA 矩阵乘参考（demo3/5 代码来源）：<https://leimao.github.io/blog/CUDA-Matrix-Multiplication/>
- CUDA 错误检查（demo4 代码来源）：<https://leimao.github.io/blog/Proper-CUDA-Error-Checking/>
