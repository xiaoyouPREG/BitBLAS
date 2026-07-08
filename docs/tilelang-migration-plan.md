# BitBLAS TileLang 后端迁移研究计划

## 1. 项目目标

本项目旨在保留 BitBLAS 现有上层接口、量化能力和框架集成的基础上，系统性扩展并现代化其 TileLang 后端，逐步替代依赖特定 GPU 架构的手写 TVM TIR Schedule，实现更高性能、更低维护成本和更好的跨 GPU 架构兼容性。

建议将研究问题表述为：

> 如何利用 TileLang 重构 BitBLAS 的混合精度与量化算子后端，并在保持 API 和数值语义兼容的前提下，提高其性能可移植性与跨架构适配能力？

BitBLAS v0.1.0 已包含部分 TileLang 基础设施，例如 `bitblas/tl/`、TileLang 调优器、MMA/MFMA layout 与若干 GEMM、Dequant GEMM、FlashAttention 测试。因此，本项目不是简单从零重写，而是在可验证基线上补全、升级并系统评测 TileLang 后端。

## 2. 总体技术路线

采用“统一现代 TileLang/TVM 栈、分阶段迁移”的架构。旧 TVM 只保留在冻结分支和旧 Docker 镜像中作为结果参照，不作为新 BitBLAS 的运行时依赖：

```text
BitBLAS Python API
├── MatmulConfig / Linear
├── 量化与权重预处理
├── 算子缓存
├── PyTorch 接口
├── GPTQ / vLLM 等框架集成
└── 后端选择层
    ├── tilelang      现代 TileLang，实现主要算子
    └── tirx/s_tir    使用 TileLang 所携带的同一套现代 TVM/FFI
```

当前代码路径只保留现代 TileLang 后端：

```python
backend="tl_modern"
```

旧 TIR/TL runtime、wrapper、runtime-library generator、tuning pass 和仓库内 bundled TVM 已删除或禁用。后续基线对照通过冻结 commit、历史容器和 capability baseline 完成，不在同一 Python 进程中加载两套 TVM。

### 2.1 保留的上层组件

- `MatmulConfig` 与 `bitblas.Linear`
- 量化、权重压缩与权重布局转换
- Operator Cache
- PyTorch 接口
- GPTQ、vLLM 等框架集成
- 原始实现及测试，作为正确性和性能基线

### 2.2 优先迁移的底层组件

- `bitblas/gpu/matmul*.py` 中的架构相关 Schedule
- MMA、WMMA、MFMA tensorize 逻辑
- Dequantize + GEMM 融合内核
- GEMV、Split-K 与动态形状内核
- 手工 GPU 架构判断与调度参数

## 3. 算子迁移顺序

### 阶段一：普通 GEMM 与调用链路

优先实现：

- FP16 × FP16
- BF16 × BF16
- INT8 × INT8
- `M=1`、小 M 和大 M
- NT 布局

该阶段用于打通完整链路：

```text
MatmulConfig
  → TileLang kernel 生成
  → 编译与缓存
  → PyTorch 调用
  → 正确性验证
  → 性能测量
```

阶段目标不是获得主要性能创新，而是建立稳定、可测试、可扩展的后端接口。

### 阶段二：量化 Dequant GEMM

这是项目的核心研究阶段，优先覆盖：

- FP16 × INT4
- FP16 × INT2
- FP16 × NF4
- INT8 × INT4
- group scaling
- zeros / zero-point
- 不同 `group_size`
- 权重布局转换
- 解码与矩阵乘法融合

重点研究：

- 解码数据放置在寄存器、shared memory 或 fragment 中的差异
- 解码操作与 `T.gemm` 的流水线融合
- 不同 GPU 上 tile size、线程数和 pipeline stage 的选择
- LOP3、位运算和特殊数据布局的跨架构表达
- TileLang 是否能够减少原 BitBLAS 中的架构专用代码

### 阶段三：推理常见形状与功能

- GEMV：`M=1`
- 小批量 GEMM：`M=2/4/8/16`
- Prefill：较大 M
- Split-K
- 动态 M
- bias、scaling 与 activation epilogue
- contiguous batching

### 阶段四：跨架构验证

目标测试平台：

- RTX A2000：SM86，当前开发平台
- RTX 3090 或 A6000：SM86
- A100：SM80
- RTX 4090：SM89
- H100：SM90
- AMD MI250 或 MI300X：条件允许时加入

当前 A2000 可用于开发和初步优化，但不足以独立支撑“跨架构兼容性提升”的结论。最终实验至少应包含三种 NVIDIA 架构，最好加入 AMD 平台。

## 4. 项目结构建议

建议在研究分支中逐步形成以下结构：

```text
bitblas/
└── backends/
    ├── base.py
    ├── registry.py
    ├── legacy_tir/
    └── tilelang/
        ├── matmul.py
        ├── dequant_matmul.py
        ├── gemv.py
        ├── splitk.py
        ├── configs.py
        └── tuner.py

testing/python/backends/
└── tilelang/

benchmark/tilelang_migration/
├── shapes.py
├── correctness.py
├── latency.py
└── report.py
```

建立研究分支：

```bash
cd ~/projects/bitblas/BitBLAS
git branch baseline-v0.1.0
git switch -c research/tilelang-backend
```

## 5. 实验评价体系

### 5.1 正确性

- 与 PyTorch FP16/FP32 reference 对比
- 最大绝对误差和最大相对误差
- 随机 shape 测试
- 边界 shape 与不可整除 tile 的 shape
- scaling、zeros 和不同 group size 组合
- 多次随机种子与回归测试

### 5.2 运行性能

- 平均延迟
- P50、P95 延迟
- TFLOPS 或有效 TOPS
- 有效显存带宽
- 与原 BitBLAS 比较
- 与 PyTorch/cuBLAS 比较
- 条件允许时与 Triton、CUTLASS 比较

测量时应包含 warm-up、CUDA synchronize，并固定 GPU 时钟或至少记录温度、功耗和运行环境。

### 5.3 编译与调优成本

- 首次编译时间
- 缓存命中后的启动时间
- 生成代码大小
- 调优候选数量
- 调优总耗时
- 最优配置在不同 GPU 上的可迁移程度

### 5.4 可移植性与工程复杂度

- 同一份 TileLang kernel 支持的 GPU 数量
- 每种 GPU 是否需要独立实现或条件分支
- 架构相关代码行数
- 不同 GPU 上相对于各自基线的性能保持程度
- TileLang 覆盖率和 legacy TIR 回退率
- 新增后端的维护与测试成本

## 6. 消融实验建议

为了形成更有解释力的研究结论，建议逐项比较：

- 无流水线与不同 pipeline stage
- 不同 block M/N/K
- 不同线程数
- 有无 shared-memory swizzle
- 不同解码位置与解码粒度
- 有无权重预变换
- 固定配置与自动调优配置
- 架构专用配置与跨架构通用配置
- legacy TIR 与 TileLang 生成内核

## 7. 主要技术风险

### 7.1 TVM 版本与 ABI 冲突（路线已确定）

BitBLAS v0.1.0 使用较旧的内置 TVM，而 TileLang 0.1.11 已采用更现代的 TVM/FFI 体系。直接在当前环境运行 `pip install -U tilelang` 可能导致：

- `tvm` Python 包互相覆盖
- `libtvm.so` ABI 不一致
- 进程同时加载两份 TVM
- 旧 TIR API 与新 TVM 不兼容

兼容性实验已经完成，确认两套 TVM 不能作为长期运行架构。项目已决定整体迁移到现代 TileLang 所携带的 TVM/FFI，并最终删除 BitBLAS 仓库中的 `3rdparty`。

建议按以下顺序评估：

1. 盘点 BitBLAS 内置 TileLang 后端的现有能力。
2. 确认现有实现依赖的历史 TileLang/TVM 接口。
3. 新建独立的 TileLang 0.1.11 实验容器。
4. 实现并验证一个 FP16 GEMM 最小原型。
5. 逐步迁移 `tvm.tir`、`tvm.tl`、`tvm._ffi`、旧 runtime/wrapper 与缓存接口。
6. 在现代栈恢复 capability matrix 后，删除 `.gitmodules`、打包脚本、Docker 配置和文档中的全部 `3rdparty` 依赖。

当前固定实验组合为 TileLang 0.1.11、apache-tvm-ffi 0.1.10。实验发现 apache-tvm-ffi 0.1.12 与该 TileLang wheel 在当前环境存在重复类型注册问题，因此依赖必须锁定并单独升级验证。

### 7.2 过早追求全面覆盖

同时迁移全部数据类型、布局和集成会使问题难以定位。应先完整做好一个垂直切片：

```text
FP16 × INT4
→ 正确性
→ 编译缓存
→ PyTorch调用
→ 性能优化
→ 两种以上GPU验证
```

完成后再扩展 INT2、NF4、zeros 和动态 shape。

### 7.3 性能可移植性不等于源码可运行

同一份 TileLang 代码能够在不同 GPU 上编译，只能证明功能可移植；只有在不同架构上均达到合理的基线性能，才能证明性能可移植。

## 8. 里程碑与验收标准

| 阶段 | 主要目标 | 验收条件 |
|---|---|---|
| 1 | 冻结基线 | 原 BitBLAS correctness、latency、环境信息完整可复现 |
| 2 | 兼容性原型 | TileLang FP16 GEMM 可通过 BitBLAS API 调用 |
| 3 | 后端抽象 | `legacy_tir`、`tilelang`、`auto` 可切换 |
| 4 | INT4 核心迁移 | FP16 × INT4 正确，性能接近或超过原实现 |
| 5 | 量化能力扩展 | INT2、NF4、scaling、zeros 和 group size 得到覆盖 |
| 6 | 推理形状优化 | GEMV、小 M、Split-K 与动态 M 得到覆盖 |
| 7 | 跨 GPU 实验 | 至少覆盖三种 NVIDIA 架构，最好加入 AMD |
| 8 | 研究总结 | 完成性能、兼容性、编译成本与消融实验分析 |

## 9. 当前进度（更新于 2026-07-08）

### 已完成

- [x] 统一现代 TileLang 0.1.11 运行路径，`bitblas` 导入时显式初始化 standalone TileLang，并由 TileLang 提供现代 TVM/FFI。
- [x] 删除仓库内 bundled TVM submodule，清理安装脚本、MANIFEST、setup 和路径注入逻辑。
- [x] 禁用并清理旧 TIR/TL backend、runtime wrapper、runtime-library generator、legacy tuner 和 Relax tuning pass 的 public surface。
- [x] 建立 `tl_modern` kernel compiler adapter，`Operator` 使用 `compiled_kernel` 作为现代运行时状态。
- [x] Matmul modern path correctness 通过：FP16、INT4、INT4 scaling、UINT4 zeros、UINT4 group。
- [x] Quantization packing 工具与 modern QuantCompress GPU kernel 通过 standalone 测试，并与 Matmul 调用链集成验证。
- [x] `transform_weight()` modern 路径通过 INT4 与 UINT4 group correctness 验证。
- [x] `fast_decoding=True` smoke 通过；当前仍回退到普通 dequant 语义，真实 LOP3 fast decode 作为后续性能功能。
- [x] `MatmulWithSplitK` modern compatibility path 通过 smoke 与 correctness；当前复用普通 Matmul scheduler，真实 split-K partial accumulation 待实现。
- [x] `FlashAtten` modern path 通过 smoke 与 correctness，覆盖 `nnn`、`ntn`、causal/non-causal，误差阈值收紧到 `1e-2`。
- [x] 建立 `research/modern_tilelang/check_modern_matmul_suite.py` 作为当前现代路径总验证入口。

### 当前结论

当前 BitBLAS 主线已经可以在无仓库内 TVM 的环境中使用 standalone TileLang 执行核心 modern 路径。Matmul、dequant Matmul、QuantCompress、weight transform、SplitK compatibility 和 FlashAtten 已具备 correctness baseline。

需要明确的是：SplitK 和 fast decoding 目前是 functional compatibility 或 smoke 覆盖，不代表真实 split-K 调度和 LOP3 fast decode 性能路径已经完成。

### 下一阶段

- [ ] 实现真实 Split-K modern TileLang scheduler，生成 partial accumulation 与 reduction 路径。
- [ ] 实现 LOP3 fast decode modern path，并替换当前 fast_decoding smoke fallback。
- [ ] 扩展 dynamic shape / dynamic M 策略，避免依赖旧 tuning API。
- [ ] 补齐性能 benchmark：Matmul、dequant Matmul、QuantCompress、FlashAtten 与 PyTorch/cuBLAS/历史 BitBLAS 对比。
- [ ] 清理或归档 research 历史文件中旧 TVM 环境记录，避免和当前安装路径混淆。
- [ ] 审计 CUTLASS 依赖；确认 standalone TileLang 能完整提供所需 include 后，再决定是否删除剩余 `3rdparty/cutlass`。

### 删除 bundled TVM 的验收状态

1. [x] 现代环境直接 `import bitblas`，且 TVM 由 TileLang package 提供。
2. [x] FP16 Matmul vertical slice 正确通过。
3. [x] 核心 modern capability suite 通过。
4. [x] setup、安装脚本、MANIFEST 和代码路径不再依赖 bundled TVM。
5. [x] 旧 commit 和历史容器保留为基线复现入口。

## 10. 第一阶段任务清单（历史记录）

- [ ] 保存当前可运行 Docker 镜像与依赖版本
- [ ] 冻结 `baseline-v0.1.0` 分支
- [ ] 建立 `research/tilelang-backend` 分支
- [ ] 生成原 BitBLAS 算子、数据类型和功能覆盖矩阵
- [ ] 建立统一 correctness benchmark
- [ ] 建立统一 latency benchmark
- [ ] 记录 A2000 原始 BitBLAS 基线数据
- [ ] 调查已有 `bitblas/tl/` 与 TileLang 测试代码
- [ ] 建立独立 TileLang 0.1.11 实验环境
- [ ] 实现 FP16 GEMM 最小原型
- [ ] 验证通过 BitBLAS API 调用 TileLang kernel
- [ ] 形成新版后端接口设计文档

## 11. 预期研究贡献

项目最终可形成以下几类贡献：

1. 面向混合精度和量化 GEMM 的 BitBLAS TileLang 后端。
2. 保持 BitBLAS API 与框架集成兼容的渐进迁移架构。
3. Dequantize + GEMM 在不同 GPU 架构上的高性能实现与优化方法。
4. 对 TileLang、legacy TVM TIR、cuBLAS/CUTLASS/Triton 的系统性能比较。
5. 对性能可移植性、编译成本和架构专用代码复杂度的量化分析。

## 12. 参考资料

- [BitBLAS GitHub](https://github.com/microsoft/BitBLAS)
- [TileLang GitHub](https://github.com/tile-ai/tilelang)
- [TileLang 0.1.11 文档](https://tilelang.com/)
- [Ladder: Enabling Efficient Low-Precision Deep Learning Computing through Hardware-aware Tensor Transformation](https://www.usenix.org/conference/osdi24/presentation/wang-lei)

---

本文档应随项目进展持续更新。每个里程碑完成后，建议补充对应 commit、运行环境、测试数据和未解决问题。
