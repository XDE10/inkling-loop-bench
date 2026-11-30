<div align="center">

# LoopBench

**面向多模态循环 MoE 模型的「潜空间循环深度 × 显式推理 × 投机解码」精度–延迟–显存权衡评测基准与系统分析套件**

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Transformers-5.24%2B-FFD21E.svg" alt="Transformers 5.24+">
  <img src="https://img.shields.io/badge/GPU_Verified-Blackwell_G4_96GB-76B900.svg" alt="Blackwell G4 Verified">
</p>

[English](README.md) | **简体中文** | [AGENTS.md（AI 编程代理指南）](AGENTS.md)

</div>

---

**LoopBench** 是一个完全可复现的多模态推理基准测试框架、投机解码实验平台与 GPU 系统剖析工具，围绕 [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)（可变潜空间循环层数）和官方发布版 [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)（固定 3-pass 部署权重）构建。

在 **Phases 1–9** 全周期研究中（累计 `3,000+` 次 NVIDIA RTX PRO 6000 Blackwell 96 GB 真实 GPU 评测、`120` 图独立盲测视觉质检、严格防泄漏折外在线路由、CUDA Event 与 `torch.profiler` MoE 算子剖析、原生 `crop(-n)` 与 Prelude+Pass-1 共享缓存自投机解码、纯 PyTorch 官方 `mtp.safetensors` DSpark 投机基线，以及 `1,920` 步 True-Coda 跨 pass 潜空间探针），LoopBench 系统回答了三个核心问题：

1. **潜空间循环 vs. 显式思维链（CoT）**：在合成统计图、欧氏几何、真实世界 `ChartQA-80` 与高难度数学 `MathVista-Hard-83` 上，控制变量隔离 `loop_num_passes ∈ {1, 2, 3, 5}`（`24 / 36 / 48 / 72` 有效层）与 `reasoning_effort ∈ {none, low, medium, high}` 的因果效应。
2. **循环 MoE 推理的系统物理机制**：定量揭示非共享 `DynamicCache` 在 `1024`-token 滑动窗口内以 `+48 KB/tok/pass` 线性膨胀、`SparseMoE` 占 Decode 算子耗时 **`55.2%`**，以及并行验证（`seq=1 → 5 → 8`）如何触发 **MoE 专家扇出**（每层活跃独立专家数 `8.0 → 17.5 → 24.1`）。
3. **投机加速上限与零训练方案边界**：纯 PyTorch 还原官方 `mtp.safetensors` **DSpark**（54/54 完整权重）在 `varloop` 达到 **`1.911×`**（`K=5`，单题峰值 `3.211×`）、在 `Inkling-2-Mini` 达到 **`2.073×`**（`K=7`，`3.538 tok/rnd`），根因在于 DSpark 单草稿 token 仅需 `0.56 ms` CUDA，比 `loop=1`（`25.10 ms`）便宜 **`44.8×`**；同时，**零训练 Prelude+Pass-1 共享缓存自投机**将活跃缓存层减少 **`-25%`**（`72 → 54`）、峰值显存降低 **`-1.73 GB`**、Prefill 加速 **`-25.8%`**、并行 Verify 加速 **`-32.4%`**，并在 `K=6/8` 超越独立缓存基线，同时诚实证明了 `24L` 草稿在 `K=4` 处受 Draft 自身瓶颈制约（`1.075×`）。

> **精度与加载路径透明声明**：两个锁定模型仓在 HuggingFace 上原生存储 NVFP4/MXFP8 + BF16 混合权重（约 `19.5 GB`）。在原生 HuggingFace `transformers 5.24.1`（未集成外部 NVIDIA ModelOpt 量化核）下，Phases 2–9 所有 GPU 实测均在 **BF16 回退路径** 上执行（显存占用约 `50.6–57.1 GB`），经权重核验确认 **`0` missing、`0` unexpected、`0` mismatched keys**（详见 [`model_load_reports.json`](artifacts/phase8a_mini/model_load_reports.json)）。

---

## 1 分钟快速上手（无需 GPU）

下载仓库后无需配置任何硬编码路径或 `PYTHONPATH`，三条命令即可完成环境自检、全链路 CPU 端到端冒烟评测与单元测试：

```bash
git clone https://github.com/XDE10/inkling-loop-bench.git
cd inkling-loop-bench
python -m pip install -e ".[dev]"

# 1. 自动检查 Python / PyTorch / Transformers / CUDA / 显存就绪状态
loopbench doctor

# 2. ~3 秒零 GPU 端到端评测（输出自动写入已被 git 忽略的 runs/quickstart/）
loopbench quickstart

# 3. 运行精简后的全套核心单元测试
pytest -v
```

---

## 一键 GPU 复现

原生 HF BF16 回退路径需要 `>=64 GB` 显存的 CUDA GPU（如 RTX PRO 6000 Blackwell 96 GB、H100 / A100 80 GB）。所有 GPU 指令均会**自动在 `data/` 下物化确定性数据集**，并将**运行结果默认输出到 `runs/`**，绝不覆盖仓库中已验证的 `artifacts/phase*/` 证据文件。

```bash
# 安装 GPU 推理依赖（PyTorch + Transformers + Safetensors + Accelerate）
python -m pip install -e ".[gpu]"
loopbench doctor

# 可选：预先构建确定性真实世界验证集（MathVista-Hard-83 与 ChartQA-80）到 data/
loopbench prepare-data

# Phase 9 B1：官方 mtp.safetensors DSpark 基线（varloop + Inkling-2-Mini）与 torch.profiler MoE 剖析
loopbench run b1 --include-mini

# Phase 9 B2：零训练 Prelude+Pass-1 共享缓存自投机消融（K=2,4,6,8）
loopbench run b2

# Phase 8A / 8B / 8C：官方 Inkling-2-Mini 评测、原生 crop(-n) 自投机解码、True-Coda 跨 pass 探针
loopbench run mini --batch-size 4
loopbench run spec
loopbench run probes

# Phase 7B / 7C：MathVista-Hard-83 2×2 网格评测与 Blackwell CUDA-Event GPU 系统微基准
loopbench run mathvista --efforts low,medium --passes 1,3
loopbench run systems

# Phases 2–5：硬件探针、smoke-48、synth-240 主实验、effort48 + ChartQA-80 套件
loopbench run phase2
loopbench run smoke48
loopbench run synth240
loopbench run phase5
```

> `loopbench run <suite>` 之后追加的所有命令行参数会自动透传给底层脚本（例如 `loopbench run b1 --draft-ks 3,5,7 --max-new-tokens 256 --out runs/my_b1`）。

---

## Inkling 预填充分类器

冻结的 v2 策略在生成前根据图像和提示选择 2 圈或 3 圈。在 36 道留出题上，它和固定 3 圈均答对 24 道，计入路由开销后，平均每题从 76.0 秒降至 66.8 秒。策略绑定固定版本的 Varloop 模型，并按 MathVision 和 ChartQA 校准。其他来源默认用 3 圈。

```bash
loopbench route-prefill --policy artifacts/prefill_router/inkling-v2.json --image question.png --prompt "What is the value shown? Answer with a single number." --source chartqa --classify-only
```

去掉 `--classify-only` 即可生成答案并报告请求耗时。对已校准来源，分类和生成都使用 GPU。JSON 输出单独报告模型加载时间。

---

## 仓库目录结构

```text
inkling-loop-bench/
├── README.md                  # 英文主文档
├── README_ZH.md               # 简体中文文档（本文件）
├── AGENTS.md                  # 面向外部 AI Coding Agents 的部署、规范与防呆指南
├── LICENSE                    # Apache-2.0 开源协议
├── pyproject.toml             # 包配置、可选依赖（[gpu]/[dev]/[all]）、`loopbench` CLI 与 pytest 配置
├── configs/                   # 锁定 commit SHA 的评测 YAML 配置（mock/smoke/synth240/phase5/7/8）
├── src/loopbench/
│   ├── cli.py                 # 统一一键 CLI（`doctor`, `quickstart`, `prepare-data`, `run`）
│   ├── config.py              # 配置严格校验与模型 commit SHA 锁定守卫
│   ├── runner.py              # 断点续跑、容错恢复的评测执行引擎
│   ├── storage.py             # 原子化 JSONL 存储与末尾截断自动修复
│   ├── grading.py             # 数值/LaTeX/分数/科学计数法解析与 5 分类错误体系
│   ├── metrics.py             # 按 image_id 聚类的配对 Bootstrap 95% CI + 精确 McNemar 检验
│   ├── report.py              # 自动汇总 JSON / Markdown 报告与帕累托图生成
│   ├── oracle.py              # 离线路由与级联理论上限分析器
│   ├── online_router.py       # 严格防泄漏折外在线路由（5-Fold、LOTO、零样本迁移）
│   ├── speculative.py         # 原生 crop(-n) loop=1->3 自投机解码引擎（Phase 8B）
│   ├── shared_cache_spec.py   # 零训练 Prelude+Pass-1 共享缓存自投机引擎（Phase 9 B2）
│   ├── dspark_mtp.py          # 纯 PyTorch 官方 `mtp.safetensors` DSpark 投机引擎（Phase 9 B1）
│   ├── probes.py              # True-Coda + logit_softcap 跨 pass 潜空间收敛探针（Phase 8C）
│   ├── backends/              # `mock`、`transformers`（零重载原地切换循环层数）、`openai_compat`
│   └── data/                  # 确定性合成题生成器（v1+v2）、ChartQA-80 与 MathVista-Hard-83 构建器
├── scripts/                   # 各阶段独立运行脚本（均支持零参数一键运行，自动输出到 `runs/`）
├── tests/                     # 5 个高内聚核心测试模块（`pytest -v` 约 6 秒跑完，无 GPU 时自动跳过 torch 测试）
├── artifacts/                 # 只读精简版已验证 GPU 汇总 JSON、CSV 与论文级图表（Phases 2–9）
├── reports/                   # 全阶段详尽技术报告（Phases 1–9 + 盲测质检报告）
└── docs/                      # 锁定评测设计方案（`FINAL_PLAN.md`）
```

> `data/`（自动物化的数据集）与 `runs/`（新产生的运行日志与结果）均已列入 `.gitignore`，确保本地复现与已归档的官方证据完全隔离。

---

## 全阶段核心实证汇总（Phases 1–9）

| 阶段 | 实验范围与数据集 | 核心实证结论（附严格统计控制） | 详细报告 |
| :---: | --- | --- | --- |
| **1** | 确定性 CPU/mock 流水线、12 模板生成器、崩溃可续跑 JSONL、5 类错误分类、聚类 Bootstrap CI + 精确 McNemar | 锁定 Schema v2；解析器经全量 `32` 份历史 GPU JSONL 回归校验（仅 `chartqa-011-q2` 1 处预测变更，`0` 处精度变化） | [phase1_cpu_mock.md](reports/phase1_cpu_mock.md), [FINAL_PLAN.md](docs/FINAL_PLAN.md) |
| **2** | Blackwell G4 硬件验证、`loop=1` vs `loop=3` 前向钩子因果验证、后端门控与解码诊断 | 验证原地零重载 `24L → 48L` 切换（`loads=1`）；锁定 `Transformers` 基准后端与 `temperature=0.0` | [phase2_g4_probe.md](reports/phase2_g4_probe.md) |
| **3** | `smoke-48` 循环深度曲线（`loop ∈ {1,2,3,5}`，`192` 次评测）+ `blank` / `mismatched` 视觉防泄漏门控（`96` 次） | 通过视觉真接地门控（正确图 `97.9%` vs. 空白图 `0.0%` / 错配图 `2.1%`）；`3×` 循环深度仅增显存 `+0.34%` | [phase3_smoke48.md](reports/phase3_smoke48.md) |
| **4** | 主合成基准 `synth-240`（`120` 图 × `2` 题，`24` 类模板，`960` 次 GPU 评测）+ 独立盲测多模态质检（`120/120` 清晰，`97.5%`） | `93.75% → 95.42%`（`loop=1→5`，McNemar `p=0.481`，P50 延迟 `3.62×`）；总错题 `15/17/15/11`（答错 `10→5`，截断 `5/10/8/6`）；CoT 缩短 `-10.9%`；显存仅 `+0.48%`（`+243 MB`）；`trigger_synth320=false` | [phase4_synth240.md](reports/phase4_synth240.md), [argon_multimodal_audit.md](reports/argon_multimodal_audit.md) |
| **5** | **5A**：`4×3` 显式推理 × 潜空间循环矩阵（`effort48`，`576` 次）。**5B**：真实世界 `ChartQA-80` 泛化集（`320` 次） | **5A**：`low + loop=3` 达峰值 `97.9%`（`47/48`，`0` 答错，比 `low+loop=1` 高 `+8.33%`、P50 降 `-26.7%`），但精确 McNemar 不显著（`p=0.125`，`4/0` 翻转均为成对红色 `?` 干扰项）。**5B**：`ChartQA-80` 在 `loop=1` 即饱和（`90.0%` relaxed / `92.5%` pct-norm，快 `3.89×`） | [phase5_effort_holdout.md](reports/phase5_effort_holdout.md) |
| **6** | 基于 Phases 4–5 全量轨迹的离线路由/级联理论上限 + 跨 pass CoT 翻转机制解剖 | 离线路由上限在 `synth-240` 达 `98.75% @ 3.38×` 加速（省 `70.4%` GPU-s），在 `effort48` 达 `2.09×`；揭示 3 类 CoT 翻转机制（目标纠偏、像素刻度过度校准、高 effort 截断） | [phase6_oracle_systems.md](reports/phase6_oracle_systems.md) |
| **7A** | 严格防泄漏折外在线路由（按 `image_id` 5 折、LOTO `k=24`、零样本跨库迁移，共 `1,856` 条轨迹） | 暴露 Oracle Gap：基于 Pass-1 后的 CoT 级联在 `synth-240` 失效（`93.3%–94.6%`）；`PreGen Ridge` 域内达 `96.25% @ 2.24×`，但权重审计揭示其依赖合成题面结构 | [phase7a_online_routing.md](reports/phase7a_online_routing.md) |
| **7B / 7C** | **7B**：高难真实集 `MathVista-Hard-83`（`2×2` 网格 `332` 次 + `83` 次空白图对照）。**7C**：Blackwell CUDA-Event 拆解、`bs ∈ {1,2,4,8}` 与 KV 缓存消融 | **7B**：`low_loop3`（`85.54%`，截断 `7→1`，CoT `-25.4%`）点估计优于 `medium`（`78.31%/83.13%`）与 `low_loop1`（`83.13%`，`p=0.727` 不显著）；空白图仅 `6.02%`（`+77.11 pp` 真实视觉增益）。**7C**：`DynamicCache` 在 `<=1024` 滑窗内增 `+48 KB/tok/pass`（超窗后 `~8 KB/tok/pass`）；`bs=1→8` 解码吞吐提升 `5.07×–5.76×`（`151.1 / 71.1 tok/s`）且显存控制在 `51.8 GB` | [phase7b_mathvista_and_7c_systems.md](reports/phase7b_mathvista_and_7c_systems.md) |
| **8** | **8A**：官方 `Inkling-2-Mini`（`48L`，`329` 次评测 + `bs=1/4` 对照 + 系统探针）。**8B**：原生 `crop(-n)` 自投机 `loop=1→3`。**8C**：True-Coda + `logit_softcap` 探针（`1,920` 步） | **8A**：Mini 在 `MathVista-83 (low)` 达 `87.95%`（`+2.41 pp` vs varloop，`p=0.727`），`ChartQA-80` 达 `90.0% / 92.5%`。**8B**：原生 `crop(-n)` 将回滚开销压低 **`140×`**（`14.3% → 0.13%`），端到端净加速 **`1.077×`**（`K=4`，峰值 `1.28×`）；`draft=3` 对照证伪“逻辑 bug”，证实非比特精确（`2–4/10`）源于 BF16 `seqlen>1` vs `seqlen==1` 与 MoE 路由漂移。**8C**：熵从 `0.518 → 0.459`（`p1→p3`）后平台化；离线 `entropy <= 0.30` 省 **`27.2%` 总层访问**（单步保真 `99.84%`） | [phase8_mini_speculative_probes.md](reports/phase8_mini_speculative_probes.md) |
| **9** | **B1**：官方 `mtp.safetensors` DSpark（`varloop K∈{3,5,7}` + `Inkling-2-Mini K=7`）与 `torch.profiler` MoE 剖析。**B2**：零训练 Prelude+Pass-1 共享缓存自投机消融（`K∈{2,4,6,8}` + 同卡 P8B 锚点） | **B1**：DSpark（54/54 完整张量）在 `varloop` 达 **`1.911×`**（`K=5`，Draft 仅 `2.2%`，Verify `94.0%`，单题峰值 `3.211×`）、在 `Inkling-2-Mini` 达 **`2.073×`**（`K=7`，`3.538 tok/rnd`，`5/10` 比特精确）；`torch.profiler` 量化 MoE 专家扇出（`8.0 → 17.5 → 24.1` 独立专家/层，`SparseMoE = 55.2%`）与 **`44.8×`** 草稿成本鸿沟（`0.56 ms` vs `25.10 ms`）。**B2**：分段前向误差 **`0.000000`**；活跃缓存 **`72 → 54 (-25%)`**，显存 **`-1.73 GB`**，Prefill **`-25.8%`**，并行 Verify **`-32.4%`**；在 `K=6/8` 超越 P8B（`1.070×/1.028×`），并明确界定 `24L` 草稿在 `K=4` 仍受 Draft 制约（`1.075×`） | [phase9_mtp_and_shared_cache_spec.md](reports/phase9_mtp_and_shared_cache_spec.md) |

---

## 核心可视化图表

![Phase 9 总对比：官方 DSpark MTP vs 零训练共享缓存自投机](artifacts/phase9_spec/phase9_master_comparison.png)

![Phase 8A 官方 Inkling-2-Mini vs 研究版 Varloop 对比](artifacts/phase8a_mini/mini_vs_varloop.png)

![Phase 8B 原生 Crop 自投机加速比与接收率](artifacts/phase8b_speculative/speculative_speedup.png)

![Phase 8C True-Coda 跨 Pass 潜空间收敛与离线早退分析](artifacts/phase8c_probes/latent_probes_early_exit.png)

![Phase 7B MathVista-Hard-83 精度–延迟帕累托前沿](artifacts/phase7b_mathvista/report/pareto_mathvista_hard.png)

![Phase 7C Blackwell GPU 系统微基准剖析](artifacts/phase7c_gpu_systems/gpu_systems_microbench.png)

---

## 锁定评测协议与方法学边界

- **锁定模型版本**：`thinkingmachines/TML-d24-varloop-research` @ `c90921bd5f78df6c8168173b9f8a3a850320c594` 与 `thinkingmachines/Inkling-2-Mini` @ `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`。
- **解码策略**：确定性贪婪解码（`temperature=0.0`, `top_p=1.0`, `repetition_penalty=1.0`），主评测 `max_new_tokens=2048`（Phase 8B/9 投机延迟扫描为 `256`），默认 `concurrency=1`（Phase 8A `bs=4` 单独披露）。
- **统计严谨性**：所有关键对比均同时报告按 `image_id` 聚类的配对 Bootstrap 95% 置信区间（`B=5000`）与精确双边 McNemar 检验，配合预声明的 `synth-320` 扩样规则和 `blank` / `mismatched` 视觉真接地对照。
- **诚实边界说明**：
  - *BF16 Eager 回退 vs. 生产量化引擎*：原生 HF `transformers 5.24.1` 运行于无原生 NVFP4/PagedAttention 内核的 BF16 路径；生产环境同卡吞吐参考（vLLM `157 tok/s`、DSpark `190.6 tok/s`）可对照 HuggingFace 官方 Blackwell 博客。
  - *小样本统计显著性*：`synth-240`（`loop5 − loop1`, `p=0.481`）、`effort48`（`low+loop3` vs `low+loop1`, `p=0.125`, `4/0` 红色 `?` 干扰项）以及 `MathVista-Hard-83`（`+2.41 pp`, `p=0.727`）均如实披露不显著性，不做夸大宣称。
  - *离线早退上界*：Phase 8C 的 `27.2%` 层访问节省（`99.84%` 保真度）属于 Teacher-Forced 单步离线理论上限，未计入在线多步自回归漂移与跳层导致的缓存陈旧效应。

---

## 引用与开源协议

本项目基于 [Apache License 2.0](LICENSE) 开源。若本项目代码、数据集或投机解码 / MoE 剖析结论对您的研究或工程有所帮助，欢迎引用：

```bibtex
@misc{loopbench2026,
  title  = {LoopBench: Measuring Accuracy-Latency-Memory Trade-offs of Latent Looping, Explicit Reasoning, and Speculative Decoding in Multimodal Looped-MoE Models},
  author = {XDE10},
  year   = {2026},
  url    = {https://github.com/XDE10/inkling-loop-bench}
}
```
