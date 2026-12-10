# 双边质量匹配学习台

输入两组加权嵌入，计算双边总质量相同的连续概率耦合。成本为嵌入平方距离乘正尺度，熵正则约定为每条边质量乘其自然对数减质量。学习器根据最优耦合学习一个成本尺度，使用带动量的更新。数据并行进程负责不同完整问题。

需要 Python 3.9+、C++20 和 Make，无第三方运行时依赖。本机验证为 Mac16,10 ARM64、16 GiB。ASan 使用可加载动态运行库的 Python 3.11。

```sh
make check
make bench
make sanitize
python3 masslab.py fixture > demo.ndjson
python3 masslab.py solve demo.ndjson --chunk 1
python3 masslab.py report demo.ndjson
python3 masslab.py train demo.ndjson --workers 2 --save model.json
python3 masslab.py train demo.ndjson --model model.json
```

每行严格 JSON 对象，字段为 id、x、y、a、b、epsilon。x 和 y 为同维有限实数矩阵。a、b 为严格正有限质量向量，总质量相同。epsilon 为正正则强度。行必须以换行结束，UTF-8 字节可任意分块，重复对象键报错。求解输出质量矩阵、正则目标、势、残差和收敛状态。未收敛结果可诊断，不能用于训练。基线限制为完整稠密成本和正质量边际。

## 跨持有者的一次全局耦合训练（`holders.py` / `distributed.py`）

原 `masslab.py train --workers N` 是**数据并行**：每个进程领到一条完整记录、独立求解完整的 n×m 问题。若把同一个源集合按设备切开、让每个持有者各自与**完整目标**匹配再合并，目标边际 `b` 会被每个分片重复使用（各分片都单独满足完整 `b`），合并结果不代表任何全局匹配。

新增的跨持有者训练把 32 个源点切成互斥分片（验收场景为连续切片 **3 / 7 / 22**，三个持有者），所有分片共同求解**同一个**熵正则耦合：目标边际 `b` 只在全局满足一次。协议与 `native.cpp:balance` 的 Sinkhorn 势更新逐轮同构：

1. 协调者持有共享目标势 `g`（初值 0）；每个持有者只用本地源点 `x_h`、本地质量 `a_h` 和共享目标 `y` 计算本地成本 `C_h = exp(θ)·dist²(x_h,y)`，由原生内核 `holder_phase` 得到本地源势 `f_h` 与目标维（m=24）的局域 log-sum-exp `LSE_h(j)`。
2. 协调者对三个 `LSE_h` 做稳定归约得到全局列 LSE，更新唯一的一组目标势 `g_raw = ε(log b − LSE)`，并取全局源 0 所属持有者的 `f[0]` 作为规范位移 `shift`，广播 `g = g_raw + shift`。
3. 每个持有者用 `holder_assess` 在本地构造自己的耦合行、本地行残差、目标列质量和梯度贡献 `Σ scale·d·p`；协调者汇总列质量与残差判定收敛（阈值与集中式相同 `tol=1e-10`）。收敛后各持有者才回传本地计划行用于组装全局目标。
4. 更新严格复用 `masslab.step` 的尺度/动量约定：`velocity = 0.8·velocity + gradient/总质量`，`θ = θ − 0.01·velocity`；三轮中 `θ` 连续更新，成本尺度 `exp(θ)` 逐轮变化。

**分布边界**：持有者只保留本地源点、本地质量与更新贡献；目标点 `y,b` 可共享；逐轮跨进程消息只有长度 m 的目标维向量、标量位移/残差/梯度，以及收敛后的本地计划行。完整源特征矩阵（n×2）和完整成本矩阵（n×m）从不集中到协调者；线边界由 `tests/test_holders.py::WireBoundary` 记录校验。

**到达资格**：集群先声明有序分片计划与期望持有者 id；`HolderCluster` 在全部期望持有者 `arrive`（进程后端为完成预载握手）之前，`solve/train_round/train` 一律抛 `NotReadyError`（未齐不能更新）。到达/注册顺序只是排列，规范分片顺序不变，因此 `(2,0,1)` 等迟到顺序得到与规范顺序完全相同的目标与更新（有测试）。

两种传输共用同一协议：

- `HolderCluster.direct(...)`：进程内持有者，无 IPC，用于确定性对照与快速门禁；
- `HolderCluster.process(...)`：每个持有者一个**常驻 OS 进程**（fork/Pipe，启动一次、预载分片与原生库），三轮求解更新复用进程；协调者先向所有管道发令再统一收答，每轮同步只付一次 RTT。

`distributed.py` 是同实现的别名词面（`CrossHolderCluster`、`DistributedCluster`、`cross_holder_train` 等）。

### 验收场景与指标

固定种子 18、32 源点、24 目标点、二维、三分片 3/7/22、ε=0.3、初始 θ=0/v=0、rate=0.01、momentum=0.8，连续三轮：

```sh
make bench-cross            # 进程后端，11 个三轮序列取中位，门禁 7.09 ms / 1e-7
python3 bench_cross.py --backend both --repeats 21
python3 bench_cross.py --backend direct
python3 -m unittest tests.test_holders -v
```

本机（Linux aarch64，OrbStack）实测：进程后端三轮总耗时中位约 **3.4–4.4 ms**（限 7.09 ms），直接后端约 **1.5 ms**；与集中式 `masslab.evaluate/step` 链路相比，三轮的完整计划、目标势、目标边际、梯度、θ、velocity 最大误差约 **1e-15 ~ 1e-16**（限 1e-7）。`bench_cross.py`  stdout 为纯 JSON 报告，人类可读摘要走 stderr，门禁失败时退出码非 0。

测试覆盖：固定场景三轮逐量对照；仅含单一簇的分片（三个紧簇大小恰为 3/7/22）与重复退化点；空持有者（如 `(0,7,25)`、`(0,0,32)`）；非等大小与任意洗牌分区；成本尺度更新后的连续步骤；到达排列与未齐拒绝；真实进程后端（含空持有者进程、乱序到达）；线边界形状；ASan/UBSan 下的分片内核。另有 `/tmp` 外的 150 组随机差分模糊（非均匀质量、ε∈[0.05,1]、尺度、h≤7、空分片、四步变参链路）全部机器精度通过。

最小用法：

```python
from masslab import fixture
from holders import HolderCluster

row = fixture(32, 24, seed=18)          # 与集中式对照同一份数据
with HolderCluster.process(row, (3, 7, 22)) as cluster:
    model, rounds, times_ms = cluster.train(rounds=3)
    for r in rounds:
        print(r.solution.iterations, r.solution.residual,
              r.solution.gradient, r.model["theta"])
```
