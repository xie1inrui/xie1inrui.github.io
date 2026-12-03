# 代码仓定位
<!-- 这是一个链接，标题为：https://github.com/vllm-project/vllm/tree/main/vllm/v1/hisparse -->
[**https://github.com/vllm-project/vllm/tree/main/vllm/v1/hisparse**](https://github.com/vllm-project/vllm/tree/main/vllm/v1/hisparse)

**HiSparse**<font style="color:rgb(15, 17, 21);">是 vLLM 主仓内建的一套面向长上下文稀疏模型的 KV Cache 分级管理机制，</font><u><font style="color:rgb(15, 17, 21);">维护 Host 侧逻辑块映射、驻留状态和缺页补充决策</font></u><font style="color:rgb(15, 17, 21);">，与调度器、KV cache manager 协同，定义 HiSparse 运行时接口；它不绑定具体硬件，也不直接执行 NPU 上的搬运。</font>

**<u><font style="color:rgb(15, 17, 21);">vLLM-Ascend</font></u>**<u><font style="color:rgb(15, 17, 21);"> 是一个独立的 Python 插件库</font></u><font style="color:rgb(15, 17, 21);">，它实现 vLLM 的硬件插件接口，把 vLLM 的引擎能力（包括 HiSparse 这套核心逻辑）适配到昇腾 NPU 上执行，本质上是 vLLM 在昇腾硬件上的适配层与执行后端</font>

<!-- 这是一个链接，标题为：https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/hisparse -->
[https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/hisparse](https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/hisparse)

**<font style="color:rgb(15, 17, 21);">vLLM 中有 HiSparse 的核心实现，vLLM-Ascend 是让 vLLM 及其 HiSparse 能力能在 NPU 上跑起来的 Python 插件库（内部也会配合 C++ 自定义算子）</font>**<font style="color:rgb(15, 17, 21);">；使用时由 vLLM 负责调度和 HiSparse 核心流程，Ascend 插件负责把这些落到昇腾 NPU 上执行。</font>

# TopK算子
```python
[保留] vLLM Scheduler
  请求和 token 调度
  ↓
[保留] Core HiSparse
  KV 页生命周期、共享 Indexer 分组、跨层预取调度
  ↓
[保留] vLLM-Ascend Worker / Attention
  准备模型输入和 KV 元数据
  ↓
┌─ 上游 NPU 基线 ──────────────────────────────
│  QLI-v2 → 完整 TopK
│  → AscendC Resolver：4Q 去重、选槽
│  → Triton Gather：读映射 Host 内存
│  → 等本层 ready event
│
└─ 拟接入：用现有 KVIP LIFetch 替换同层执行链 ───
   窗口打分 → 候选去重、选槽 → AIV 提前发 URMA READ
   → 后续窗口继续打分
   → Final TopK → 去重补取 → 等早取和补取的 CQ
   → [新增适配] 向 HiSparse 发布逻辑 TopK、已搬覆盖范围、
                对应物理槽和就绪状态
  ↓
[保留] Ascend SFA
  消费已就绪的物理槽
```

# 共享 HBM BlockPool
**HiSparse 的优势在于把主 Attention KV 的容量做成跨请求可调度的共享资源。**

```python
vLLM 初始化
  可用 KV HBM ÷ 每物理 block 字节数 → 固定数量的 block
                               │
                               ▼
                       共享 HBM BlockPool
         ┌─────────────────────┼─────────────────────┐
         ▼                     ▼                     ▼
     Indexer block       Attention Resident      Attention Hot
     存 K + scale         存原始连续 token 页       存按需取回的历史行
     随序列增长            新 KV 先写到这里           一页可混装多个旧页的行
         │                     │                     ▲
         │                     └── D2H 镜像 ──► Host ─┘
         │                            独立的 Host 页池    Decode miss 才取
         └── 给当前 query 算逻辑 TopK
```

# Resident-> Hot
**HiSparse 和 PagedAttention 的收益方向一致，还多了一层主动回收。** PagedAttention 让请求按实际增长拿页。HiSparse 进一步让**仍在运行的长请求**把已有 Host 副本的旧 Attention 页让出来，给别的请求用。长短混跑时，池宽裕的短请求可以只拿实际用的 Resident 页，长请求在压力下可以让出大部分旧 Attention 页。

## 算例设定
沿用 Ascend 的 **128-token 页、MTP3/Q4、Top2048**。默认 Hot 有 `(4+1) × 2048 = 10,240` 行，所以**每请求、每 Hot 组需要 80 个物理 block**。下面用一个设备级算例，假设共享池有 **20,000 个 block**、Attention 有 **20 个 Resident/Hot 组**。

在这个算例里，**一份 Hot 要 **`**80 × 20 = 1,600**`** 个池 block**。低水位是 `max(20,000 ÷ 10, 1,600) = 2,000`。**2,000 是开始切换的信号，1,600 是给一个请求分配完整 Hot 要花的页数。** 设 PP1 + async、每步最多 16,384 token，Resident 窗口是 `2 × 16,384 ÷ 128 = 256` 页/组。这样下面的 A 持有 216 页/组，还没碰到自己的窗口，可以单独看到**全池低水位**触发的效果。 

| 请求 | 此时的状态 |
| --- | --- |
| **A，约 27K，正在 Decode** | 216 个逻辑 Attention 页仍有原始 Resident 映射，没有 Hot。假设除最新两页外，旧页的 Host 副本都已经有效。 |
| **C，约 64K，正在 Decode** | 已有 Hot。旧历史大多靠 Host + Hot，最近两页继续保留 Resident，Indexer 随上下文增长。 |
| **B，13,300-token 新 Prompt** | 等待 Prefill。无前缀命中，需要 `104 × (20 Resident 组 + 1 Indexer 组) = 2,184`个设备 block。 |


## step t · C 跨页，池低于水位，A 开始申请 Hot
```plain
第 t 轮开始                                      池里空闲 2,015 块

A 的新 token 还能写进现有尾页                   	新拿 0 块
C 的新 token 跨到下一页                         新拿 21 块
   └─ 20 个 Attention Resident block + 1 个 Indexer block

本轮分配后                                       空闲 2,015 − 21 = 1,994

B 需要 2,184 块                                 本轮进不来，继续等

Coordinator 检查本轮已调度的请求
   ├─ 先看 A：1,994 < 2,000，A 没有 Hot         → 标记 require_hot
   │          A 的旧 Resident 此时仍然全部保留
   └─ 再看 C：C 已经有 Hot
              跨页后，原来倒数第二页退到活动尾部之外
              如果 Host 副本有效，可以归还该页在 20 个组里的 block

第 t 轮结束                                      空闲 1,994 + 20 = 2,014
                                                 A 的申请标记保留
```

**C 的增长造成了压力，A 因这次压力开始切换。** 低水位针对全池，检查针对本轮已调度的请求。这个例子里，C 后来归还了 20 块，水位又回到 2,000 以上，但 A 已经被标记，下次分配仍会计入它的 Hot。B 此时在等待队列里，尚未参与这一轮的驻留检查。 

## step t+1 · A 拿到 Hot，旧页入队，但 A 仍能读原页
```plain
第 t+1 轮开始                                    空闲 2,014 块

A 先拿 1,600 块 Hot                              空闲 414 块
B 此时尝试准入，仍需要 2,184 块                  本轮继续等

本轮分配结束，Coordinator 再检查 A
   │
   ├─ A 的所有 Hot 组现在都已就绪
   ├─ 保留最近 2 个逻辑 Resident 页
   └─ 其余 214 页已有有效 Host 副本
        → unpin 214 × 20 = 4,280 个物理 block
        → 假设 A 是唯一持有者，每块引用计数 1 → 0
        → 追加到空闲队列尾部

空闲队列     [原先可分配的 414 块 | A 刚 unpin 的 4,280 块]
下一轮可用                                        4,694 块
```

**这时 A 已经有 Hot，但它还可以全从 Resident 读。**`<font style="background-color:#FBDFEF;">unpin</font>`<font style="background-color:#FBDFEF;"> 撤掉的是「这块页必须留给 A」的引用，页表和原来的字节都还在。本轮即使 TopK 选中 A 刚退队的某一页，Resolver 仍然可以原地读</font>。<u>A 的 1,600 个 Hot block 也没有预填这 4,280 个旧 block 的数据</u>，还有一项成本：**A 必须先有 1,600 块可用，才能随后释放 4,280 块**。

## step t+2 · B 领走部分旧页，A 才逐步靠 Hot 读历史
```plain
第 t+2 轮开始                                    空闲 4,694 块

B 获准 Prefill，向池拿 2,184 块
   → 先领走前面的 414 块
   → 再领走 A 已 unpin 页中的 1,770 块
   → 剩余空闲 2,510 块

假设 B 领走了 A 的逻辑第 200 页对应的 block
   → 分配器触发复用回调，清掉 A 的第 200 页 Resident 映射
   → worker 在本轮 forward 前应用页表更新
   → B 把领到的物理 block 当作自己的页使用

同一轮 A 继续 Decode
   ├─ TopK 选中逻辑第 8 页的一行，旧页还没被领走
   │    → 直接读原 Resident，哪怕它已经在空闲队列里
   │
   └─ TopK 选中逻辑第 200 页第 6 行，原页已经被 B 领走
        ├─ A 的 Hot 有这行 → 直接读 Hot
        └─ A 的 Hot 也缺   → 从 Host 只取第 6 行，填进 A 的一个 Hot 槽
                              这一页其余 127 行本次不用搬
```

**<font style="background-color:#FBDFEF;">B 从池里拿走的是 A 让出的整块物理内存，A 从 Host 拿回的是自己 Decode 真正用到的 token 行。</font>**<font style="background-color:#FBDFEF;"> </font>

# 对比：
### 低开销
**Host 副本提前准备**，旧页符合条件时，归还可以先只改引用。**页还在队列时继续读原址**，避免一申请 Hot 就人为制造一批 miss。**复用只改有变化的页表项，Decode 只搬选中的缺行**，因此放出一整页空间，原请求以后补回的是自己用到的**内容**。

### 成本：
从resident切换到hot时，需要先申请hot，一批请求同时申请时会有瞬时占用峰值。**本层的冷 miss 仍会让 SFA 串行等数据**。层内串行，share index 层间可预取。

# 差异
hot cache初始化：

dsa在prefill转向decode时，hot直接为空，hisparse从resident转向hot时，虽然hot中也为空，但是没被回收的resident仍然可以支持直接从hbm读取；页被复用多少和本步要搬多少，是两个独立的量；

优化点：

如果识别到某个resident block命中率很高，是非常适合的hot cache block候选，是否可以把它收回？



```plain
当前 Decode  QLI-v2 → Resolver   → Triton Gather → 本层 ready → SFA
目标 Decode  QLI-v2 → 适配版 LIDU → KVAF BatchGet  → 本层 ready → SFA

① 接入 HiSparse 现有输入
│
│  [同值，改 shape]
│    global_indices[T,K] ↔ topk_indices[T,1,K]
│    每个元素仍是请求内逻辑 token。
│
│  [同义，换编码]
│    request_ids[T] + num_valid_rows[1] ↔ actual_seq_lengths_query[B]
│    例：有效 Q 的归属 [0,0,0,0,1,1] ↔ 累计结束位置 [4,6]。
│
│  [同义，换状态来源]
│    request_state_indices[req] ↔ req_pool_entries[req]
│    都把本步请求行 req 翻译成持久状态行 state。
▼
② 适配版 LIDU 判定 Resident / Hot
│
│  [新增到 LIDU] resident_block_table[state, 逻辑页]
│    ├─ Resident hit → 直接记录该 Q 要读的原始 HBM 行
│    └─ Resident miss
│         → [换 Host 寻址] source_block_table[req, 逻辑页]
│         → 得到 Host 行 ID h = Host 页号 × 页大小 + 页内偏移
│         │
│         → [新增内部正向索引] (Indexer group, state, h) → 候选槽 s
│         │   承接原 token_to_slot 的查槽职责，只索引 Hot 中的内容。
│         │
│         → [复用反向表] device_global_indices[state, s] ↔ slot_to_token_pool
│             HiSparse 表值是 Host 行 ID。读出 tag，核对是否等于 h。
│               ├─ Hot hit  → 记录并保护已有槽 s
│               └─ 确认 miss → 压出 miss，按 h 在同一请求内跨 Q 归并
▼
③ 选槽和地址翻译
│
│  [复用设备 LRU，可插 miss-slot]
│    所有 Q 的 Hot 命中槽先确定并保护
│      → 验证可选 miss-slot 候选，剩余由 lru_slots 补选
│      → 更新正向索引、Hot tags 和 LRU
│
│  [换表，复用槽地址计算]
│    HiSparse hot_block_table[req, slot // 128]
│      ↔ 原 LIDU resident_block_table[req, slot // 128]
│    查到 HBM 页，加 slot % 128 得到页内行。
▼
④ 输出两路结果
   ├─ SFA：physical_topk_indices[T,K]
   │       按各 Q 的 TopK 位置写入 Resident 行或 Hot 行。
   │
   └─ KVAF BatchGet：indices / offsets / output_indices / miss_count[1]
                      + 每层绑定的 addresses / valid / HBM output view
                       → 写当前层 Hot 槽 → 本层 ready → SFA 可读
```

这张图可以按三种改动读：**TopK 只改 shape，Q 分组和状态行换用 HiSparse 的元数据，Resident/Host/Hot 则要接入新的查表语义。** 图里的「新增输入」，指的是**给适配版 LIDU 增加参数**，这些表在 HiSparse 框架里已经存在。

# HiSparse 接入 LIDU 与 BatchGet 接口对照
原LIDU

```plain
原 LIDU｜正向查表

Q4 逻辑 TopK
  → 逐 Q 用 token_to_slot[state, 逻辑 token] 查槽
      ├─ 有有效槽、且槽未被预留 → hit，记槽号
      └─ 无有效槽或槽已被预留  → miss，压入该 Q 的 miss 列表
  → 同一请求的多个 Q 共享 bitmap，按逻辑 token 去重
      ├─ 对应 bit 第一次置 1 → 保留这条 miss
      └─ 对应 bit 已经是 1   → 合并重复引用
  → 唯一 miss 列表

slot_to_token 是另一张持久表，覆盖旧槽时用它找旧 token。
```

原HiSparse

```plain
原 HiSparse｜反向表批量匹配

Q4 逻辑 TopK
  → 查 Resident，命中的直接读原始 HBM 行
  → 非 Resident 项查 Host 源页表，得到 Host 行 ID
  → 按 Host 行 ID 插入临时哈希，重复引用合到同一个条目（去重）
  → 并行扫一遍 HotTag[state, slot] -> host id
      拿每个槽里存的 Host 行 ID，反查本步候选哈希
      ├─ 在候选哈希里 → 把对应条目标成 hit，并记下槽号
      └─ 不在候选哈希里 → 该槽与本步查询无关
  → 扫完后，哈希表里仍未标记 hit 的条目就是唯一 miss
```

## 接入后的完整流程
```latex
当前 Decode  QLI-v2 → Resolver   → Triton Gather → 本层 ready → SFA
目标 Decode  QLI-v2 → 适配版 LIDU → KVAF BatchGet → 本层 ready → SFA

① HiSparse 现有输入
   [同值，改 shape] global_indices[T,K] ↔ topk_indices[T,1,K]
   [同义，换编码]   request_ids[T] + num_valid_rows[1] ↔ actual_seq_lengths_query[B]
                   例：有效 Q 归属 [0,0,0,0,1,1] ↔ 累计结束位置 [4,6]
   [同义，换来源]   request_state_indices[req] ↔ req_pool_entries[req]
                   当前 batch 的 req → 持久请求状态 state
   │
   ▼
② 适配版 LIDU 判 Resident 和 Hot 命中
   [新增输入] resident_block_table[state, logical_page]
     ├─ Resident hit → 记录该 Q 读取的原始 HBM 行
     └─ Resident miss
          → [换 Host 寻址] source_block_table[req, logical_page]
          → 算 Host 行 ID h
          → [新增内部正向索引] HostToSlot[group, state, h] → 候选槽 s
          → [复用反向表] device_global_indices[state, s]（HotTag）校验内容
              ├─ Hot hit   → 记录已有槽，并保护该槽
              └─ 真 Hot miss → 压入本 Q 的 (h, TopK 位置) 列表
          → 只对确认的 miss 按 h 跨 Q 归并，保存各 Q 的引用位置
   │
   ▼
③ 选槽和地址翻译
   [复用状态] 汇总所有 Q 的 Hot 命中保护 → 设备 lru_slots 选槽
              可选 CPU miss-slot 在保护 hit 之后参与，候选不足时由 LRU 补齐
              更新 Hot tags、正向索引和 LRU
   [换表，复用计算] HiSparse hot_block_table[req, slot // P]
                      ↔ 原 LIDU resident_block_table[req, slot // P]
                    得到 HBM block，再加 slot % P 得到页内行
   │
   ▼
④ LIDU 输出两路结果
   ├─ 给 SFA：physical_topk_indices[T,K]
   │          汇合 Resident 行、已有 Hot 行和本步待填的 Hot 行
   │
   └─ 给 KVAF：旧契约 indices / offsets / output_indices / miss_counts[B+1]
                调用侧按原方式取尾项 miss_counts[B:B+1]
                框架按层提供 addresses / valid / output
                → BatchGet 直写本层 Hot → 本层 ready → SFA 可读
```

新版 LIDU 的**输入和内部状态**按 HiSparse 适配，**SFA 输出**按 HiSparse 保持语义，**向 KVAF 输出的格式**沿用现有 DSA 接线。目标链路由 LIDU 直接生成紧凑描述符。 <!-- 这是一个链接，标题为：Core 当前 Resolve 与 Swap 接缝 -->
[Core 当前 Resolve 与 Swap 接缝](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/v1/hisparse/runtime.py#L876-L932) · <!-- 这是一个链接，标题为：Ascend 可替换的原生调用 -->
[Ascend 可替换的原生调用](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/vllm_ascend/hisparse/cache_ops.py#L254-L290) · <!-- 这是一个链接，标题为：DSA 当前 Get 接线 -->
[DSA 当前 Get 接线](https://gitcode.com/CacheOS/vLLM-DSA/blob/ee8e06b691aab3c52ae138c531b4857233264052/vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py#L566-L616)

原 LIDU 的正反两张表都是持久映射。**rc2 的反向表实际预留和正向表一样宽，有效内容仍只覆盖本地槽。** 例如模型上限为 512K，即使当步都是短请求，两张表也按该配置的 `max_tokens` 保留。原 HiSparse 则以持久 Hot tags 配合临时候选哈希完成查槽。适配版增加一个**只索引 Hot 内容的持久正向表**，复用现有 tags 做反向校验，以减少每步为所有候选建哈希和扫 tags 的工作。 <!-- 这是一个链接，标题为：KVIP 两张表的独立容量 -->
[KVIP 两张表的独立容量](https://gitcode.com/CacheOS/KVIP/blob/17a375399bf99dab62bf6adcee47294f873001d0/csrc/operators/lidu/torch_extension/csrc/lidu_fused_batch_get_prepare_mtp_ops.cpp#L58-L126) · <!-- 这是一个链接，标题为：DSA rc2 实际分配 -->
[DSA rc2 实际分配](https://gitcode.com/CacheOS/vLLM-DSA/blob/ee8e06b691aab3c52ae138c531b4857233264052/vllm_ascend/distributed/kv_transfer/kvaf/state.py#L60-L75) · <!-- 这是一个链接，标题为：DSA 容量计算 -->
[DSA 容量计算](https://gitcode.com/CacheOS/vLLM-DSA/blob/ee8e06b691aab3c52ae138c531b4857233264052/vllm_ascend/worker/model_runner_v1.py#L4505-L4534) · <!-- 这是一个链接，标题为：Core 持久 Hot 状态 -->
[Core 持久 Hot 状态](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/v1/hisparse/runtime.py#L567-L624) · <!-- 这是一个链接，标题为：Ascend 候选哈希 -->
[Ascend 候选哈希](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h#L339-L395)

### 输入与读写状态
| 参数 | 接入动作 | 来源与消费方式 |
| --- | --- | --- |
| `topk_indices[T,1,K]` | **复用值，按需改 shape** | HiSparse 提供 `global_indices[T,K]`。元素是请求内逻辑 token 位置，布局兼容时加一维即可 |
| `actual_seq_lengths_query[B]` | **更换 Q 分组编码** | 直接用 `request_ids[T]` 和设备侧 `num_valid_rows[1]` 可得到同一请求的有效 Q 范围。若复用 LIDU 的累计结束位置表示，从 HiSparse 已有 query offsets 或有效连续分组取得 |
| `req_pool_entries` | **更换状态行映射** | 由 `request_state_indices[req]` 得到 `state`。`state` 索引持久 Resident、Hot tags 和 LRU，`req` 索引本步 Host 源页表和 Hot 目标页表 |
| HiSparse `resident_block_table` | **给 LIDU 新增输入** | 用 `[state, logical_page]` 判原始页是否可读。消费 Resident 页尺寸和 null block，命中直接产生 HBM 行 |
| `source_block_table` | **给 LIDU 新增输入，替换源寻址公式** | 用 `[req, logical_page]` 得到当前 Host 物理页，再拼页内偏移变成 Host 行 ID。旧 `poolRow/layer/qcap` 公式退出这条路径 |
| HiSparse `hot_block_table` | **换表，复用目标地址计算** | 旧 LIDU 同用途的表名是 `resident_block_table`。两边都按 `slot // P` 找目的页，按 `slot % P` 找页内行 |
| Hot 反向状态 | **复用 HiSparse 表，改内容编号** | `device_global_indices[state, slot]` 承接 `slot_to_token_pool` 的反向角色，存 Host 行 ID。填槽时写回，沿用框架现有的 tag 失效和 reset |
| Hot 正向索引 | **新增 LIDU 内部持久状态** | `(group, state, Host 行 ID) → slot` 承接 `token_to_slot_pool` 的正向查槽职责。按 Hot 容量做稀疏存储，覆盖有效槽后可直接判命中，命中点读原 tag 校验 |
| 选槽状态 | **复用 HiSparse LRU，新增可选候选输入** | `lru_slots` 是持久设备状态。新增的 `candidate_slots` 和 `candidate_count` 只提供本步候选。设备用全部 Q 的命中保护后再选，并写回更新后的状态 |
| 布局、容量和有效性 | **按用途重新绑定** | Host/Resident/Hot 各自沿用实际页参数，输出使用 Host 行宽、HBM 页步长和 Attention 页步长。短请求和图 padding 用 HiSparse 的有效 Q、页表和 sentinel。DSA 的 `cache_tokens/candidate_lens/logical_seq_lengths` 无需逐项硬接 |


旧 LIDU 的 `resident_block_table` 和 HiSparse 同名表分别按**目标槽页**和**原始逻辑页**寻址。适配时，旧表的目标地址计算接到 HiSparse 的 `hot_block_table`，HiSparse 自己的 Resident 表单独用于最前面的命中判定。 <!-- 这是一个链接，标题为：KVIP 两张表的独立容量 -->
[KVIP 输入 ABI](https://gitcode.com/CacheOS/KVIP/blob/17a375399bf99dab62bf6adcee47294f873001d0/csrc/operators/lidu/torch_extension/csrc/lidu_fused_batch_get_prepare_mtp_ops.cpp#L58-L126) · <!-- 这是一个链接，标题为：KVIP 原目标地址计算 -->
[KVIP 原目标地址计算](https://gitcode.com/CacheOS/KVIP/blob/17a375399bf99dab62bf6adcee47294f873001d0/csrc/operators/lidu/op_kernel/a5_lidu_fused_batch_get_prepare_mtp.cpp#L498-L545) · <!-- 这是一个链接，标题为：Core 当前 Resolve 与 Swap 接缝 -->
[Core 当前 Resolver 实参](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/v1/hisparse/runtime.py#L876-L932) · <!-- 这是一个链接，标题为：Ascend 可替换的原生调用 -->
[Ascend 原生参数和几何绑定](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/vllm_ascend/hisparse/cache_ops.py#L254-L290)

**正向索引的收益来自先确认命中、只归并真 miss。** 适配版复用 LIDU 的逐 Q 分类和压缩，把命中的物理索引直接记录下来。只有有效且确认 Hot miss 的项进入归并。去重键换成 Host 行 ID，工作区只需覆盖本步的 miss。零 miss 可跳过归并，少量 miss 可以用较小工作区。原 LIDU 的 bitmap 按逻辑序列分 tile，适配版采用 Host 行归并，避免按最大上下文铺逻辑 bitmap。匹配和去重处理的是元数据，KV 读取在 BatchGet 提交时发生。 <!-- 这是一个链接，标题为：KVIP UB 分类和压缩 -->
[KVIP UB 分类和压缩](https://gitcode.com/CacheOS/KVIP/blob/17a375399bf99dab62bf6adcee47294f873001d0/csrc/operators/lidu/op_kernel/a5_lidu_fused_batch_get_prepare_mtp.cpp#L1374-L1435) · <!-- 这是一个链接，标题为：KVIP 逻辑位图分块 -->
[KVIP 逻辑位图分块](https://gitcode.com/CacheOS/KVIP/blob/17a375399bf99dab62bf6adcee47294f873001d0/csrc/operators/lidu/op_kernel/a5_lidu_fused_batch_get_prepare_mtp.cpp#L1989-L2024) · <!-- 这是一个链接，标题为：Ascend 候选哈希 -->
[Ascend 原 Host 行归并](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h#L339-L395)

**索引覆盖是把查不到判成 miss 的前提。** 初始化可从现有 tags 建索引。填槽和覆盖由适配版同步维护，框架清除旧 tag 后，点读校验拒绝陈旧的正向条目。索引尚未建立、覆盖不全或出现上游支持的重复副本时，保留原 Resolver 匹配作为回退。所有 Q 的命中槽都要在选 victim 前保护。 <!-- 这是一个链接，标题为：Core Hot tag reset 与失效 -->
[Core Hot tag reset 与失效](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/v1/hisparse/runtime.py#L808-L832) · <!-- 这是一个链接，标题为：Ascend 重复副本与命中保护 -->
[Ascend 重复副本与命中保护](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h#L385-L441)

### 两路输出
| 输出 | 适配和复用 |
| --- | --- |
| `physical_topk_indices[T,K]` | **按 HiSparse 输出。** 每个 Q 的有效 TopK 位置解析为原始 Resident 行、已命中 Hot 行或新填入 Hot 行。C8 按实际 Attention 视图映射，保留有效项的相对顺序以及原有 `-1` padding。调用方请求时提供 `valid_topk_counts[T]`，长度语义沿用 HiSparse |
| `indices`、`offsets`、`output_indices` | **复用原 LIDU 的紧凑设备张量和 KVAF 参数。** 三个一维 `int32` 数组每条只写一个唯一 miss。Q4 可以沿用容量 `B × 4 × K`，实际有效前缀由计数给出。地址值由 HiSparse 的 Host 页和 Hot 目标页推导 |
| `miss_counts[B+1]` | **原样复用 LIDU 到 KVAF 的计数契约。** 每请求一项，尾项是全批可提交的唯一 miss 总数。KVAF 仍取设备张量切片 `miss_counts[B:B+1]`，只消费描述符的有效前缀 |
| 旧 DSA 的 `destination_slots`、`resident_seq_lengths` | SFA 侧改接 HiSparse 的物理索引和 Attention 长度。CPU 候选如果启用，可从内核单独取得 Hot 槽访问反馈。诊断须区分零 miss、解析失败和搬运失败 |


一条 KV 可以在几个 Q 的 SFA 索引里出现多次，搬运计划只为同一请求的唯一 miss 发一条 READ。SFA 的行号相对于 Attention 视图，BatchGet 的目标行相对于 KVAF 绑定的输出视图，两边指向同一份 HBM KV 时也要分别使用自己的基址和步长。 <!-- 这是一个链接，标题为：KVIP 输出 ABI -->
[KVIP 输出 ABI](https://gitcode.com/CacheOS/KVIP/blob/17a375399bf99dab62bf6adcee47294f873001d0/csrc/operators/lidu/torch_extension/csrc/lidu_fused_batch_get_prepare_mtp_ops.cpp#L145-L180) · <!-- 这是一个链接，标题为：DSA 当前 Get 接线 -->
[DSA 现有有效前缀与 Attention 重建](https://gitcode.com/CacheOS/vLLM-DSA/blob/ee8e06b691aab3c52ae138c531b4857233264052/vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py#L566-L616) · <!-- 这是一个链接，标题为：Ascend Attention 索引转换 -->
[Ascend Attention 索引转换](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h#L91-L151) · <!-- 这是一个链接，标题为：KVAF 描述符有效前缀 -->
[KVAF 描述符有效前缀](https://gitcode.com/CacheOS/KVAF/blob/54b5fd0b4703ed849467f357cfaca9f499236798/bindings/README.md#L39-L60)

## BatchGet 输入、输出和框架接线
### BatchGet 签名沿用现有 DSA 调用
```python
runtime.batch_get(
    addresses, valid,
    indices, offsets, miss_counts[B:B + 1],
    output_indices, output,
    stream=copy_stream, synchronize=False,
)
```

| 参数 | 来源 | 复用或接入 |
| --- | --- | --- |
| `addresses`、`valid` | 本层设备侧 Host 页地址表及有效性 | **复用原接口，重新绑定。** 表项按 HiSparse Host 物理页编号组织，地址来自同一份已注册的 Host backing |
| `indices`、`offsets` | LIDU 每步生成的紧凑描述符 | **复用格式，重算值。** Host 行 `h` 对应 `indices = h // P`、`offsets = (h % P) × W`。前提是每个地址表项对应一个连续的 Host 物理页 |
| `output_indices` | LIDU 每步生成的 HBM 目标行 | **复用格式，重算值。** 目标页行为 `d` 时，`output_index = (d // P) × stride_rows + d % P`。步长按本层输出视图取值 |
| `miss_counts[B:B+1]` | LIDU 写出的原设备张量尾项 | **直接复用。** `int32[1]`，KVAF 读取 `[0, miss_count)` 个描述符，无需 CPU 读取计数 |
| `output` | 本层已有 Hot HBM 的可寻址视图 | **复用原接口，重新绑定。** C8 可用零拷贝别名保留页间距，并注册 KVAF 可写的实际范围。每行字节数与 `batch_get_token_bytes` 一致 |
| `stream` 和完成 | HiSparse copy stream 和每层 ready | **复用接口和等待位置。** BatchGet 写入 `output`，常规调用返回 `None`。框架在写入完成后记录该层 ready，SFA 在计算 stream 等待 |


一条描述符读 `addresses[indices[i]] + offsets[i]` 的一行，写 `output + output_indices[i] × W`，因此现有 KVAF kernel 可以直接搬离散 Host 行到离散 Hot 槽。读取量由有效记录数和固定行宽决定。 <!-- 这是一个链接，标题为：KVAF 描述符有效前缀 -->
[KVAF Binding](https://gitcode.com/CacheOS/KVAF/blob/54b5fd0b4703ed849467f357cfaca9f499236798/bindings/README.md#L39-L60) · <!-- 这是一个链接，标题为：KVAF Direct 搬运语义 -->
[KVAF Direct 搬运语义](https://gitcode.com/CacheOS/KVAF/blob/54b5fd0b4703ed849467f357cfaca9f499236798/access_operator/algorithms/get/direct/urma_aiv/README.md#L17-L29) · <!-- 这是一个链接，标题为：KVAF 普通调用返回 -->
[KVAF 普通调用返回](https://gitcode.com/CacheOS/KVAF/blob/54b5fd0b4703ed849467f357cfaca9f499236798/bindings/src/npu_python_runtime.cc#L1011-L1038) · <!-- 这是一个链接，标题为：Ascend C8 零拷贝视图 -->
[Ascend C8 零拷贝视图](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/vllm_ascend/hisparse/c8.py#L37-L60)

### 每层绑定和共享计划
**Host 绑定要指向 HiSparse 已经 Put 的同一份数据。** 上游 Triton 通过 ACL/MemFabric 访问 Host 映射，AIV URMA Direct 使用 KVAF peer region 和访问凭证。当前 pin 的普通 KVAF 初始化向 peer 分配 DDR。接入需要注册并导出 HiSparse 已有 backing，或让 HiSparse 的 Put 写入可共同访问的 KVAF backing。两种路线都沿用 HiSparse 的页号和 Put 时机，并验证 D2H 写入对后续 Get 可见。这个初始化工作与 `batch_get()` 参数契约独立。 <!-- 这是一个链接，标题为：Ascend Host 映射 -->
[Ascend Host 映射](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/vllm_ascend/hisparse/host_pool.py#L40-L99) · <!-- 这是一个链接，标题为：KVAF Peer DDR 分配 -->
[KVAF Peer DDR 分配](https://gitcode.com/CacheOS/KVAF/blob/54b5fd0b4703ed849467f357cfaca9f499236798/runtime/src/npu_runtime.cc#L43-L59) · <!-- 这是一个链接，标题为：KVAF URMA 地址范围和凭证 -->
[KVAF URMA 地址范围和凭证](https://gitcode.com/CacheOS/KVAF/blob/54b5fd0b4703ed849467f357cfaca9f499236798/access_operator/algorithms/get/direct/urma_aiv/kernel/execute_batch_get_aiv.asc#L236-L343)

**目标链路改动的是 HiSparse 的计划消费接缝。** 原 `_swap_rows()` 从 Indexer group 的共享状态取 `swap_*[T,K]` 和分段计数。目标让 leader 直接写一份设备侧紧凑描述符，供当前层及可提前搬运的 follower 消费。各层分别提供自己的 `addresses/valid/output`。源页编号和行宽一致时可共用源描述符，HBM 视图的行编号与步长一致时可共用 `output_indices`。已有 C8 共享组几何校验可用于约束这个条件。保持每步计划缓冲在最后一个消费者提交前可用，图回放使用预分配的张量。 <!-- 这是一个链接，标题为：Core 当前 Resolve 与 Swap 接缝 -->
[Core 原计划接口](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/v1/hisparse/runtime.py#L876-L932) · <!-- 这是一个链接，标题为：Core 组内搬运及每层等待 -->
[Core 组内搬运及每层等待](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/v1/hisparse/runtime.py#L948-L1039) · <!-- 这是一个链接，标题为：Ascend C8 共享几何 -->
[Ascend C8 共享几何](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/vllm_ascend/hisparse/backend.py#L149-L194)

若先保留原 Core 计划接口，搬运适配层可在 `hisparse_gather_compact()` 入口把各段有效的 `swap_*` 在设备上拼成同一套 KVAF 参数，用于隔离验证。正式直连由 LIDU 生成紧凑描述符，省掉这次转换。Prefill 用的 `hisparse_gather_plan` 仍按上游路径消费自己的计划。KVAF 输出注册、graph 资源和缓冲生命周期需按真实 copy stream 与输出绑定验证。搬运失败要经运行时处理，未写完的槽不能成为可读 Hot 副本。 <!-- 这是一个链接，标题为：Ascend Decode/Prefill 搬运入口 -->
[Ascend Decode/Prefill 搬运入口](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/vllm_ascend/hisparse/cache_ops.py#L292-L318) · <!-- 这是一个链接，标题为：KVAF 输出绑定和图资源 -->
[KVAF 输出绑定和图资源](https://gitcode.com/CacheOS/KVAF/blob/54b5fd0b4703ed849467f357cfaca9f499236798/bindings/README.md#L139-L159)

## 用一条 Q4 路径核对参数
假设请求本步为 `req=0`、持久状态为 `state=17`，每页 128 行。Q0 选中 `x,z`，Q1 选中 `y`，Q3 再次选中 `y,z`。

| 行 | 判定及地址变化 |
| --- | --- |
| `x=1030` | 逻辑第 8 页第 6 行，`resident_block_table[17,8]=P37`，SFA 直接用 `P37:6` |
| `y=25605` | Resident 第 200 页失效，`source_block_table[0,200]=H900`。Host 行 ID `115205` 经正向表找到槽 4，校验 `HotTag[17,4]=115205`。保护槽 4，查 `hot_block_table[0,0]=P65`，SFA 用 `P65:4` |
| `z=25606` | 来自 `H900:6`，Host 行 ID `115206`。Q0 和 Q3 两个真 miss 引用归并为一条。假设选槽 137，`hot_block_table[0,1]=P66`，页内偏移为 9 |


LIDU 给 Q0、Q3 的两个 `z` 位置都填 `P66:9` 对应的 SFA 索引。两个位置共用下面这条 KVAF 搬运记录。

```latex
indices[0]        = 900                      查本层 Host 地址表
offsets[0]        = 6 × 656 = 3936           源页内字节偏移
output_indices[0] = 66 × stride_rows + 9    本层 HBM 输出视图中的行
miss_counts       = [1, 1]                  一个请求的 miss 数及批总数
给 KVAF 的切片     = [1]                     只搬一行
```

如果 HBM 页步长为 128 行，目标下标为 8457；有页间距时用真实步长。BatchGet 把 `H900:6` 的 656 字节写进 `P66:9`，本层 ready 后两个 Q 都能读取。 <!-- 这是一个链接，标题为：Ascend 物理索引与计划写回 -->
[Ascend 物理索引与计划写回](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h#L478-L562) · <!-- 这是一个链接，标题为：KVAF Direct 搬运语义 -->
[KVAF 描述符解释](https://gitcode.com/CacheOS/KVAF/blob/54b5fd0b4703ed849467f357cfaca9f499236798/access_operator/algorithms/get/direct/urma_aiv/README.md#L17-L29)

## 可插拔 miss-slot 与验收
**CPU miss-slot 插在所有 Q 的 hit 已保护之后。** 复用 DSA 的 CPU `SlotLRU`、访问反馈和异步候选上传。适配版通过固定容量的候选槽数组和设备有效数接入，按请求持久状态和 Indexer group 对齐。若 CPU 先给槽 4 而本轮 `y` 仍在槽 4，设备跳过它，再看下一个候选。候选未就绪、失配或不足时走设备 LRU。原 DSA 强预留规则会把这个 `y` 判成 miss，接入版的候选流程保住本步 hit。 <!-- 这是一个链接，标题为：KVIP SlotLRU -->
[KVIP SlotLRU](https://gitcode.com/CacheOS/KVIP/blob/17a375399bf99dab62bf6adcee47294f873001d0/python/kvip/cache/lru.py#L83-L118) · <!-- 这是一个链接，标题为：DSA 候选异步上传 -->
[DSA 候选异步上传](https://gitcode.com/CacheOS/vLLM-DSA/blob/ee8e06b691aab3c52ae138c531b4857233264052/vllm_ascend/distributed/kv_transfer/kvaf/lru_upload.py#L31-L72) · <!-- 这是一个链接，标题为：KVIP 原强预留分类 -->
[KVIP 原强预留分类](https://gitcode.com/CacheOS/KVIP/blob/17a375399bf99dab62bf6adcee47294f873001d0/csrc/operators/lidu/op_kernel/a5_lidu_fused_batch_get_prepare_mtp.cpp#L196-L220)

**保持本步 KV 正确只要求合法且未受保护的目标槽。** 要严格复现上游淘汰顺序，则接受与当前设备 LRU 顺序匹配的候选前缀，过滤掉本步 hit 后按序取用，缺口由设备补齐。即使快速路径省掉全量 victim 搜索，访问后的 LRU 状态仍需维护。性能比较用候选预算 0、1 和多候选，分别计入反馈、上传、过滤和 LRU 写回。 <!-- 这是一个链接，标题为：Ascend 重复副本与命中保护 -->
[Ascend 保护和稳定 LRU](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h#L385-L441) · <!-- 这是一个链接，标题为：Ascend 物理索引与计划写回 -->
[Ascend LRU 写回](https://github.com/vllm-project/vllm-ascend/blob/e54898a070212cade73b2f89ea12bc0f039cff53/csrc/attention/hisparse_resolve_residency/op_kernel/hisparse_resolver_kernel.h#L478-L562)

| 验收项 | 核对内容 |
| --- | --- |
| **LIDU 解析** | 全 Resident、Hot 全命中、混合 Q4、跨 Q 重复 miss、不同 Q 长度和图 padding。用同一初始状态核对 SFA 实际读到的 KV、唯一 miss 数和目标槽。Host 页复用与请求 state 重置之后，旧正向索引不能产生误命中 |
| **BatchGet 搬运** | 用同一份源与目标计划比较原 Gather 和 BatchGet，确认 Host backing 同一份、输出直写、C8 步长正确。普通异步和 graph replay 均验证每层 ready 与缓冲寿命 |
| **性能归因** | 分别测 Hot 查询、真 miss 归并、选槽和 BatchGet。BS≥16 下覆盖 128K/512K 及混合长度，计入正向索引维护。设备 trace 用于确认实际 overlap 和端到端性能 |






# 


