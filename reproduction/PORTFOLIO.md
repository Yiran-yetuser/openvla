# OpenVLA × LIBERO-Spatial｜简历与面试草稿

**建议定位：具身策略评测与故障诊断。** 先说明评测难题，再给出可复算的发现。下列文字描述本分支的工作，投递时只保留本人实际负责、能现场解释的部分。

## 中文简历

**OpenVLA-7B 机器人操作评测与动作停滞诊断**　Python / PyTorch / QLoRA / LIBERO

- 为 LIBERO-Spatial 评测增加按任务与初始状态续跑、动作追踪和重复计分检查，将本地适配器的 532 次执行核对为 500 个计分样本。分开报告官方微调权重（413/500）与本地 QLoRA（5/500）。
- 在 24 个配对训练帧上引入零平移基线，发现本地策略虽将平均平移误差降低 37.9%，却在 16 帧输出同一近零向量；该向量在另两条仿真诊断轨迹的 440 条指令中出现 439 次，末端最大偏移均不足 4 mm。

## English résumé

**OpenVLA-7B | Resumable robot-policy evaluation and failure analysis**

- Extended LIBERO-Spatial evaluation with state-indexed resume, action tracing and coverage checks. Reconciled 532 local rollouts into 500 scored trials, reporting the official checkpoint (413/500) separately from a local QLoRA adapter (5/500).
- Benchmarked translation predictions against zero on 24 matched training frames. Despite 37.9% lower mean error, the adapter repeated one near-zero XYZ vector on 16 frames and in 439 of 440 commands across two diagnostic rollouts. Maximum observed end-effector excursion stayed below 4 mm in both.

## 评测方向可选条目（独立的 task 6 小实验）

- 在两条验证轨迹上对齐教师强制与自回归预测，发现仅将 246 帧缩至原有 6 个阶段帧，就会让两个检查点的平移误差排名反转。逐轴核对分箱宽度，解释同一批自回归结果为何在分箱与原始指令单位下排名不同。
- Matched teacher-forced and autoregressive OpenVLA predictions by episode and frame. Restricting 246 validation frames to six stage samples reversed the teacher-forced checkpoint ranking. Traced a second ranking reversal to per-axis action scaling.

[逐帧对照与复算命令](TASK6_METRICS.md)。此条只涉及 task 6 新初始化的 50 步 LoRA，不解释 3,500 步适配器的全套评测失利。

**为什么不能凭首末模型判断抽帧预算？** 在两条固定验证轨迹上枚举了 15,129 对偏移量。每条取 6 帧，所有抽法都能保留第 0 步与第 50 步的平移误差排名及第 50 步相对零基线的方向；但要求同一批样本也正确判断所有相邻检查点及其零基线关系，只有 10.71% 的抽法通过。近似打平时我会回到全轨迹评测。这是 teacher-forcing 记录的有限枚举，不是另一批任务上的置信度或真实推理提速。

## 面试时怎么展开

**为什么选零平移？** 预测不动也可能在小动作帧上拿到低误差。只比较前三个平移分量，避免把旋转或夹爪的单位混进来。24 帧里本地适配器只在 10 帧胜过零预测。分开看，重复向量的 16 帧上误差为 0.1278，略高于零预测的 0.1264；其余 8 帧则是 0.1470 对 0.3953，拉低了整体均值。这里的 37.9% 是训练帧平均误差相对零预测的降幅。

**怎么知道不是日志错配？** 先按演示编号和时刻配对，再核对图像哈希、指令、轨迹长度和原始动作。先从离线预测选出最高频的 XYZ，再到两条 task 0 动作记录中查找，分别精确匹配 220/220 和 219/220 次。另用末端位置算出最大偏移 2.94 和 3.65 mm。两条轨迹不是 440 次独立试验。

**532 为什么只计 500？** 早期 task 7 只跑了 32 次，后续整项重跑，就把旧段全部排除。task 9 则保留前 25 个状态，从编号 25 续接。假如从 24 开始再跑 25 个，行数仍是 500，却会重复 24、漏掉 49。测试专门覆盖了这个反例。

**5/500 的根因找到了吗？** 只确认了两条诊断轨迹里的停滞。官方权重也有一条失败轨迹出现 195/220 次近零平移。本地全套评测开启双重量化，官方全套关闭；训练预算也不同。另做的官方模型 10 对初始状态对照没有成功与失败翻转，样本不足，不能排除量化影响，更不能解释本地得分。

**如果继续，先做什么？** 固定同一份本地适配器、状态、裁剪和随机种子，只切换双重量化。比较首次动作分歧、连续近零指令长度和任务成败。先记录权重与初始状态摘要，再决定是否扩展到其他任务。此项尚未执行。

[证据表与复算命令](README.md) · [逐项结果](results/libero_replay_v1.json) · [反例测试](test_replay_libero_evidence.py)
