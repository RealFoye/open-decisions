# open-decisions 修复记录 · 2026-12-14

基线：`RealFoye/open-decisions` 的公开提交 `4acd3e19166900953e4bcaa939e8fd308e5277b5`。未改模型权重、样本数据、依赖声明、既有基准数字或发布配置。

## 修改范围和理由

| 文件 | 已修正的问题 |
| --- | --- |
| `src/opendecisions/cli.py` | 按不同输入而不是题目行划分训练集和验证集，避免同一工单跨两侧。检查留出比例、同类训练样本数、单后端配置和输出路径，防止无效拟合覆盖旧文件或误写输入。 |
| `src/opendecisions/schema.py` | 统一合并用量，取最长前缀、累加实际消耗和复用量、保留任一调用的命中标记。补充估算说明，并严格拒绝尾随换行的题目 key。 |
| `src/opendecisions/backends/openai_compat.py` | top-k 没有覆盖所有标签时，保留原有概率计算，但标记 `estimated=true`，不把补值冒充真实观测。 |
| `src/opendecisions/aggregate.py` | 汇总参与计算的估算标记和实际方法，不再把所有估算一律写成 `sampling`。 |
| `src/opendecisions/service.py` | contextual 额外调用的输出、远端次数、缓存复用和估算来源计入结果。模拟案例旧值为 2 个输出 token、1 次调用、0 个复用 token，正确值为 6、3、8。 |
| `src/opendecisions/orchestrator.py` | 两种编排都保留缓存命中；拒绝负权重、总和非正或非有限的权重，跳过零权重阶段的推理，先归一化权重再相乘以免极小权重下溢。 |
| `tests/test_cli.py` | 检查分组不交叉、可重复拆分、小数据集、非法比例、配置和文件保护。 |
| `tests/test_orchestrator_server.py` | 覆盖冷/热缓存、非法及极小权重、零权重不打分、估算方法和 HTTP key 校验。 |
| `tests/test_remote_backends.py` | 用模拟 HTTP 回包覆盖缺失标签、校准先验回退到采样、用量和估算标记。 |
| `README.md` | 同步中英文的概率标记、权重、用量和校准验证集说明。 |
| `REVIEW_2026-12-14_decisions_integrity.md` | 本次变更、验证范围和后续优先级。 |

## 离线验证

- Linux CPU、Python 3.12.16、PyTorch 2.15.0+cpu、Transformers 5.27.1、pytest 9.2.0。测试使用随机小模型与模拟后端，无真实 API、收费调用或远端模型下载。
- `python -m pytest -q`：原始基线 45 项通过。只替换测试后 42 项通过、21 项失败，其中包含新拆分辅助函数尚未实现的测试，并非 21 个独立缺陷。修复后 63 项全部通过。
- `opendecisions calibrate --model tiny-random --data examples/calibration_data.jsonl -o <临时输出>`：四行示例生成两类温度参数，只打印训练集指标。
- 走已安装的 `opendecisions serve --config <临时配置>` 入口，使用进程内 FastAPI TestClient 代替监听端口。分别用 cascade 和 ensemble 请求 `/healthz`、`/v1beta/decisions` 和 Python 客户端默认的 `/v1/decisions`。两次提交 `examples/request.json` 的四题答案逐项相同，缓存命中从假变真，输入计算量从 610 到 431 token，复用量从 537 到 716 token。两种编排的远端调用均为 0。
- `git diff --check` 无空白错误。没有验证真实供应商、GPU、网络监听或生产吞吐；以上数字仅验证小模型请求链路，不是模型质量或速度基准。

## 后续建议（未实施）

1. **先提高演示可读性。** 首页保留一张同工单冷/热对照表，展示题数、输入计算量、缓存命中、复用量和结果是否一致。给约 34.6 倍的既有数据标明 CPU、100 题、逐题完整推理基线，与缓存热启动分开。
2. **让成本与可靠性可追踪。** 增加可选的逐阶段统计，区分原请求命中和校准先验命中；显示缺失标签数、有效采样数，方便下游决定是否升级模型。
3. **再补跨设备证据。** 用相同题集在目标硬件上分开保存冷、热及逐题的原始计时，报告中位数和 P95，并给出精度差。未测 GPU 前不外推 CPU 结果。
