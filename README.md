> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# chrome_rect_align

电镀硬铬整流槽电流密度微批分片聚合与数值对齐引擎（纯 Python 3.11 标准库实现）。

本工程面向硬铬电镀生产线的高频整流器挂具电流密度采样场景，将多槽位、多阳极挂具的电流密度与槽温微批采样稳定归约为槽级统计状态、整流安培梯度更新与烧焦边缘隔离决策，并基于本地 SQLite WAL 实现配方版本隔离、乐观锁检查点与迟到挂具撤回。

## 本地运行与测试

项目仅依赖 Python 3.11 标准库，无需安装任何第三方包。

运行全量单元测试：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若环境已预装 `pytest`，也可直接执行：

```bash
pytest -q
```

执行核心 CLI 命令：

```bash
# 运行电镀硬铬整流槽端到端数值对齐演示（输出 JSON 诊断摘要）
PYTHONPATH=src python3 -m chrome_rect_align.cli demo

# 运行吞吐、P95 时延与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m chrome_rect_align.cli bench --items 600 --batches 6

# 运行五态等价（逐条/微批/合批/乱序/分片）与故障/撤回/回滚重放校验
PYTHONPATH=src python3 -m chrome_rect_align.cli fault-replay

# 启动本地 HTTP API 服务
PYTHONPATH=src python3 -m chrome_rect_align.cli serve --host 127.0.0.1 --port 8000
```

## 架构与模块划分

系统采用严格有向无环图（DAG）分层，包含 8 个独立业务子包（每个子包对外仅暴露 `schemas.py` 与 `facade.py` 门面）及顶层编排 `workflow.py`：

1. `anode_jig_loader`：阳极挂具电流密度采样接入、因果时间水位截断（阻断未来窗口样本泄露）、空挂具/陪镀件/缺失哨兵零贡献掩码与规范排序。
2. `bath_ampere_norm`：高基线铬酐槽液电流密度（如 `10^8` 量级偏置）与槽温中心化缩放，防护大底数相减精度丢失，并在零方差与空槽位下稳定输出零偏移。
3. `tank_cell_reducer`：基于 24 位定点量化 `decimal.Decimal` 的多整流槽位确定性分片归约与平行轴偏移合并，保证逐条、微批、合批、乱序、分片五态精确数值等价，并支持迟到挂具撤回。
4. `plating_grad_sched`：整流器输出安培梯度微批累积、逻辑步边界统一全局范数限幅与余弦衰减调度，配合配方版本切换自动隔离旧版未提交梯度。
5. `burn_edge_arbiter`：工件边角烧焦与针孔漂移风险打分、极端大/小分值防上下溢归一权重计算以及离群挂具隔离决策。
6. `rectifier_ckpt_db`：SQLite WAL 持久化，维护 `bath_rule_versions`、`jig_commits`、`tank_checkpoints`、`retraction_tombstones` 与 `retention_decisions` 五张业务表，提供 `BEGIN IMMEDIATE` 乐观锁、幂等重放、撤回标记、内容指纹墓碑、事件溯源精确回算与版本回滚隔离。
7. `ampere_replay_bench`：合成高基线/掩码/极值采样负载、五态数值等价对拍器、故障重放验证器与 `tracemalloc` O(N) 内存时延基准。
8. `retention_governance`：在现有耗时与峰值内存红线内对 `RAW_SAMPLES`/`COMPACT_EVIDENCE`/`TANK_SUMMARY` 三种留存粒度做实测裁定，输出带 SHA-256 凭据哈希的留存决策并交由账本持久化。

## HTTP 接口说明

服务启动后暴露以下只读与写入接口（统一业务前缀 `/api/v1/plating/`）：

- `GET /healthz`：健康检查与当前活跃配方版本号。
- `GET /routes`：返回全部注册路由与方法说明。
- `POST /api/v1/plating/jigs`：提交挂具采样微批，执行水位过滤、掩码隔离、分片归约、梯度更新、烧焦仲裁与检查点持久化。
- `GET /api/v1/plating/state`：查询活跃槽液配方版本与各整流槽当前检查点状态（均值、标准差、梯度范数、隔离数）。
- `GET /api/v1/plating/audit`：查询最近提交账本 `jig_commits`、撤回记录与隔离摘要。
- `POST /api/v1/plating/rollback`：切换或回滚活跃 `bath_rule_versions`，自动隔离回滚前版本的槽位累积器与梯度缓存。
- `POST /api/v1/plating/retract`：按 `commit_key`（槽位级键，如 `batch-01:TANK-CR01`）撤回异常挂具批次，基于逐提交证据事件溯源精确重建槽位（电流极值、烧边统计、整流梯度输出同步恢复到坏批从未入账的状态）；重复撤回按重试幂等生效一次，重启与更换 `commit_key` 的迟到补传由内容指纹墓碑拦截。
- `GET /api/v1/plating/retention` 与 `POST /api/v1/plating/retention/adjudicate`：查询/重跑留存粒度裁定凭据（红线、三粒度实测、选定 `COMPACT_EVIDENCE` 与哈希）。

命令行同样提供撤回与凭据入口（文件库跨进程/重启场景）：

```bash
PYTHONPATH=src python3 -m chrome_rect_align.cli retract --db /tmp/chrome_rect_align.db \
  --commit-key demo-hardchrome-01:TANK-CR01
PYTHONPATH=src python3 -m chrome_rect_align.cli retention --db /tmp/chrome_rect_align.db --adjudicate
```

## 二期演进预留

当前 v1 版本保持核心数值等价与持久化契约稳定，同时在 `docs/DESIGN.md` 与 `docs/SPEC.md` 中预留了三个低耦合二期扩展点：

- 混合动态微批装箱对齐（支持异构挂具面积权重在同一逻辑步内按槽位分组归约）。
- 灰度双版本影子回放与无感回滚隔离（支持新配方版本在影子检查点上并行验证而不干扰主槽位控制）。
- 自适应离群分片降权与增量对账快照（针对持续针孔漂移分片生成可追溯增量快照）。

## 可选容器化部署

如需在独立容器环境中运行 HTTP 服务，可执行以下命令（主机端口 `18462` 映射至容器 `8000`）：

```bash
docker compose up -d --build
curl http://127.0.0.1:18462/healthz
```
