# 规格说明（chrome_rect_align）

## 1. 输入数据契约

### 1.1 挂具采样记录（`JigCurrentSample`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `tank_id` | `str` | 整流槽编号（如 `TANK-CR01`） |
| `shard_id` | `str` | 整流采集分片编号（如 `SHARD-A`） |
| `jig_id` | `str` | 阳极挂具编号（如 `JIG-001`） |
| `sample_seq` | `int` | 分片内递增序号 |
| `sample_ts_ms` | `int` | 采样时间戳（毫秒） |
| `current_density_ma` | `float \| None` | 电流密度（mA/dm²），支持高基线偏置；`None`/`NaN`/`Inf`/`-999.0` 视为无效哨兵 |
| `bath_temp_c` | `float \| None` | 铬酐槽液温度（℃） |
| `cathode_area_dm2` | `float` | 阴极受镀面积（dm²），须 `> 0`，空位可为 `0.0` |
| `is_dummy_cathode` | `bool` | 是否为陪镀件/空挂具；为 `True` 时零贡献隔离 |
| `active_mask` | `bool` | 有效位掩码；为 `False` 时零贡献隔离 |

### 1.2 因果时间水位规则

- 每次批接入携带 `watermark_ms`（若未指定则取当前批次中显式配置上限）。
- 严格满足 `sample_ts_ms <= watermark_ms` 的样本才允许进入当前计算窗；超出水位的样本归入 `future_quarantined` 列表，不得影响槽位均值、方差、梯度或烧焦权重。

## 2. 数值对齐与边界不变式

1. **五态数值等价不变式**：同一组有效采样在逐条流式、微批切分、整批聚合、随机乱序、多槽位分片五种模式下，归约得到的 `mean_cd`、`std_cd`、逻辑步更新后 `clipped_grad` 与烧焦归一权重最大绝对误差须 `< 1e-12`。
2. **掩码零贡献不变式**：向任意有效批次中插入任意数量的空挂具（`is_dummy_cathode=True`）、掩码关闭（`active_mask=False`）或缺失哨兵记录，槽位 `active_count`、`mean_cd`、`std_cd`、梯度和有效挂具烧焦权重必须与未插入前完全一致。
3. **高基线与零方差不变式**：当输入具有 `10^8` 级基准偏置与 `10^-2` 级微幅波动时，计算方差不得因大数相消坍塌为零或负数；当所有有效样本完全相同时，`std_cd == 0.0` 且归一化分数恒为 `0.0`。
4. **极值防溢不变式**：当边角烧焦原始分值同时包含 `+1200.0` 与 `-1200.0` 时，归一权重必须全部有限、非负且求和等于 `1.0`（误差 `< 1e-12`）。

## 3. 持久化与并发协议

- 数据库路径可配置为本地文件路径或 `:memory:`，文件模式下默认启用 WAL 模式。
- 写事务统一使用 `BEGIN IMMEDIATE`，防止多写者读改写竞态。
- `commit_key` 幂等：
  - 首次提交写入 `jig_commits` 并推进 `tank_checkpoints.state_version`。
  - 相同 `commit_key` 且 `payload_digest` 一致时返回幂等结果，`state_version` 与统计量不变。
  - 相同 `commit_key` 但 `payload_digest` 不一致时拒绝写入并抛出冲突错误。
- 乐观锁：调用方传入 `expected_state_version` 且与库内当前版本不符时，事务回滚并抛出乐观锁错误。
- 版本回滚：切换到历史 `rule_version` 后，下游归一化、梯度累积与烧焦仲裁立即采用目标版本参数，槽位读取目标版本对应的隔离检查点，不受废弃版本数据干扰。
- 精确撤回（`retract`）：
  - 每个槽位提交在 `jig_commits` 中留存逐提交证据包：24 位定点分片累加器（含该批 `min_cd/max_cd` 极值出处）、整流步回执 `grad_update_json`、紧凑烧边回执 `burn_receipt_json` 与按有效样本内容计算的 `content_fingerprint`。
  - 撤回时不做有损的聚合相减，而是将该 `(tank_id, rule_version)` 下所有未撤回提交按入账顺序事件溯源重建检查点：均值/标准差/计数、电流极值 `min_cd/max_cd`、烧边隔离与针孔计数/最高分、`grad_norm` 与步序号、水位全部恢复为“坏批从未入账”的等价状态；`state_version` 仅在首次撤回时 +1。
  - 重复撤回同一 `commit_key` 视同重试：记录已为 `RETRACTED` 时返回当前已纠正检查点与 `idempotent_retry=true`，不再推进 `state_version`、不再二次生效；未知 `commit_key` 仍返回 404。
  - 撤回同时写入 `retraction_tombstones`（以 `(tank_id, rule_version, content_fingerprint)` 为主键）。重启后墓碑与凭据随 SQLite 文件持久存在；迟到补传无论沿用原 `commit_key`（幂等命中已撤回账本）还是更换新 `commit_key`（内容指纹命中墓碑），都只会被抑制并累计 `hit_count`，坏批不得重新合并进检查点；不同内容的正常批不受影响。
- 留存粒度裁定与凭据：系统在既有耗时（批次 P95/总时长）与 `tracemalloc` 峰值内存红线内，对 `RAW_SAMPLES`（逐批原始采样）、`COMPACT_EVIDENCE`（逐提交紧凑可回算证据）、`TANK_SUMMARY`（仅槽级汇总）三种粒度做真实探针测量；仅“可精确撤回且通过双红线”的候选具备资格，系统选择其中 `bytes_per_item` 最小者（当前裁定为 `COMPACT_EVIDENCE`）。裁定结果（红线、各候选测量、选择规则、理由、SHA-256 凭据哈希）写入 `retention_decisions` 表，并可经 CLI `retention` 与 HTTP `/api/v1/plating/retention` 查验；凭据哈希可独立验真。

## 4. CLI 与 HTTP 契约

### 4.1 CLI 子命令

- `python3 -m chrome_rect_align.cli demo`（别名 `run`）：输出包含 `active_rule_version`、`parity_max_delta`、`tanks`、`quarantined_future`、`burn_quarantined`、`checkpoint_digest` 的 JSON。
- `python3 -m chrome_rect_align.cli bench --items N --batches B`：输出 `items`、`batches`、`throughput_items_per_sec`、`p95_latency_ms`、`peak_memory_kb`、`bytes_per_item` 的 JSON。
- `python3 -m chrome_rect_align.cli fault-replay`（别名 `fuzz`）：执行 7 项核心故障与等价校验并输出逐项结果 JSON，全部通过返回退出码 `0`。
- `python3 -m chrome_rect_align.cli retract --commit-key <per-tank-key> [--db PATH]`：从现有撤回入口撤回一个已入账槽位批次，输出含 `retracted_now`/`idempotent_retry`/重建检查点/恢复整流回执/墓碑的 JSON；未知键退出码 `1`。
- `python3 -m chrome_rect_align.cli retention [--db PATH] [--adjudicate] [--tier-override TIER] [--credential-out PATH]`：输出（或重新裁定并持久化）留存粒度裁定凭据 JSON。
- `python3 -m chrome_rect_align.cli serve --host 0.0.0.0 --port 8000`：启动多线程标准库 HTTP 服务。

### 4.2 HTTP 端点

- `GET /healthz` -> `200 {"status": "ok", "active_rule_version": ...}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /api/v1/plating/jigs` -> `200`（成功/幂等重放） / `400`（参数错误） / `409`（乐观锁或摘要冲突）
- `GET /api/v1/plating/state` -> `200 {"active_rule": ..., "checkpoints": [...]}`
- `GET /api/v1/plating/audit` -> `200 {"commits": [...], "summary": {...}}`
- `POST /api/v1/plating/rollback` -> `200 {"previous_version": ..., "active_version": ...}` / `404`（目标版本不存在）
- `POST /api/v1/plating/retract` -> `200 {"retracted": true, "retracted_now": bool, "idempotent_retry": bool, "checkpoint": ..., "restored_gradient": ..., "tombstone": ...}`（首次撤回生效一次；重复撤回返回同一纠正后检查点且不推进版本）/ `404`（记录不存在）
- `GET /api/v1/plating/retention` -> `200 {"credential": {...}}`：最新留存粒度裁定凭据（红线、候选测量、选定粒度、哈希）
- `POST /api/v1/plating/retention/adjudicate` -> `200 {"credential": {...}}`（可带 `{"tier_override": "..."}`）/ `400`（非法粒度）
- 未知路径 -> `404 {"error": "not_found", "path": ...}`

## 5. 二期演进接口兼容约定

- `JigCurrentSample` 新增字段需提供向后兼容默认值，避免破坏已有 JSON 载荷。
- `bath_rule_versions` 新增扩展状态（如影子验证）不得改变现有 `ACTIVE` 单版本约束。
- 增量对账快照须独立建表并通过 `rule_version` 关联，不改动 `tank_checkpoints` 主键结构。
