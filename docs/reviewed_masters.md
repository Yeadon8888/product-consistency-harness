# 用一组确认过的母版控制商品一致性

一个款式和颜色用一个目录。把同一版的平铺图和上身图放在一起。先确认结构、面料归属、辅料颜色和功能开口，再做分镜、扩色或视频。供货图和最终确认有冲突时，先修正母版并记录结论。锁定文件只记录当前版本和复核人，无法证明照片本身正确。

## 1. 整组确认

[虚构马甲示例](../examples/reviewed_masters/product_truth.example.json)列出了六张图的文件名。复制到素材目录，命名为 `product_truth.json`，按实物改写。不要混放未选中的候选图。无事实卡的旧目录仍可按文件名识别，无法获得整组复核保证。

| 字段 | 使用方式 |
| --- | --- |
| `photo_roles`、`required_views` | 列出目录中的每一张图。正面必需。同一视角允许有多张图。 |
| `structure`、`zone_ownership` | 描述部件个数、归属面、穿戴或使用时必须保留的开口。 |
| `identity_reference` | 可选，指向已确认的 `in_use` 图。关键帧和视频复用同一文件。 |
| `trim_color_lock`、`forbidden` | 标明辅料颜色和不能出现的变化，会进入生成约束和审片说明。 |
| `visible_brand` | 设为 `false` 会关闭自动品牌和 OCR 文本入库。仍可用 `--must-text` 指定实物上必须保留的文字。 |

先看完全部原图再登记复核。以下命令中的环境变量分别是素材目录和复核人代号。

```bash
consistency-harness lock-masters --assets "$ASSETS" --reviewed-by "$REVIEWER"
consistency-harness run --assets "$ASSETS" --script "$SCRIPT" \
  --product-name "Sample Vest" --brand "Example" --provider auto \
  --dry-run --out runs/vest-plan
```

`masters.lock.json` 保存在本地素材目录。更改照片、替换角色、调整事实或重新批准后，要再次检查全组并重建商品档案和分镜。不要用自动重锁修复旧计划。运行前查阅 `shot_plan.json` 的 `metadata.missing_views` 和成本估算。缺少镜头所需视角会阻止 AutoDL 生成。两条工作流均以已审首帧为第一张参考图，随后是商品参考。没有专用尾帧输入。

## 2. 独立审片

运行进入 `AWAITING_REVIEW` 时，查看 `iteration_state.json` 的 `metadata.pending_review.path`。该文件所在目录包含 `agent_vlm_prompt.md` 和 `deterministic_report.json`。将审片交给未参与生成的审核者。对照母版检查所有抽样帧，尤其检查转身后的回正、首尾差异、侧面开口和配件颜色。发现抽帧遗漏时先直接核对原片。

审核者把报告的 `audit_id`、实际查看的帧数 `frames_inspected`、按顺序查看的全部 `reviewed_frame_indices`、结论 `summary`、五项 `dimension_scores` 和 `defects` 写进 `buyer_verdict.json`。缺少证据时保持待审。帧清单记录审核者的声明，程序无法确认审核者实际看过每一帧。

```bash
consistency-harness apply-verdict --report "$AUDIT_DIR/deterministic_report.json" \
  --verdict "$AUDIT_DIR/buyer_verdict.json"
consistency-harness resume --run-dir "$RUN_DIR"
```

只有生产流程创建的待审任务才能恢复。单独运行 `inspect` 后执行 `apply-verdict` 即完成审片。后续可能付费的生产步骤必须先确认预算，再显式传入 `--live`。复用审核通过的文件不会重新提交同一候选。变更成片或使用 `assemble-hypit` 重新导出后需要重新审查。新文件不继承旧分数。

## 3. 交付前复查

执行 `consistency-harness verify-delivery --run-dir "$RUN_DIR"`。命令只读核对当前母版、已选关键帧、镜头和成片与审核记录的一致性。保存输出中的成片 SHA-256，交付前可再次核对。源文件丢失、内容被替换、成片漏审或分数低于 99 会返回非零退出码。旧任务若缺少哈希，需要重新检查原文件。此检查无法证明审核者的身份或防止有人同时篡改本地文件和记录。

`includes_mock_video` 为真说明含模拟镜头，只能用于测试。`reviewed_masters` 为假表示未启用整组母版确认。

## 4. 如何解读结果

- 99 分是内部综合分阈值。关键缺陷最高 85 分，重大缺陷最高 96.5 分。需要所有有效镜头与成片均通过。
- 文件哈希检查版本，图像测量检查可观测差异。大面积背景可能被误判为商品，近全画幅的前景框会记入 `uncertain_mask_frames`。关键帧出现此情况且被硬否决时，先检查取景及前景分割。
- 结构归属、穿戴合理性和人物身份仍依赖独立审片。此流程没有自动跨色合格判定、尺码表核对或客户交付打包功能。
- 使用合成数据执行 `python -m pytest tests/test_reviewed_masters.py`。验证包含母版失效、参考顺序、待审恢复、尾帧漏审、空判词、媒体替换及成片缺失。
