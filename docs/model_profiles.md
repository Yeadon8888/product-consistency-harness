# 按阶段选择模型和渠道

宿主 Agent 用 `models --json` 查看已配置的方案、凭据状态、参考图上限和价格。优先采用当前授权的默认方案。若要换成其他已授权方案，Agent 用同一脚本和参考图做零费用演练，检查分镜、费用与限制，再决定是否采用。选 `auto` 时部分静态镜头可使用本地合成，选 `autodl` 时所有镜头走所选视频工作流。看板只展示任务实际记录。

命令行可以直接演练仓库自带的样品。

```bash
consistency-harness models
consistency-harness run --provider auto --profile layout --dry-run \
  --assets examples/sample_product/assets --script examples/sample_product/script.md \
  --product-name LUMIERE --brand FLOWFIELD --must-text FLOWFIELD --must-text LUMIERE \
  --out runs/layout-preview
```

| 方案 | 关键帧生图 | 视频与视觉复核 |
| --- | --- | --- |
| `standard` | 使用默认模型和同渠道备选 | 沿用默认配置 |
| `layout` | 使用快速排版模型 | 沿用默认配置，视频保持普通速度 |
| `alternate-image` | 直接使用备选生图模型 | 沿用默认配置 |

[默认配置](../config/base_stack.yaml)提供模型 ID、接口和能力上限。[共享方案](../config/model_profiles.yaml)只写需要改变的阶段。选择优先级为命令行 `--profile`、环境变量 `HARNESS_MODEL_PROFILE`、`standard`。高速视频需要显式选择 `--fast`，没有高速模型的方案会提示错误。

## 新渠道怎么接

在项目根目录创建 `config/model_profiles.local.yaml`，文件已被 Git 忽略。每个方案名字必须唯一，`standard` 保留给默认配置。以下名称、网址和价格均为演示值。

```yaml
profiles:
  trial-image:
    image:
      model: catalog-v7
      cost_cny: 0.12
      max_refs: 6
      payload: quality
      channel:
        name: studio
        base_url: https://images.example.test
        request_path: /renders
        poll_path: /jobs/{task_id}
        authorization: bearer
        key_env: HARNESS_CHANNEL_STUDIO_KEY
  trial-video:
    video:
      model: motion-v3
      fast_model: motion-turbo
      cost_cny_per_sec: 0.18
      max_refs: 5
      max_seconds: 8
      resolutions: [768p竖, 768p横]
      channel:
        name: motion
        base_url: https://video.example.test
        request_path: /run/{workflow_id}
        poll_path: /poll/{task_id}
        authorization: raw
        key_env: HARNESS_CHANNEL_MOTION_KEY
  trial-review:
    vision:
      model: check-v1
      cost_cny: 0.04
      channel:
        name: review
        base_url: https://vision.example.test
        request_path: /v1/chat/completions
        key_env: HARNESS_CHANNEL_REVIEW_KEY
```

- **只换模型**时去掉对应的 `channel` 段，继续使用原渠道及其凭据。自定义生图模型关闭隐式备选。只在内置生图模型间切换时也可仅写 `variant: fast_layout` 或 `variant: fallback`。
- **组合方案**可将 `image`、`video`、`vision` 放到同一个方案名下。省略的阶段继承默认配置。视觉审核优先由宿主独立复核，单独使用审核接口时在 `inspect` 加 `--vlm-mode profile-api --profile trial-review`。
- **凭据**只在进程环境或本机私密配置中设置。配置文件只填环境变量名，格式为 `HARNESS_CHANNEL_大写名称_KEY`，请为不同渠道分别设置。网址必须使用 HTTPS，不能包含账户、查询串或密钥。授权头支持 `raw` 和 `bearer`，生图和视觉默认使用后者，视频默认使用前者。
- **费用**按每张关键帧、每秒视频和每次 API 复核计价。当前自定义视频方案的普通和高速工作流共用费率与限制。价格或能力不同的工作流应分开配置并重新预估。预估只含首轮和预留的复核费用，重试另计。
- **接口兼容性**见[生图和审核适配器](../src/consistency_harness/providers/cangyuan.py)和[视频适配器](../src/consistency_harness/providers/autodl.py)。生图沿用多参考图 JSON，`payload: png` 发送 PNG 输出参数，`quality` 发送质量参数。视频沿用扁平参考图参数、任务 ID 和轮询，最多 9 张图（包含已确认的首帧），最长 15 秒，分辨率只能选默认列表的子集。视觉接口使用多模态聊天请求。路径可以省略以沿用原协议。若新服务的签名、载荷、任务状态或返回结构不同，需要增加适配器和对应的模拟测试。

## 上线和续跑

1. 运行 `consistency-harness models` 查看可用方案，再用 `consistency-harness doctor --profile trial-image` 检查本地依赖与密钥是否设置。诊断不会向渠道发请求。
2. 将示例命令中的方案名和输出目录换成相应值。检查 `shot_plan.json` 中的 `metadata.model_route`、`metadata.route_issues` 和 `cost_estimate`。遇到超限先修改分镜或换方案，系统不会自动删参考图、压缩时长或降分辨率。
3. 获得预算确认后才能用 `--live` 执行。新渠道另需当次明确授权 `--allow-extra-providers`，由 Agent 在对话中确认后使用。禁止 HypiHub 中转。离线演练不验证线上连通性或成片效果。
4. 继续原任务时，`resume` 和 `iterate` 选择原来的 `--profile`，高速任务用 `iterate` 时也加 `--fast`。任务记录保存方案摘要及指纹，不包含密钥。模型、渠道、价格或参数限制改变后，继续生成会被拦截。请恢复原配置，或换一个输出目录重新规划。需要保留旧任务时，建议新增方案名。
