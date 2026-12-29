# 巡视任务编排

`src/tasks/` 校验起点、途经点、目标设备与运动模式。配置中的任务指令与 DeepSeek 参数统一位于 [configs/inspection.yaml](../configs/inspection.yaml)。从仓库根目录运行。

```bash
# 需要 DEEPSEEK_API_KEY 或本地 .secrets/deepseek_api_key
python substation_vln/inspection/tools/parse_inspection_instruction.py
python substation_vln/inspection/tools/run_natural_language_route.py --no-display
```

也可以通过 `--plan-json` 读取保存的任务或路线，跳过 API 调用。已有二妃山样例时可以运行下面的命令。

```bash
python substation_vln/inspection/tools/run_natural_language_route.py --no-display \
  --plan-json substation_vln/outputs/220kv_erfeishan/planning/natural_language_route/natural_language_route_20260717_222736_safe.json
```

任务交给 [plan_route](../global_navigation/src/planner/global_planner.py) 生成路径。输出 JSON 和路线图保存在 `outputs/<site>/planning/natural_language_route/`，可交给[仿真模块](../simulation/README.md)回放。当前流程到设备初始观测位姿为止。
