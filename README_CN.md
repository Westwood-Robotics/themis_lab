# THEMIS Lab

THEMIS 人形机器人强化学习运动控制框架，基于 Isaac Lab、PPO 与 AMP，支持速度控制、并联踝建模、ONNX 导出和 MuJoCo 仿真。

完整依赖安装见 [README](README.md)。在仓库根目录运行：

## Train

```bash
python scripts/train.py
```

默认任务 `themis_rl`，4096 个并行环境、14000 轮、每 50 轮存一个模型。可通过 `--num-envs`、`--iterations` 调整训练规模。

## Export & Play

```bash
python scripts/export.py --checkpoint outputs/themis_rl/model_4999.pt --output outputs/themis_rl/policy.onnx
python scripts/play.py outputs/themis_rl/policy.onnx
```

以上路径为示例，请替换成自己的训练输出目录。ONNX 与对应的 `.training.json` 一起保存。

## Motion data

将重定向后的动作放入 `data/motions/themis_28dof/amp/` 并更新 `manifest.yaml`。详见 [数据格式](docs/data.md)。

## Sim-to-Real

参考 [真机部署说明](docs/real_robot.md)。真机需适配厂商 SDK 和单独审核的机器人配置，不应直接部署未验收仿真策略。

## License

THEMIS Lab 原创软件及文档采用 [MIT 许可证](LICENSE)。第三方代码保留原许可证（见 [vendor/README.md](vendor/README.md)）；机器人资产、动作数据、模型权重及外部 SDK 组件遵循各自权利人的许可条款，本声明不改变这些许可。
