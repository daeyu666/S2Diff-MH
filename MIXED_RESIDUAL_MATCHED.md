# Mixed Residual Refiner (matched)：Terminal Correction

先训练普通 Residual CNN 的混合条件适配版本，再在 Warp 上比较：

|Diffusion output|Refiner|默认 PaviaU refiner 参数量|
|---|---|---|
|terminal_correction|None|0|
|terminal_correction|Residual Refiner (matched)|544431|
|terminal_correction|HPGC-Refiner|544431|

三组使用同一个冻结 CDRDI、同一个冻结 diffusion、同一次终端校正后的基础重建及同一批观测。参数匹配沿用已实现的普通 Residual CNN：四路输入直接拼接、普通残差卷积块、共享切向输出约束，不包含 GCI 或注意力；没有额外无效参数。实际参数量会重新计算并写入测试结果。

## 1. 混合训练

```bash
python train_mixed_residual_matched.py \
  --reference_checkpoint ./checkpoints/innovation3_gigi_cdrdi/PaviaU_innovation3_gigi_cdrdi_full_k9_150ep_terminal_correction.pth \
  --init_refiner_checkpoint ./checkpoints/PaviaU/ablation_hpgc/PaviaU_HPGC_Residual_Matched_terminal_correction.pth \
  --geometry_checkpoint ./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth \
  --diffusion_checkpoint ./checkpoints/cdrdi_stage2/PaviaU_estimated_deform_diffusion_k9_60ep.pth \
  --data_root ./data/raw \
  --device cuda:0
```

初始化使用此前 **Registered Residual Refiner (matched)** 的权重，不使用 Full HPGC 权重。默认路径就是 Registered matched 消融的输出位置，搬家后可改 `--init_refiner_checkpoint`。

脚本从已有 mixed Full checkpoint 自动继承最大训练 epoch、batch size、学习率、四项损失权重、monitor、验证频率、形变分布（包含 identity_probability/min_strength）、骨干/采集设置、HPGC 参考宽度和数据划分配置。它调用原来的 `train_innovation3_gigi_cdrdi.train`，只改变 refiner 架构和对应的 registered 初始化。

这意味着 Full 为 150 epoch 时，Residual 的混合适配最大预算也为 150 epoch；不根据名字猜预算。旧 Full checkpoint 缺失关键配置时停止，避免默默用默认训练参数代替。只训练 Residual，不重训 CDRDI、diffusion 或 Full HPGC。best 仍由同一个独立验证集和继承的 monitor 选择，测试集不用于选模型。

默认权重输出（Full 配置为 K=9 / 150 epoch 时）：

```text
checkpoints/innovation3_gigi_cdrdi/PaviaU_innovation3_gigi_cdrdi_residual_matched_k9_150ep_terminal_correction.pth
```

另保存 `_last.pth`，日志位于 `logs/mixed_residual_matched/`。可用 `--save_name` 换新名称，已有同名训练结果不会被静默覆盖。

`--dry_run` 读取并打印继承配置、文件来源和初始化审计，不创建模型或训练。

## 初始化公平性的范围

mixed 训练预算相同，不自动证明此前 registered 预训练历史相同。脚本记录 Residual initializer 的哈希；如果 Full initializer 的原路径仍可访问，还会比较双方 registered 预训练的 output mode、epoch、batch、学习率和损失配置，写入 `initialization_audit`。若来源无法访问或配置不同，会明确打印，不能将其描述为已经验证了相同预训练历史。

最终写论文若声称完整训练预算也完全匹配，需核对该审计并使用对应 registered control。不同架构的初始化数值当然不相同；应匹配的是初始化阶段的训练配方与预算。Full 原本从零训练时，Residual 也从零训练，不再加载 registered 初始化。

## 2. 只测 Terminal Correction 的三组 Warp 对照

```bash
python ablate_warp_hpgc.py \
  --diffusion_output terminal_correction \
  --geometry_checkpoint ./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth \
  --diffusion_checkpoint ./checkpoints/cdrdi_stage2/PaviaU_estimated_deform_diffusion_k9_60ep.pth \
  --terminal_refiner_checkpoint ./checkpoints/innovation3_gigi_cdrdi/PaviaU_innovation3_gigi_cdrdi_full_k9_150ep_terminal_correction.pth \
  --residual_refiner_checkpoint ./checkpoints/innovation3_gigi_cdrdi/PaviaU_innovation3_gigi_cdrdi_residual_matched_k9_150ep_terminal_correction.pth \
  --protocol legacy \
  --cases 10 \
  --seed 10 \
  --device cuda:0 \
  --output_dir ./outputs/ablation_warp_hpgc/PaviaU_terminal_correction_residual_matched
```

只加载选中的 Terminal Correction Full 和 Residual 权重，**不读取 state refiner**。如果启用了 Residual 控制，当前要求只选 Terminal Correction；此前不带新参数的一次测试 state/terminal_correction 四组命令保持有效。

Residual 与 HPGC 接收同一个校正基础输出、MSI、物理残差和异质性图；物理残差由校正后输出计算。每个观测仍只跑 T 次 diffusion predictor，不为三个 refiner 选项重新生成观测或执行三遍扩散。

## 结果

- `comparison.csv`：None / Residual Refiner (matched) / HPGC-Refiner 三行，包含参数量、六项常规指标、SAM_HIGH/SAM_LOW 及 E_H/E_M。
- `paired_hpgc_vs_residual.csv`：每个 Warp 观测上完整 HPGC 相对普通 Residual 的 PSNR、SAM、ERGAS 配对变化。
- `hpgc_gains.csv`：完整 HPGC 相对无精修的平均收益。
- `manifest.json`：所用的四份权重、匹配参数报告、观测设置和输出模式。Residual 必须对应同一个混合 Full 参考；具备训练参考哈希时校验一致。
- `summary.csv`、`per_sample.csv`、`warp/*.npz` 等详细结果保留。

默认使用与前一轮一致的 PaviaU legacy 10 组 Warp 协议和完整测试划分。若先前选择另一种协议，应给所有被比较的模型统一使用该协议。

验证使用 CPU 合成数据完成了实际 registered Residual 初始化、mixed 训练/选模/保存，以及三组 Warp 推理；还验证了不存在 state 权重时仍能完成此次测试。正式指标需使用服务器上的原始数据与真实权重运行。
