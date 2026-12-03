# 终端输出对照：不使用 HPGC-Refiner

在 Registered / Warp 条件下，用同一套非配准适配权重比较三种**基础扩散输出**：

|输出|定义|
|---|---|
|Original reverse output|完整反向差分递推后的原始状态 `state_x0`|
|P1|最后一个时间步 t=1 的网络预测 `last_prediction`|
|Terminal Correction|`state_x0 - [terminal_state - L_T(last_prediction)]`|

每个观测只执行一次反向迭代，模型调用次数为 T=12，不为三种输出分别生成不同随机轨迹。三者共享 LR-HSI、HR-MSI、预测器权重、几何估计和评分区域。校正量通过实际观测提升状态与 P1 计算，不使用 GT，也不裁剪校正量、不拟合校正系数。

这组对照与 Table X 的旧权重组合不同，使用：

- CDRDI：`checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth`
- Diffusion：`checkpoints/cdrdi_stage2/PaviaU_estimated_deform_diffusion_k9_60ep.pth`

**不加载、不构建、不调用 HPGC-Refiner**，无需第三份 refiner 权重，也不需要重新训练。传入 `--refiner_checkpoint` 会报错，避免误将完整模型结果混入该消融。

## 运行

在 S2Diff-MH 目录：

```bash
python compare_terminal_outputs.py \
  --dataset PaviaU \
  --data_root ./data/raw \
  --geometry_checkpoint ./checkpoints/cdrdi_stage1/PaviaU_recursive_k6_finalonly_500ep_lr1e4.pth \
  --geometry_steps 9 \
  --diffusion_checkpoint ./checkpoints/cdrdi_stage2/PaviaU_estimated_deform_diffusion_k9_60ep.pth \
  --diffusion_base_channels 64 \
  --diffusion_steps 12 \
  --spectral_hidden 8 \
  --conditions registered warp \
  --protocol legacy \
  --cases 10 \
  --max_samples 0 \
  --seed 10 \
  --device cuda:0 \
  --output_dir ./outputs/terminal_output_comparison/PaviaU_geo500_diff60
```

`legacy` 沿用此前端点诊断的 `seed+70000` 形变采样序列：每个 patch 重置生成器，Registered 每个 patch 测一次，Warp 每个 patch 测 10 个随机形变。平移最大 4 px、旋转最大 2°、局部形变最大 4 px，控制网格 5×5，Jacobian 下界 0.5。`--max_samples 0` 使用完整测试划分。

Registered 使用同一个 adapted diffusion checkpoint 与 identity acquisition，并按生产 Registered 路径跳过 CDRDI 估计；它不是另外加载独立训练的 registered predictor。

如果扩大同一 legacy 协议到 100 组，将 `--cases 10` 改为 `--cases 100`，并换一个输出目录。若要改用当前主表的多种子协议，则使用 `--protocol main_table --cases 10`：默认 10 个 geometry seeds × 每 seed 10 个 case = 100 组。两种协议不能将各自旧结果混合计算配对增益。

这里无需 `--diffusion_output` 参数，因为一次运行同时测试三种输出。新增入口不修改生产推理默认值或其他消融的输出设置。

## 输出

- `comparison.csv`：主要汇总表，共六行；`PSNR/SAM/ERGAS/SSIM/CC/RMSE` 是完整测试 patch 的仓库标准指标；同时列出共用 ROI 的指标及 `E_H/E_M`。
- `summary.csv`：保留 `full_*` 与 ROI 指标的完整汇总。
- `per_sample.csv`：每个观测的三种输出结果，以及输入和评分区域的校验信息。
- `paired_changes.csv`：校正输出相对原始输出、P1 的逐观测变化；PSNR gain / SAM reduction / ERGAS reduction 为正表示改善，`E_H_change/E_M_change` 为正表示观测残差增加。
- `improvement_rates.csv`：改善比例、平均与中位增益。
- `validation_statistics.csv`：均值、观测间标准差；多种子协议另报告 seed 均值间标准差，单序列不会冒充多个独立种子。
- `manifest.json`：完整参数、源代码版本、两份权重的路径/SHA256、SRF 哈希和无 HPGC 的明确标记。
- `oracle_controls.json`：零/非零终端残差的 oracle predictor 对照，覆盖原始状态偏移与校正后的干净端点恢复。
- `registered/`、`warp/`：保存原始预测立方体、三种输出、观测、估计终端残差与统一 masks 的 NPZ。

`E_H/E_M` 使用未裁剪输出，在所有输出共用的有效区域上计算观测 RMSE；HSI 残差使用估计采集算子。它们是实测观测一致性诊断，不是严格物理约束的证明。

## 用于论文的结论边界

三种输出只改变最后的输出构造，排除了 HPGC 和不同权重的混杂。如果 Terminal Correction 改善参考质量，但增加 `E_H`，应如实说明这种取舍，不能描述为所有物理一致性指标都改善。

oracle 控制验证的是理想干净图像预测条件下的端点性质；真实 checkpoint 的对照验证实际重建效果，二者应分开表述。Registered / Warp 都使用相同的非配准适配模型，因此不应将 Registered 结果扩展成独立 registered 模型的结论。

如需复核累计误差分解，可以加 `--error_decomposition`。它只添加诊断，不改变三种输出；逐步大数组默认不保存，只有额外指定 `--save_step_errors` 才会保存。
