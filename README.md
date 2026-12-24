# TDA 算法复现与改进实验

**当 CLIP 对一张图片的判断不够确定时，减少缓存对分类结果的影响，能提高准确率吗？**

我们在 DTD 纹理分类任务上复现了 Karmanov 等人在 CVPR 2024 发表的 [Efficient Test-Time Adaptation of Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2024/papers/Karmanov_Efficient_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2024_paper.pdf) 中的 TDA 方法，并尝试用预测熵调整缓存权重。在本组实验中，加权后平均准确率从 44.11% 降至 43.42%，未能验证预期的提升。

[实验结果报告](TDA_实验结果报告.md) · [算法与改进说明](TDA论文与置信度权重改进报告.md) · [原版代码](TDA-main/tda_runner.py) · [加权版代码](TDA-main/tda_runner_entropy.py)

## 我们改了什么

原版 TDA 在测试过程中，用模型自己的预测更新正负缓存。遇到相似图片时，正缓存为对应类别加分，负缓存对按概率阈值选出的类别减分。这个过程无需更新 CLIP 参数。

原版已经用预测熵筛选缓存样本。本组保留筛选规则和相似度计算，在**合并分类得分**时，为每张图片计算一个权重。预测越分散，熵越高，正负缓存的影响就越小。

$$
w(x)=1-\frac{H(p(x))}{\ln C},\qquad S(x)=S_{\mathrm{CLIP}}(x)+w(x)\,\Delta S_{\mathrm{cache}}(x)
$$

这里的 $p(x)$ 是 CLIP 的类别概率分布，$C=47$，$\Delta S_{\mathrm{cache}}$ 是正缓存加分减去负缓存扣分。代码将权重限制在 0 到 1 之间。权重为 1 时，算法保留原版 TDA 的全部修正。权重为 0 时，最终得分等于 CLIP 的初始得分。

## DTD 测试结果

模型为 CLIP ResNet-50。我们使用 TDA / CoOp 的数据划分，在同一批 1,692 张测试图片上比较三种方法。每轮清空缓存，用随机种子 1、2、3 改变图片顺序。各方法共用图像特征和测试顺序，真实标签仅用于评分。

| 方法 | 论文 DTD 结果 | 顺序 1 | 顺序 2 | 顺序 3 | 本组平均 Top-1 准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CLIP | 40.37% | 42.97% | 42.97% | 42.97% | 42.97% |
| 原版 TDA | 43.74% | 44.62% | 43.68% | 44.03% | **44.11%** |
| 熵加权 TDA | 本组新增 | 43.56% | 43.50% | 43.20% | 43.42% |

论文结果取自原论文第 7 页跨领域分类实验中的 DTD 列。考虑到实验设置可能不同，以下比较均采用本组数据。

- 原版 TDA 比 CLIP 高 1.14 个百分点。加权版比原版低 0.69 个百分点，三个顺序下均未超过原版。
- 加权后，三种顺序下准确率的样本标准差从 0.48 降至 0.19 个百分点。这仅反映同一测试集上的顺序差异。

![本组 DTD 实验的三种方法平均准确率及顺序波动](TDA_实验结果图.png)

本组记录的平均权重约为 0.403。CLIP 自身的预测熵不能直接衡量缓存建议的可靠性。模型拿不准时，相似图片可能恰好能帮它纠错。减小权重可能同时削弱这些有用的修正。要验证这一解释，还需要逐张对照两版预测发生变化的样本。

## 运行说明

本仓库保留了 [TDA 官方仓库](https://github.com/kdiAAA/TDA) 的代码目录、[上游说明](TDA-main/README.md)和 [MIT 许可证](TDA-main/LICENSE)。本组的实现入口为 [tda_runner_entropy.py](TDA-main/tda_runner_entropy.py)，重点可查看 `entropy_cache_weight` 和 `run_test_tda`。

1. 进入本仓库的 `TDA-main` 目录，按上游说明准备支持 CUDA 的 PyTorch 环境，安装 [依赖](TDA-main/requirements.txt)。脚本直接调用 `.cuda()`，需要可用的 NVIDIA GPU。
2. 按 [DTD 数据准备说明](TDA-main/docs/DATASETS.md#dtd) 放置图片和划分文件。下例假设 `dataset/dtd/images/` 和 `dataset/dtd/split_zhou_DescribableTextures.json` 已就绪。
3. 在 `TDA-main` 下使用同一份 [DTD 配置](TDA-main/configs/dtd.yaml) 分别运行两个入口。原版脚本在循环中调用 `wandb.log`，示例通过离线模式初始化 W&B。

```bash
WANDB_MODE=offline python tda_runner.py --config configs --datasets dtd --data-root ./dataset --backbone RN50 --wandb-log
python tda_runner_entropy.py --config configs --datasets dtd --data-root ./dataset --backbone RN50
```

**复现范围**　表中本组结果来自课程 Colab 笔记本导出的实验记录。该笔记本先提取特征，再用 NumPy 比较三种方法。本仓库未附原始笔记本、逐图预测、数据集和模型权重。上面的命令用于单次运行 PyTorch 实现，尚未在 GPU 上核验，不能直接生成表中的三轮统计。

