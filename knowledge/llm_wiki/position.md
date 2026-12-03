# 位置表示总览：绝对PE、RoPE与偏置

> 状态：AI整理草稿，未获人工逐项确认。本文是完整知识词条，不是论文逐字原文。

## 定义与用途

位置表示给注意力提供顺序信息。绝对向量相加、旋转Q/K及logit距离偏置是不同注入位置的方法。

## 工作机制

原始正弦编码为PE(p,2i)=sin(p/10000^(2i/d_model))，PE(p,2i+1)=cos(p/10000^(2i/d_model))，加到编码器和解码器输入嵌入。固定偏移可由每对正余弦的线性变换表达。学习式绝对位置表是可训练矩阵P∈R^(L_max×d_model)：用绝对位置p查P[p]，与token embedding同宽相加，在堆叠输入处注入。mygpt代码用wte(idx)+wpe(pos)实现这一点；表的行数限定可直接查用的位置，训练中实际见过的长度还可能更短。表项独立学习，不像正弦成对频率那样内建固定偏移的线性关系：相同距离的两对位置不被结构强制具有相同位置效应；模型可能学到相对关系，但不是查表形式的保证。该限制是查表定义的直接推论，不是“绝对表完全不能学习距离”。

正弦形式由固定频率函数产生，不增加可训练的位置表；学习式表则训练各行向量。RoPE在注意力每层旋转投影后的Q/K，原始构造的旋转频率是预先给定的θ_i=10000^(−2(i−1)/d)，旋转本身不新增可训练频率，但Q/K投影矩阵仍可训练。其内积中的位置矩阵是R_(n−m)，完整分数仍依赖内容。T5与ALiBi把偏置加入softmax前的注意力logit：T5用可学习分桶标量，ALiBi用每头固定的线性距离斜率。

## 适用条件与易混淆点

相对位置结构描述位置因子的依赖，不表示完整注意力分数与内容无关。例如RoPE的q^T R_(n−m) k仍依赖内容向量q、k；固定q、k时才可将其显式位置依赖归为n−m。改变内容而保持相对距离不变，分数仍可能变化。不能将局部因子不变性推广成整个模型与绝对位置或内容完全无关。

固定公式可计算训练长度外的位置，不等于模型在那些位置仍准确。可学习表在当前实现中受表长限制，扩展需说明策略。各方法的外推实验不能跨数据集、长度和模型直接比较。

## 关联知识

Decoder-only架构与mygpt实现、KV Cache 增量解码、RoPE旋转位置编码、Token Embedding、位置嵌入与输出权重共享、ALiBi与相对位置偏置

## 来源追溯

以下是整理依据与核查入口，不是逐句正确性认证。

- `paper-1706.03762:eee8b5a0bcc2:c14608-17145` — [Attention Is All You Need, full page context, PDF file p. 6]
- `mygpt-model.py:e05006957de4:c14266-16158` — [mygpt / model.py, mygpt-model.py.py, L366–L411]
- `mygpt-model.py:e05006957de4:c12523-14451` — [mygpt / model.py, mygpt-model.py.py, L319–L369]
- `depth-2104.09864:abd4e80aae4d:c10919-13279` — [RoFormer: Enhanced Transformer with Rotary Position Embedding, full page context, PDF file p. 4]
- `depth-2104.09864:abd4e80aae4d:c14290-15871` — [RoFormer: Enhanced Transformer with Rotary Position Embedding, full page context, PDF file p. 5]
- `depth-2104.09864:abd4e80aae4d:c3293-6099` — [RoFormer: Enhanced Transformer with Rotary Position Embedding, full page context, PDF file p. 2]
- `depth-2104.09864:abd4e80aae4d:c5673-7829` — [RoFormer: Enhanced Transformer with Rotary Position Embedding, full page context, PDF file p. 2]
- `paper-1706.03762:eee8b5a0bcc2:c25848-27513` — [Attention Is All You Need, full page context, PDF file p. 9]
- `mygpt-readme.md:2d20f1a5d663:c0-2086` — [mygpt / README.md, mygpt-readme.md.md, L1–L41]
- `mygpt-readme.md:2d20f1a5d663:c1849-3478` — [mygpt / README.md, mygpt-readme.md.md, L32–L66]
- `mygpt-readme.md:2d20f1a5d663:c14355-16474` — [mygpt / README.md, mygpt-readme.md.md, L239–L267]
- `paper-1706.03762:eee8b5a0bcc2:c13665-14608` — [Attention Is All You Need, full page context, PDF file p. 5]
- `paper-1910.10683:7aa53b0ecc3b:c12742-15676` — [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, full page context, PDF file p. 5]
- `foundation-2108.12409:cf6a3d07cc4d:c15367-17283` — [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation, full page context, PDF file p. 5]
- `foundation-2108.12409:cf6a3d07cc4d:c16996-18966` — [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation, full page context, PDF file p. 5]
- `foundation-2108.12409:cf6a3d07cc4d:c18966-21650` — [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation, full page context, PDF file p. 6]
