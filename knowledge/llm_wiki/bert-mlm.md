# BERT MLM：输入遮盖与注意力可见性

> 状态：AI整理草稿，未获人工逐项确认。本文是完整知识词条，不是论文逐字原文。

## 定义与用途

BERT的Masked Language Modeling通过遮盖/替换部分输入token并预测原始token学习双向表示，不是给所有位置施加自回归三角mask。

## 工作机制

原论文随机选择15%的WordPiece位置作为预测目标；这些被选位置中80%替为[MASK]、10%替随机token、10%保持原token。损失只对被选预测位置计算。编码器仍可从左右上下文读取信息；输入替换与注意力连接掩码是两个不同层面的操作。

注意力mask修改的是连接可见性：通常对不允许的query–key对在softmax前加−∞，使该key的权重为0并在允许的keys中重新归一化。padding mask排除补齐的无效key；causal三角mask禁止读取未来key。它们不直接更换输入token，也不删除所有非注意力路径。MLM则先在输入端遮盖/替换选定token，再在选定位置计算预测原token的损失；BERT仍可以使用padding等有效性mask，这不等于对真实token施加causal mask。

从注意力与残差定义可推出：只把待预测位置t的key列屏蔽，限制的是别的位置从该key读取，不会把位置t自身的原token embedding从残差支路中移除；位置t的query也仍可能由该输入产生。原始Post-LN子层为LN(h_t+Attention(h)_t)，即使不读取自身key，h_t仍进入相加；FFN也是位置内变换，并不因此消除该信息。只屏蔽某一层的自连接也不能证明多层双向网络没有经其他位置返回的信息路径。因此attention目标key屏蔽不能普遍替代输入腐化。这个路径分析是给定公式的推论，不是额外测量或声称任一具体模型必然复制。MLM中有10%的被选目标保持原token是原论文明确的混合训练策略，不应抹去该例外，也不意味着可将全部目标都保留而保持相同训练任务。

改用因果三角mask则让位置只能读取过去上下文；在右移目标的自回归训练下，它能构成另一种语言建模任务，但改变了BERT用左右上下文预测被选token的双向目标。如果不处理输入/标签对齐，只套三角mask也不自动排除本位置输入或残差中的目标信息。

## 适用条件与易混淆点

15%选择率与80/10/10替换比例的分母不同，不能相加混用。MLM不能直接等同于GPT下一token目标；padding等有效性mask仍可存在，但不是为了实现MLM而对全部token做因果屏蔽。

## 关联知识

Padding Mask：形状、布尔语义与输出边界、因果掩码与位置、Tokenizer：BPE、WordPiece、Unigram与SentencePiece、Transformer 架构

## 来源追溯

以下是整理依据与核查入口，不是逐句正确性认证。

- `paper-1810.04805:6bb076ca96de:c14307-16636` — [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, full page context, PDF file p. 4]
- `paper-1810.04805:6bb076ca96de:c0-2284` — [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, full page context, PDF file p. 1]
- `paper-1706.03762:eee8b5a0bcc2:c7110-8934` — [Attention Is All You Need, full page context, PDF file p. 3]
