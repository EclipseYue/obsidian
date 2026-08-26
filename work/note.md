  attention计算可以这样概括：
  作为当前词（Q），我对周围所有词的表面符号（K）发出提问，寻找与我意图相关者；投票选定后，我将那些符号背后蕴含的深层意义（V）提取出来，融进我的身体里。最终，我摒弃了旧我，成为了承载着上下文的‘新我’（Output）



  KV Cache GPT实现
  ```
    if layer_past is not None:
        past_key, past_value = layer_past
        key = torch.cat((past_key, key), dim=-2)
        value = torch.cat((past_value, value), dim=-2)
    
    if use_cache is True:
        present = (key, value)
    else:
        present = None
    
    if self.reorder_and_upcast_attn:
        attn_output, attn_weights = self._upcast_and_reordered_attn(query, key, value, attention_mask, head_mask)
    else:
        attn_output, attn_weights = self._attn(query, key, value, attention_mask, head_mask)
    



    笔记开源收藏
        https://mp.weixin.qq.com/s/gCRMjGry2EmBmv1CFfCzVQ
        https://github.com/qfc-network/ai-infra
        https://github.com/GeeeekExplorer/nano-vllm

    
    Prefill（预填充）阶段：处理用户的输入 Prompt。这是一个计算密集型（Compute-Bound）任务，因为所有 Token 的 Attention 计算可以并行进行，主要消耗 GPU 的算力（FLOPs）。

    Decode（解码）阶段：自回归地逐个生成新 Token。这是一个内存带宽密集型（Memory-Bound）任务，因为每生成一个新 Token，都需要读取之前所有 Token 的 Key 和 Value 来计算 Attention。

    KV Cache 的作用就是在 Decode 阶段缓存这些 Key 和 Value，避免重复读取，从而显著降低内存带宽压力，提高生成速度。

    浮点数精度：双精度（FP64）、单精度（FP32、TF32）、半精度（FP16、BF16）、8位精度（FP8）、4位精度（FP4、NF4）
    量化精度：INT8、INT4 （也有INT3/INT5/INT6的）



    KV Cache
    reduce bank conflict
    flash attention 分块 onlie softmax
    GEMM
    Triton
    算子融合


    sglang 前端 DSL
    vllm 批处理 paged attention
    投机解码
    PD分离 涉及KV Cache

    量化 

    MILR 



pytorch 
    codegen + autograd engine 前向算损失后向算梯度
    registration
    custom_ops
    schema
    Graph







    



