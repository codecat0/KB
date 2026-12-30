---
Date: 2026-12-30
tags:
  - 多模态大模型
  - 源码解读
来源: 源码解读
年份: "2025"
机构: 阿里巴巴
Code: https://github.com/QwenLM/Qwen3-VL
---

![[qwen3vl_arc.jpg]]

Qwen3-VL 整体架构（引自 Qwen3-VL Technical Report Figure 1）

> [!note] 阅读说明
> 本文按 **数据处理 → Visual Encoder → Qwen3 LM Decoder** 的顺序做源码级拆解，主要依据：
> - Hugging Face Transformers 的 Qwen3-VL 实现：`modeling_qwen3_vl.py`、`configuration_qwen3_vl.py`、`processing_qwen3_vl.py`、`video_processing_qwen3_vl.py`、`image_processing_qwen2_vl.py`、`vision_utils.py`
> - 同源的 MoE 实现：`modeling_qwen3_vl_moe.py`、`configuration_qwen3_vl_moe.py`
> - ms-swift 训练侧模板：`swift/template/templates/qwen.py` 中的 `Qwen3VLTemplate`
> - 技术报告：Qwen3-VL Technical Report（arXiv:2511.21631v1）
>
> Qwen2.5-VL 的对应源码解读见 [[Papers/多模态/Qwen2.5-VL原理|Qwen2.5-VL 原理]]。本文会重点标注 Qwen3-VL 相对 Qwen2.5-VL 改了什么：**Interleaved MRoPE、DeepStack、显式视频时间戳、SigLIP-2 视觉编码器、Qwen3 文本骨干与 MoE 变体**。

# 数据处理部分：

![[qwen3vl_data_pipeline.svg]]

Qwen3-VL 数据处理流程：文本、图像（2×640×480）与视频（2s、8fps、采样 4 帧）如何对齐成统一 batch。

**输入数据：**

```json
{
  "messages": [
    {
      "role": "user",
      "content": "<image><image>请比较这两张超声图像。"
    }
  ],
  "images": [
    "./data/ultrasound_1.jpg",
    "./data/ultrasound_2.jpg"
  ]
}
```

**Qwen3-VL** 在 ms-swift 中由 `Qwen3VLTemplate` 负责把文本与图像/视频联合编码。它继承自 `Qwen2VLTemplate`，但通过 `version = 'v3'` 切换了视频占位符、显式时间戳、`mm_token_type_ids` 与 3D position id 计算方式。

```python
class Qwen3VLTemplate(Qwen2VLTemplate):
    version = 'v3'

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = Template._encode(self, inputs)
        processor = self.processor
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale', None)
        mm_mask = [False] * len(input_ids)
        for media_type in ['images', 'videos']:
            mm_data = getattr(inputs, media_type)
            if mm_data:
                if media_type == 'images':
                    media_token = self.image_token_id
                    media_inputs = processor.image_processor(
                        images=mm_data, return_tensors='pt', do_resize=False
                    )
                    media_grid_thw = media_inputs['image_grid_thw']
                else:
                    split_token = self._tokenize('\n')[0]
                    media_inputs = processor(
                        text=['\n'.join(['<|vision_start|><|video_pad|><|vision_end|>'] * len(mm_data))],
                        videos=mm_data,
                        return_tensors='pt',
                        do_resize=False,
                        **inputs.mm_processor_kwargs,
                    )
                    splited_tokens = self._split_list(media_inputs['input_ids'][0].tolist(), split_token)
                    media_grid_thw = media_inputs['video_grid_thw']
                    media_inputs.pop('input_ids', None)
                    media_inputs.pop('attention_mask', None)
                    media_token = self.video_token_id
                idx_list = findall(input_ids, media_token)
                merge_length = processor.image_processor.merge_size ** 2

                def _get_new_tokens(i):
                    if media_type == 'images':
                        token_len = media_grid_thw[i].prod() // merge_length
                        return [media_token] * token_len
                    else:
                        return splited_tokens[i]

                input_ids, labels, loss_scale, mm_mask = self._extend_tokens(
                    input_ids, labels, loss_scale, idx_list, _get_new_tokens, mm_mask=mm_mask
                )
                encoded.update(media_inputs)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['loss_scale'] = loss_scale
        if self.requires_mm_token_type_ids and any(mm_mask):
            encoded['mm_token_type_ids'] = self.create_mm_token_type_ids(input_ids, mm_mask)
        return encoded
```

与 Qwen2.5-VL 的模板实现相比，这一段有四个关键变化：

1. **调用 `Template._encode(self, inputs)`**：跳过父类 `Qwen2VLTemplate._encode` 的媒体处理逻辑，由 Qwen3 自己接管图像和视频路径。
2. **视频走完整 `processor(...)`**：图像只调用 `image_processor`；视频需要 `Qwen3VLProcessor` 同时生成 **按时间块插入的文本时间戳**，因此要把文本占位符和视频一起送进 processor，再把返回的 `input_ids` 按换行拆成每个视频对应的 token 序列 `splited_tokens`。
3. **图像仍是 2×2 合并后展开**：`token_len = image_grid_thw[i].prod() // 4`；视频则直接使用 processor 已经填好时间戳和 `<|vision_start|>/<|vision_end|>` 的 `splited_tokens[i]`。
4. **新增 `mm_token_type_ids`**：`1 = image_pad, 2 = video_pad, 0 = text`，专门服务于 `get_rope_index` 与 Interleaved MRoPE。HF 的 Qwen3-VL 在收到 `image_grid_thw`/`video_grid_thw` 但缺少 `mm_token_type_ids` 时会直接报错。

Qwen3-VL 的模板位置 id 处理也不同于 Qwen2.5-VL：

```python
def _get_position_ids(self, inputs: Dict[str, Any]):
    ...
    kwargs = {}
    # Qwen3 使用 version='v3'，不再传 second_per_grid_ts
    if self.version == 'v2_5':
        kwargs = {'second_per_grid_ts': inputs.get('second_per_grid_ts')}
    mm_token_type_ids = inputs.get('mm_token_type_ids')
    if mm_token_type_ids is not None:
        kwargs['mm_token_type_ids'] = mm_token_type_ids
    position_ids, _ = get_rope_index(
        input_ids,
        image_grid_thw=inputs.get('image_grid_thw'),
        video_grid_thw=inputs.get('video_grid_thw'),
        attention_mask=attention_mask,
        **kwargs,
    )
    return {'position_ids': self._concat_text_position_ids(position_ids)}

def _data_collator(self, batch, *, padding_to=None):
    ...
    res = super()._data_collator(batch, padding_to=padding_to)
    if not self.padding_free:
        res.update(self._get_position_ids(res))
    if 'position_ids' in res and self.is_training:
        position_ids = res['position_ids']
        res['position_ids'] = position_ids[1:]       # [3, B, L]，给 M-RoPE
        res['text_position_ids'] = position_ids[0]   # [B, L]，给文本 causal mask / packing
        ...
    return res
```

其中 `_concat_text_position_ids` 在 3 行视觉位置 id 前面拼一行普通文本位置：

```python
def _concat_text_position_ids(position_ids):
    seq_len = position_ids.shape[-1]
    text_position_ids = torch.arange(seq_len, device=position_ids.device).expand(1, *position_ids.shape[1:])
    return torch.concat([text_position_ids, position_ids], dim=0)  # [4, B, L]
```

## **Step 1：文本 tokenization 与占位符**

纯文本模板先由 tokenizer 处理，图像/视频在文本中对应以下特殊 token：

| token | token id | 含义 |
| --- | ---: | --- |
| `<\|vision_start\|>` | 151652 | 视觉段开始 |
| `<\|vision_end\|>` | 151653 | 视觉段结束 |
| `<\|image_pad\|>` | 151655 | 图像视觉 token 占位符 |
| `<\|video_pad\|>` | 151656 | 视频视觉 token 占位符（训练时按时间戳分块重复） |

图像在进入 tokenizer 前被展开为：

```text
<|vision_start|><|image_pad|><|vision_end|>
```

因此第一步得到的 `input_ids` 中，每个 `<image>` 位置先只对应一个 `image_pad`，后面再由 `_extend_tokens` 展开成 `grid_t * grid_h * grid_w // 4` 个 `image_pad`。例如两张图时，文本模板阶段大致为：

```python
{
    'input_ids': [151652, 151655, 151653, 151652, 151655, 151653, ...文本 token...],
    'labels':    [-100,   -100,   -100,   -100,   -100,   -100,   ...文本 label...],
    'loss_scale': None,
}
```

- `labels` 中 `-100` 表示不计算交叉熵损失。
- `loss_scale` 用于逐 token 加权；Qwen3-VL 技术报告把 Qwen2.5-VL 的 per-sample loss 改为 **square-root normalized per-token loss**，以平衡纯文本与多模态样本的梯度贡献，ms-swift 在其上继续通过 `loss_scale` 对齐展开后的序列。

## **Step 2：图像预处理**

Qwen3-VL 的视觉预处理器沿用 Qwen2-VL 的动态分辨率 pipeline（HF 中为 `Qwen2VLImageProcessorFast`，核心逻辑在 `image_processing_qwen2_vl.py`），但参数换成 ViT 的 **patch 16 + merge 2**。

8B 模型的 `preprocessor_config.json` 关键项：

```json
{
  "size": {"shortest_edge": 65536, "longest_edge": 16777216},
  "patch_size": 16,
  "temporal_patch_size": 2,
  "merge_size": 2,
  "image_mean": [0.5, 0.5, 0.5],
  "image_std": [0.5, 0.5, 0.5]
}
```

- `min_pixels = 65536 = 256²`
- `max_pixels = 16777216 = 4096²`
- resize factor：`patch_size * merge_size = 16 * 2 = 32`

动态 resize 的核心仍是 `smart_resize`：

```python
def smart_resize(
    height: int, width: int, factor: int = 28,
    min_pixels: int = 56 * 56, max_pixels: int = 14 * 14 * 4 * 1280,
):
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar
```

在 Qwen3-VL 中 `factor=32`，因此输出图像的宽高都是 32 的倍数，也就同时保证 `grid_h`、`grid_w` 都是 `merge_size=2` 的倍数。

### Patchify：为什么视觉 token 天生就是 2×2 block 顺序

```python
def patchify(self, images, patch_size, merge_size, temporal_patch_size):
    batch_size, channel, resized_height, resized_width = images.shape
    grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
    patches = images.reshape(
        batch_size, channel,
        grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size,
    )
    # [B, grid_h/merge, grid_w/merge, merge, merge, C, patch, patch]
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)

    flatten_patches = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(batch_size, grid_h * grid_w,
                 channel * temporal_patch_size * patch_size * patch_size)
    )
    return flatten_patches, grid_h, grid_w
```

这里有几个容易忽略的细节：

1. **单张图像复制成 2 帧**：`unsqueeze(6).expand(..., temporal_patch_size, ...)` 把单帧图像沿时间维复制 `temporal_patch_size=2`，这样图像和视频共享同一个 `Conv3d` patch embedding。
2. **每个 patch 维度**：`C * temporal_patch_size * patch_size * patch_size = 3 * 2 * 16 * 16 = 1536`。
3. **空间排布顺序**：permute 后是 `(block_row, block_col, in_row, in_col)`，即先把 2×2 合并块排在外面，块内 4 个 patch 连续。后续 `Qwen3VLVisionPatchMerger` 只要把连续 4 行直接 `view(-1, 4*hidden)` 就能完成 2×2 merge，**不需要像 Qwen2.5-VL 那样做 window index 重排**。
4. 输出 `image_grid_thw` 为 `[1, grid_h, grid_w]`，其中 `grid_h = H_resized / 16`，`grid_w = W_resized / 16`。

### 具体形状示例：两张 640×480 图像

假设两张输入图都是 `640×480`：

- `640 / 32 = 20`，`480 / 32 = 15`，本来就对齐 32，因此 `smart_resize` 后仍为 `640×480`。
- `grid_h = 640 / 16 = 40`，`grid_w = 480 / 16 = 30`。
- 每张图 patch 数：`40 * 30 = 1200`。
- `pixel_values`：每张 `[1200, 1536]`，两张拼接为 `[2400, 1536]`。
- `image_grid_thw`：`[[1, 40, 30], [1, 40, 30]]`（shape `[2, 3]`）。
- 每张图合并后的视觉 token 数：`1 * 40 * 30 / 4 = 300`；两张共 600 个 `<|image_pad|>`。

```python
pixel_values.shape    # torch.Size([2400, 1536])
image_grid_thw       # tensor([[ 1, 40, 30],
                     #         [ 1, 40, 30]])
```

## **Step 3：视频预处理与显式时间戳**

Qwen3-VL 的视频处理由 `Qwen3VLVideoProcessor` 完成，默认配置：

```python
class Qwen3VLVideoProcessor(BaseVideoProcessor):
    resample = PILImageResampling.BICUBIC
    size = {"shortest_edge": 128 * 32 * 32, "longest_edge": 32 * 32 * 768}
    patch_size = 16
    temporal_patch_size = 2
    merge_size = 2
    min_frames = 4
    max_frames = 768
    fps = 2
    do_sample_frames = True
```

- `min_pixels = 128 * 32 * 32 = 131072`
- `max_pixels = 32 * 32 * 768 = 786432`
- 默认按 `fps=2` 采样，最少 4 帧、最多 768 帧。

### 帧采样

```python
if num_frames is None and fps is not None:
    if metadata.fps is None:
        metadata.fps = 24
    num_frames = int(total_num_frames / metadata.fps * fps)
    num_frames = min(max(num_frames, self.min_frames), self.max_frames, total_num_frames)

indices = np.linspace(0, total_num_frames - 1, num_frames).round().astype(int)
```

视频的 `smart_resize` 与图像类似，但多一个时间预算 `t_bar = ceil(num_frames / temporal_factor) * temporal_factor`，约束的是 `t_bar * h_bar * w_bar`，`factor` 仍为 `patch_size * merge_size = 32`。

### 视频 patchify

```python
if pad := -num_frames % temporal_patch_size:
    repeats = videos[:, -1:].expand(-1, pad, -1, -1, -1)
    videos = torch.cat((videos, repeats), dim=1)
    num_frames += pad

grid_t = num_frames // temporal_patch_size
grid_h, grid_w = resized_height // patch_size, resized_width // patch_size

patches = videos.view(
    batch_size, grid_t, temporal_patch_size, channel,
    grid_h // merge_size, merge_size, patch_size,
    grid_w // merge_size, merge_size, patch_size,
)
patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
flatten_patches = patches.reshape(
    batch_size, grid_t * grid_h * grid_w,
    channel * temporal_patch_size * patch_size * patch_size,
)
```

与图像的区别：

- 帧数先补齐到 `temporal_patch_size=2` 的倍数（用最后一帧复制补齐）。
- `grid_t = num_frames / 2` 表示时间块数量，每个时间块包含 2 帧。
- 排布顺序为 `(grid_t, block_row, block_col, in_row, in_col)`：同一时间块内仍是 2×2 merge-block 顺序，时间块之间沿序列拼接。
- 输出 `video_grid_thw = [grid_t, grid_h, grid_w]`。

### 时间戳如何变成文本 token

这是 Qwen3-VL 替换 Qwen2.5-VL **T-RoPE（基于绝对时间的 temporal position）** 的核心改动。文本中不再靠位置编码表达秒数，而是把时间戳作为**真实文本 token** 插入在每一段视频视觉 token 前面。

HF `Qwen3VLProcessor.replace_video_token`：

```python
def replace_video_token(self, video_inputs: dict, video_idx: int, **kwargs) -> str:
    merge_length = self.video_processor.merge_size ** 2
    num_frames = video_inputs["video_grid_thw"][video_idx][0]
    frame_seqlen = video_inputs["video_grid_thw"][video_idx][1:].prod() // merge_length
    metadata = video_inputs["video_metadata"][video_idx]
    if metadata.fps is None:
        metadata.fps = 24
    curr_timestamp = self._calculate_timestamps(
        metadata.frames_indices, metadata.fps, self.video_processor.temporal_patch_size
    )
    video_placeholder = ""
    for frame_idx in range(num_frames):
        curr_time = curr_timestamp[frame_idx]
        video_placeholder += f"<{curr_time:.1f} seconds>"
        video_placeholder += self.vision_start_token
        video_placeholder += self.video_token * frame_seqlen
        video_placeholder += self.vision_end_token
    return video_placeholder

def _calculate_timestamps(self, indices, video_fps, merge_size=2):
    if not isinstance(indices, list):
        indices = indices.tolist()
    if len(indices) % merge_size != 0:
        indices.extend(indices[-1] for _ in range(merge_size - len(indices) % merge_size))
    timestamps = [idx / video_fps for idx in indices]
    # 每个 temporal patch 覆盖 merge_size 帧，取首尾帧时间戳均值
    timestamps = [
        (timestamps[i] + timestamps[i + merge_size - 1]) / 2
        for i in range(0, len(timestamps), merge_size)
    ]
    return timestamps
```

注意源码中的实际粒度：

- 这里的 `num_frames` 取的是 `video_grid_thw[0]`，即 **`grid_t`（时间块数）**，不是原始采样帧数。
- `_calculate_timestamps` 把每 `temporal_patch_size=2` 帧合并成一个时间戳，因此是 **每个 2 帧时间块一个时间戳**。
- `frame_seqlen = grid_h * grid_w // 4`，每个时间块内的视觉 token 数相同。
- 最终文本中每个时间块形态为：

```text
<{t:.1f} seconds><|vision_start|><|video_pad|> × frame_seqlen<|vision_end|>
```

`Qwen3VLProcessor.get_text_with_replacements` 还会把聊天模板外层原本的 `<|vision_start|><|video_pad|><|vision_end|>` 折叠成单个 `<|video_pad|>`，避免在整段视频外面再多套一层视觉边界符。

### 具体视频示例：2 秒、8 fps、采样 4 帧

假设原视频 2 秒、8 fps，共 `16` 帧：

- 按默认 `fps=2` 采样：`num_frames = int(16 / 8 * 2) = 4`。
- 采样帧索引：`np.linspace(0, 15, 4).round() = [0, 5, 10, 15]`。
- 时间戳（秒）：`[0, 0.625, 1.25, 1.875]`。
- 两两合并为 temporal patch 的时间戳：

```text
(0 + 0.625) / 2 = 0.3125  -> "<0.3 seconds>"
(1.25 + 1.875) / 2 = 1.5625 -> "<1.6 seconds>"
```

- 假设原视频 `640×480`，4 帧时 `4 * 640 * 480 = 1,228,800 > max_pixels(786,432)`，`beta = sqrt(1,228,800 / 786,432) = 1.25`，resize 到 `512×384`。
- `grid_t = 4 / 2 = 2`，`grid_h = 512 / 16 = 32`，`grid_w = 384 / 16 = 24`。
- `video_grid_thw = [[2, 32, 24]]`，总 patch 数 `2 * 32 * 24 = 1536`，`pixel_values_videos.shape = [1536, 1536]`。
- 每个时间块视觉 token 数 `frame_seqlen = 32 * 24 / 4 = 192`，视频共 `384` 个 `<|video_pad|>`。
- 时间戳部分的文本 token：

```text
<0.3 seconds><|vision_start|><|video_pad|>*192<|vision_end|><1.6 seconds><|vision_start|><|video_pad|>*192<|vision_end|>
```

这 384 个 `<|video_pad|>` 后面会被替换成 384 个视觉特征位置。由于时间戳是普通文本 token，`mm_token_type_ids` 在时间戳、`<|vision_start|>`、`<|vision_end|>` 上都是 0，只有真正的 `<|video_pad|>` 是 2。

![[qwen3vl_video_timestamp.svg]]

Qwen3-VL 视频时间戳构造：16 帧按 `fps=2` 采样为 4 帧，每 2 帧合并成一个 temporal patch，并把平均时间戳以普通文本 token 插在视觉 token 之前。

## **Step 4：视觉 token 展开与最终 batch**

图像和视频的 token 展开公式：

```python
merge_length = merge_size ** 2  # 4

# 图像
num_image_tokens = image_grid_thw[i].prod() // merge_length  # T * H * W / 4
# 实际 T=1
num_image_tokens = grid_h * grid_w // 4

# 视频
frame_seqlen = video_grid_thw[i][1:].prod() // merge_length  # H * W / 4
# 每个 temporal patch 重复 frame_seqlen 次，共 grid_t 块
```

`_extend_tokens` 会同时扩展 `input_ids`、`labels`、`loss_scale` 与 `mm_mask`：原始占位符位置的 label 保持 `-100`，新增出来的视觉 token 也全部是 `-100`；`mm_mask` 在图像 token 处为 `True`，最终由 `create_mm_token_type_ids` 映射为 `1`，视频 token 映射为 `2`。

### 两张 640×480 图像的完整示例

```python
# 文本 + 两张图像占位符展开后
input_ids.shape              # [1, L]，其中 L = 文本 token 数 + 2 * 300
labels.shape                 # [1, L]，视觉 token 对应位置为 -100
mm_token_type_ids.shape      # [1, L]，300 个图像位置为 1，其余文本/边界符为 0

pixel_values.shape           # [2400, 1536]
image_grid_thw               # [[1, 40, 30], [1, 40, 30]]

# HF Qwen3VLModel 内部 get_rope_index 返回
position_ids.shape           # [3, 1, L]（T / H / W 三轴）
# ms-swift 模板在 collator 中先拼成 [4, 1, L]，训练时拆成：
#   position_ids      [3, 1, L]  -> 给 M-RoPE
#   text_position_ids [1, L]     -> 给 causal mask / packing
```

视频 batch 则是：

```python
pixel_values_videos.shape    # [1536, 1536]
video_grid_thw               # [[2, 32, 24]]
mm_token_type_ids.shape      # [1, L]，384 个视频 token 位置为 2
# 但 get_rope_index 内部会先把 video_grid_thw 按时序拆成：
#   [[1, 32, 24], [1, 32, 24]]
# 因为两段时间戳把视频分成了两个独立的视觉段
```

## Step 5：训练损失权重（补充）

Qwen3-VL 技术报告指出，Qwen2.5-VL 使用 per-sample loss，而 Qwen3-VL 改为 **square-root-normalized per-token loss**：对逐 token loss 归一化后再开平方，使纯文本与多模态样本的梯度更均衡，在不明显损害纯文本能力的前提下提升多模态效果。训练侧对应到 template 的 `loss_scale` / `labels` 对齐机制；本文重点仍是模型结构与前向数据流。

# 模型架构图：

Qwen3-VL 由三个模块组成：

```text
文本 / 图像 / 视频
      │
      ├── 文本 tokenizer ──────────────────────────────┐
      │                                               │
      └── 图像/视频 → SigLIP-2 Vision Encoder          │
                         │  patch16 × temporal2      │
                         │  2D axial RoPE             │
                         │  bilinear 48×48 绝对位置    │
                         │  24 / 27 个 ViT block      │
                         │                            │
                         ├── 主 merger (2×2) ────→ visual tokens
                         │                            │
                         └── DeepStack mergers ──→ 3 份中间层视觉特征
                                                      │
                                                      ▼
                                       Qwen3 LM Dense / MoE Decoder
                                       interleaved MRoPE + DeepStack 注入
```

各规格的关键配置（从官方 `config.json` / `vision_config` 读取）：

| 模型 | 文本 hidden | 文本 layers | 文本 heads (q/kv) | 文本 MLP | 视觉 hidden | 视觉 depth | DeepStack 索引 | 视觉 MLP | out_hidden | MoE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Qwen3-VL-2B | 2048 | 28 | 16 / 8 | 6144 | 1024 | 24 | `[5, 11, 17]` | 4096 | 2048 | — |
| Qwen3-VL-4B | 2560 | 36 | 32 / 8 | 9728 | 1024 | 24 | `[5, 11, 17]` | 4096 | 2560 | — |
| Qwen3-VL-8B | 4096 | 36 | 32 / 8 | 12288 | 1152 | 27 | `[8, 16, 24]` | 4304 | 4096 | — |
| Qwen3-VL-32B | 5120 | 64 | 64 / 8 | 25600 | 1152 | 27 | `[8, 16, 24]` | 4304 | 5120 | — |
| Qwen3-VL-30B-A3B | 2048 | 48 | 32 / 4 | 6144 | 1152 | 27 | `[8, 16, 24]` | 4304 | 2048 | 128 experts / top-8 / 768 |
| Qwen3-VL-235B-A22B | 4096 | 94 | 64 / 4 | 12288 | 1152 | 27 | `[8, 16, 24]` | 4304 | 4096 | 128 experts / top-8 / 1536 |

所有规格共享：

- 文本：`head_dim = 128`，`vocab_size = 151936`，`rope_theta = 5,000,000`，`max_position_embeddings = 262144`，`mrope_section = [24, 20, 20]`，`mrope_interleaved = true`，`rms_norm_eps = 1e-6`。
- 视觉：`patch_size = 16`，`temporal_patch_size = 2`，`spatial_merge_size = 2`，`num_heads = 16`，`num_position_embeddings = 2304`（即 48×48 可学习位置网格），激活 `gelu_pytorch_tanh`。
- 视觉编码器：小模型（2B/4B）使用 SigLIP2-Large（300M）规模，hidden 1024 / 24 层 / intermediate 4096 / head_dim 64；大模型（8B/32B/MoE）使用 SigLIP2-SO-400M 规模，hidden 1152 / 27 层 / intermediate 4304 / head_dim 72。

### 与 Qwen2.5-VL 的架构差异速查

| 维度 | Qwen2.5-VL | Qwen3-VL |
| --- | --- | --- |
| 视觉编码器 | Qwen2.5-ViT，自研结构 | SigLIP-2 初始化并继续动态分辨率训练 |
| patch 大小 | 14 | 16 |
| 视觉 block 归一化 | RMSNorm | LayerNorm |
| 视觉 MLP | SwiGLU 门控结构 | 两层 MLP + GELU tanh |
| 视觉注意力 | window attention + 少数 full attention | packed full spatial attention（按时间片分段，无 window） |
| 视觉位置编码 | 2D RoPE | 可学习 48×48 绝对位置双线性插值 + 2D axial RoPE |
| 视觉到语言 | 单个 2×2 merger | 主 merger + 3 个 DeepStack 专用 merger |
| DeepStack | 无 | 视觉 block 8/16/24（小模型 5/11/17）注入 LLM 前 3 层 |
| 多模态位置编码 | chunked MRoPE | Interleaved MRoPE |
| 视频时间 | T-RoPE / `second_per_grid_ts` 绝对时间 | 文本时间戳 `<x.x seconds>` + 逐时间块 position id |
| 文本骨干 | Qwen2.5 LM | Qwen3 LM，新增 q_norm/k_norm，支持 dense / MoE |
| 训练损失 | per-sample loss | square-root normalized per-token loss |

# Visual Encoder

Qwen3-VL 的视觉编码器是 `Qwen3VLVisionModel`，结构上对应 SigLIP-2 的 ViT 骨干，但为了动态分辨率、视频和 DeepStack 做了改造。先看整体 `__init__` 与 `forward`：

```python
class Qwen3VLVisionModel(Qwen3VLPreTrainedModel):
    def __init__(self, config: Qwen3VLVisionConfig, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3VLVisionPatchEmbed(config=config)

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings ** 0.5)  # 48
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"

        self.rotary_emb = Qwen3VLVisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList(
            [Qwen3VLVisionBlock(config) for _ in range(config.depth)]
        )
        self.merger = Qwen3VLVisionPatchMerger(config=config, use_postshuffle_norm=False)

        self.deepstack_visual_indexes = config.deepstack_visual_indexes
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLVisionPatchMerger(config=config, use_postshuffle_norm=True)
                for _ in range(len(config.deepstack_visual_indexes))
            ]
        )
        self.gradient_checkpointing = False
        self.post_init()

    def forward(self, hidden_states, grid_thw, **kwargs):
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            mode=self.interpolation_mode,
            align_corners=self.interpolation_align_corners,
            spatial_merge_size=self.config.spatial_merge_size,
            kwargs=kwargs,
        )
        position_ids = get_vision_position_ids(
            grid_thw, self.spatial_merge_size, kwargs=kwargs
        )
        cu_seqlens, max_seqlen = get_vision_attention_seqlens(
            grid_thw, self.config, kwargs=kwargs
        )

        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)

        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[
                    self.deepstack_visual_indexes.index(layer_num)
                ](hidden_states)
                deepstack_feature_lists.append(deepstack_feature)

        merged_hidden_states = self.merger(hidden_states)

        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
            deepstack_features=deepstack_feature_lists,
        )
```

也就是说视觉侧前向分成 6 步：patch embedding → 可学习 2D 绝对位置插值 → 2D axial RoPE → packed attention + block 循环 → 中间层 DeepStack 提取 → 最终 2×2 MLP merger。

![[qwen3vl_vision_deepstack.svg]]

Qwen3-VL Vision Encoder 与 DeepStack：ViT 在第 8 / 16 / 24 层引出中间特征，经各自的 merger 后加到 LLM 前 3 层的视觉位置上。

## Step1：Patch Embedding

```python
class Qwen3VLVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels, self.embed_dim,
            kernel_size=kernel_size, stride=kernel_size, bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states
```

数学上等价于对每个 patch 的 `1536` 维向量做线性投影再加 bias：

$$
x_{\text{patch}} \in \mathbb{R}^{3 \times 2 \times 16 \times 16}
\;\xrightarrow{\;\text{Conv3d}(3, d_v, k=(2,16,16), s=(2,16,16))\;}
h \in \mathbb{R}^{d_v}
$$

- 大模型 `d_v = 1152`，小模型 `d_v = 1024`。
- `bias=True`：这是 SigLIP-2 风格 ViT 的常见设置，也区别于 Qwen2.5-VL vision patch embed 的实现。
- 继续保持 `hidden_states` 的序列顺序：`pixel_values` 已经是 merge-block 顺序，`Conv3d` 逐行独立处理，不会打乱顺序。

对两张 640×480 图：

```text
pixel_values [2400, 1536]
  → view [2400, 3, 2, 16, 16]
  → Conv3d stride=(2,16,16), 1152 out channels
  → [2400, 1152]
```

## Step2：可学习 2D 绝对位置编码 + 双线性插值

Qwen3-VL 视觉侧有两套位置信息：

1. **可学习绝对位置**：`nn.Embedding(2304, hidden_size)`，等价于一张 `48×48` 的位置表；根据每张图的 `(H, W)` patch 网格做 **bilinear 插值**，再按 patch 位置 gather 出来加到 patch embedding 上。
2. **2D axial RoPE**：在每层 attention 的 Q/K 上旋转相对位置，下一节介绍。

为什么需要插值？`pos_embed` 只有 `48×48=2304` 个位置，而动态分辨率下图像 patch 网格可以是 `40×30`、`64×48` 等任意尺寸；必须把固定大小的可学习位置表重采样到当前网格。技术报告说明该设计遵循 CoMP：使用 2D-RoPE 处理相对位置，同时对绝对位置 embedding 按输入尺寸插值。

核心计算：

```python
# 每个位置的 (row, col) 在 merge-block 顺序下解码出来
# 对 48×48 位置表做 bilinear 采样，得到 4 个 tap 的索引与权重
interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
    grid_thw,
    num_grid_per_side=48,
    mode="bilinear",
    align_corners=True,
    spatial_merge_size=2,
)
pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
```

`get_vision_interpolation_indices_and_weights` 中坐标映射（`align_corners=True`）：

- 目标网格第 `r` 行（`0 ≤ r < H`）映射到源 48×48 表的连续坐标：

$$
y_r = r \cdot \frac{48 - 1}{H - 1}
$$

- 列坐标同理：

$$
x_c = c \cdot \frac{48 - 1}{W - 1}
$$

- 取上下左右四个整数格点，权重为双线性权重；最终：

$$
p_{r,c} = \sum_{k=1}^{4} w_k \cdot E[\text{idx}_k]
$$

其中 `E` 是 `[2304, d_v]` 的 `pos_embed` 表。源码用 `mode='bilinear'`、`align_corners=True`，每个 patch 固定 4 个 tap；如果是 bicubic 则 16 个 tap。

注意 `get_vision_interpolation_indices_and_weights` 的 `within` 解码专门适配了可能出现的 merge-block 顺序：

```python
# within 是单个帧内的 flat patch 下标（0 .. h*w-1）
blocks_w = widths // merge
in_col = within % merge
in_row = (within // merge) % merge
block_col = (within // (merge * merge)) % blocks_w
block_row = within // (merge * merge * blocks_w)
row = block_row * merge + in_row
col = block_col * merge + in_col
```

这段代码和 `patchify` 的 `(grid_h/merge, grid_w/merge, merge, merge)` 排布完全对应：`merge=2` 时，序列里的前 4 个 patch 是左上角 2×2 块，接着是同一 block row 的下一个块。如果这里仍按 raster 顺序解释，位置编码和 patch embedding 就会错位。

对两张 640×480 图：

- 每张图 `H=40, W=30`，共 `1200` 个 patch；
- 每个 patch 查 4 个 tap → `interp_indices [2400, 4]`、`interp_weights [2400, 4]`（两张图拼接）；
- 插值后 `pos_embeds [2400, 1152]`，与 patch embedding 相加。

## Step3：2D Axial RoPE

```python
class Qwen3VLVisionRotaryEmbedding(nn.Module):
    """
    Simple axial 2D rope with same freqs used for H and W grids. The freqs are
    pre-computed using `head-dim//4` which is later used to concat H and W positions.
    The final angles rotate over the whole head dim, no partial rotation involved.
    """

    def __init__(self, config: Qwen3VLVisionConfig):
        super().__init__()
        self.rope_type = config.rope_parameters["rope_type"]
        inv_freq, self.attention_scaling = self.compute_axial_rope_parameters(config)
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(config, **kwargs):
        base = config.rope_parameters["rope_theta"]
        dim = config.head_dim or config.hidden_size // config.num_attention_heads
        spatial_dim = dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        return inv_freq, 1.0

    def forward(self, x, position_ids):
        # position_ids: (N, 2) — column 0 = h coords, column 1 = w coords
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling
        cos = self.recomposition_frequencies(cos)
        sin = self.recomposition_frequencies(sin)
        return cos, sin

    def recomposition_frequencies(self, freq):
        freq = freq.flatten(1)
        return torch.cat([freq, freq], dim=-1)
```

### 维度分析

大模型：`hidden=1152, num_heads=16`，则

- `head_dim = 1152 / 16 = 72`
- `spatial_dim = head_dim // 2 = 36`
- `inv_freq` 长度 `18`（`arange(0, 36, 2)`）：

$$
\text{inv\_freq}_i = \frac{1}{\theta^{2i/36}},\quad i = 0,\dots,17
$$

小模型：`hidden=1024, num_heads=16`，`head_dim=64`，`spatial_dim=32`，`inv_freq` 长度 16。

对于每个视觉 token，坐标为 `(h, w)`：

- `freqs` 先算成 `(N, 2, 18)`：第 0 列是 $h \cdot \text{inv\_freq}$，第 1 列是 $w \cdot \text{inv\_freq}$。
- `flatten(1)` 得到 `(N, 36)`：`[H_0..H_17, W_0..W_17]`。
- `cat([freq, freq], dim=-1)` 得到 `(N, 72)`：`[H_freq, W_freq, H_freq, W_freq]`。
- 因此整张 cos/sin 是 `(N, 72)`，直接覆盖完整 `head_dim`，而不是像某些 2D RoPE 实现那样只旋转一半维度。

```python
def apply_rotary_pos_emb_vision(q, k, cos, sin):
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)
```

`rotate_half` 将 72 维切成前后两半 36+36 再旋转，所以配对关系是：

- 前 18 维（H 频率）↔ 第 36–53 维（H 频率）
- 第 18–35 维（W 频率）↔ 第 54–71 维（W 频率）

也就是 H 方向 18 个频率对、W 方向 18 个频率对，各占 36 维，合计 72 维。代码中的 `cos.unsqueeze(-2)` 把形状变为 `(N, 1, 72)`，可直接广播到 `q` 的 `(N, 16, 72)`（在注意力实现里会再转置成 `(1, 16, N, 72)`）。

### 视觉 position id 的顺序

`get_vision_position_ids(grid_thw, spatial_merge_size)` 负责生成 `(N, 2)` 的 `(h, w)` 坐标：

```python
for (t, h, w), merge_size in zip(grid_thw.tolist(), spatial_merge_size.tolist()):
    hpos_ids, wpos_ids = torch.meshgrid(
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing="ij",
    )
    block_shape = (h // merge_size, merge_size, w // merge_size, merge_size)
    hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
    wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
    if include_temporal:
        ...
    else:
        position_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
```

这里的顺序同样是 `(block_row, block_col, in_row, in_col)`：

- `hpos_ids` 原本按 `(h, w)` raster 生成；
- reshape 为 `(h/2, 2, w/2, 2)` 后 `transpose(1, 2)` 变成 `(h/2, w/2, 2, 2)`；
- flatten 后正好与 `patchify` 的 merge-block 顺序一致；
- `.repeat(t, 1)` 表示视频的每个时间片重复同样的 (h, w) 坐标；不过后续 attention 的 `cu_seqlens` 会把每个时间片分开。

这样 patch embedding、绝对位置插值、RoPE 坐标三者使用的是同一套 token 顺序，这是 Qwen3-VL 去掉 window reorder 后仍能正确对齐的关键。

## Step4：Packed Vision Attention（逐时间片、全局空间注意力）

### cu_seqlens 如何切段

```python
def get_vision_cu_seqlens(grid_thw, merge_temporal=False, kwargs=None):
    if merge_temporal:
        seqlens = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    else:
        seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)
```

Qwen3-VL 的 `Qwen3VLVisionModel.forward` 调用 `get_vision_attention_seqlens(grid_thw, config)`，默认 `merge_temporal=False`，含义是：

- 对图像 `T=1`：每张图一个 segment，长度 `H * W`；
- 对视频 `T=grid_t`：**每个 temporal patch（2 帧）独立成一个 segment**，长度 `H * W`，共 `T` 段。

对前面两张 640×480 图像：

```text
grid_thw = [[1, 40, 30], [1, 40, 30]]
seqlens  = [1200, 1200]
cu_seqlens = [0, 1200, 2400], max_seqlen = 1200
```

对视频 `[[2, 32, 24]]`：

```text
seqlens  = [768, 768]
cu_seqlens = [0, 768, 1536], max_seqlen = 768
```

也就是每段 2 帧时间块内部做完整的 `H×W` 空间自注意力，时间块之间不互相注意；时序信息由后续 LLM 侧的显式时间戳文本和逐块位置建模负责。这与 Qwen2.5-VL 的 window attention + 少数 full attention 不同：Qwen3-VL 没有 `window_size`、窗口索引或 `fullatt_block_indexes`，所有 ViT block 都是同一套 packed attention。

### Attention 实现

```python
class Qwen3VLVisionAttention(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        if is_flash_attention_requested(self.config):
            attn_output, _ = attention_interface(
                self, query_states, key_states, value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2)
                for tensor in (query_states, key_states, value_states)
            ]
            attn_outputs = [
                attention_interface(
                    self, q, k, v, attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output
```

几个实现细节：

1. **QKV 合并投影**：`qkv = Linear(hidden, 3*hidden, bias=True)`，一次算出 QKV，再 reshape 为 `(N, 3, 16, head_dim)`。
2. **双向、非 causal**：`is_causal=False`，每个 segment 内所有空间 patch 互相可见。
3. **FlashAttention 路径**：直接把 `cu_seqlens` 传给 `cu_seq_lens_q/k`，根据 `max_seqlen` 完成变长 packed attention。
4. **非 Flash 路径**：按 `cu_seqlens` 把张量切分成真正的图片/时间片段，逐段调用 SDPA/eager attention，再拼回去；效果与 packed 等价。
5. **无窗口划分**：没有 Qwen2.5-VL 里的 `get_window_index`、`cu_window_seqlens` 或 `rot_pos_emb` 的 window reorder。

对两张 640×480 图，注意力张量形状：

```text
qkv(hidden_states): [2400, 3456]
reshape:            [2400, 3, 16, 72]
q/k/v per head:     [2400, 16, 72] → [1, 16, 2400, 72]
attention:          segment 0 内 1200 个 token 互看，segment 1 内 1200 个 token 互看
out:                [2400, 1152] → proj → [2400, 1152]
```

复杂度上，每个 segment 是 $O((H \cdot W)^2 \cdot d)$；通过 `smart_resize` 限制像素预算，避免高分辨率输入的二次项爆炸。视频因为按 temporal patch 分段，复杂度是 $O(T \cdot (H \cdot W)^2)$，随帧数线性增长，而不是 $O((T \cdot H \cdot W)^2)$。

## Step5：Vision Block（LayerNorm + GELU MLP）

```python
class Qwen3VLVisionMLP(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]  # gelu_pytorch_tanh

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3VLVisionBlock(ActivationCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(config=config)
        self.mlp = Qwen3VLVisionMLP(config=config)

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states
```

视觉 block 采用标准 pre-norm Transformer 结构：

$$
x \leftarrow x + \operatorname{Attn}(\operatorname{LN}_1(x))
$$

$$
x \leftarrow x + \operatorname{MLP}(\operatorname{LN}_2(x))
$$

其中：

- 归一化是 `nn.LayerNorm(eps=1e-6)`，不是 Qwen2.5-VL 的 RMSNorm；这是 SigLIP-2 视觉骨干的典型设置。
- MLP 是普通两层 GELU（`gelu_pytorch_tanh`），不是 LLM 侧的 SwiGLU；`bias=True`。
- 大模型 `linear_fc1: 1152 → 4304`，`linear_fc2: 4304 → 1152`。
- 小模型 `linear_fc1: 1024 → 4096`，`linear_fc2: 4096 → 1024`。

大模型共 27 个 block，小模型 24 个 block。

## Step6：Merger 与 DeepStack

### 主 merger 与 DeepStack merger 的 norm 顺序差异

```python
class Qwen3VLVisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size ** 2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(
            x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x
        ).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x
```

这个类有两种模式：

| 模式 | `use_postshuffle_norm` | LayerNorm 维度 | 使用位置 |
| --- | --- | ---: | --- |
| 主 merger | `False` | `hidden_size`（1152 / 1024） | `self.merger`，最后输出视觉 token |
| DeepStack merger | `True` | `hidden_size * 4`（4608 / 4096） | `deepstack_merger_list`，3 个 |

具体流程（以大模型 `hidden=1152, out_hidden=4096` 为例）：

**主 merger（pre-shuffle norm）**：

```text
x: [N, 1152]
  → LayerNorm(1152) 逐 patch
  → view(-1, 4608)  // 连续 4 个 patch（一个 2×2 block）拼接
  → Linear(4608, 4608)
  → GELU
  → Linear(4608, 4096)
  → [N/4, 4096]
```

**DeepStack merger（post-shuffle norm）**：

```text
x: [N, 1152]
  → view(-1, 4608)  // 先拼成 2×2 block
  → LayerNorm(4608)
  → Linear(4608, 4608)
  → GELU
  → Linear(4608, 4096)
  → [N/4, 4096]
```

对于小模型 `hidden=1024, out_hidden=2048/2560`：hid × 4 = 4096，`linear_fc1` 是 `4096 → 4096`，`linear_fc2` 是 `4096 → out_hidden`。

### DeepStack 如何提取和返回

```python
deepstack_feature_lists = []
for layer_num, blk in enumerate(self.blocks):
    hidden_states = blk(...)
    if layer_num in self.deepstack_visual_indexes:
        deepstack_feature = self.deepstack_merger_list[
            self.deepstack_visual_indexes.index(layer_num)
        ](hidden_states)
        deepstack_feature_lists.append(deepstack_feature)

merged_hidden_states = self.merger(hidden_states)
return BaseModelOutputWithDeepstackFeatures(
    last_hidden_state=hidden_states,
    pooler_output=merged_hidden_states,
    deepstack_features=deepstack_feature_lists,
)
```

- 大模型 `deepstack_visual_indexes = (8, 16, 24)`：在 **0-based 第 8、16、24 个 block 输出之后** 各接一个 DeepStack merger，得到 3 份视觉特征，分别送入 LLM 第 0、1、2 层。
- 小模型 `(5, 11, 17)`，同样取 3 个中间层，适配 24 层 ViT。
- 每份 DeepStack 特征与主 merger 的输出同长度（都是 `N/4` 个 token），但来自不同深度的 ViT 表示：较浅层保留更多低层纹理/边缘，较深层包含更强语义。
- 主输出 `pooler_output` 用于替换 LLM 输入中的 `<|image_pad|>/<|video_pad|>`；DeepStack 特征通过残差加在视觉位置的 hidden state 上，不增加序列长度。

对两张 640×480 图：

```text
N = 2400 个 patch
last_hidden_state:   [2400, 1152]
pooler_output:       [600, 4096]       # 两张图共 300+300 = 600 个视觉 token
deepstack_features:  [ [600, 4096], [600, 4096], [600, 4096] ]
```

（注意：实际 `VisionModel` 对多图是按 `grid_thw` 拼接在一起前向的；`Qwen3VLModel` 再按每张图的 token 数拆分/拼接，形状合起来就是 600。）

# Qwen3 LM Decoder

Qwen3-VL 的语言模型部分是 Qwen3 文本骨干，分成 `Qwen3VLModel`（多模态外壳）+ `Qwen3VLTextModel`（文本解码器）+ `Qwen3VLForConditionalGeneration`（带 `lm_head`）。8B 文本配置：

```python
hidden_size = 4096
intermediate_size = 12288
num_hidden_layers = 36
num_attention_heads = 32
num_key_value_heads = 8
head_dim = 128
vocab_size = 151936
rope_theta = 5_000_000
max_position_embeddings = 262144
rms_norm_eps = 1e-6
rope_scaling = {
    "mrope_interleaved": True,
    "mrope_section": [24, 20, 20],
    "rope_type": "default",
}
```

与 Qwen2.5-VL 相比，Qwen3 文本骨干增加了 **QK-Norm**（`q_norm` / `k_norm`），位置编码换成 **Interleaved MRoPE**，上下文扩展到 256K，并新增 MoE 变体。

## Step1：输入 Embedding 与视觉 token 替换

`Qwen3VLModel.forward` 先做文本 embedding，再调用视觉编码器，然后把视觉特征 scatter 回占位符位置：

```python
if inputs_embeds is None:
    inputs_embeds = self.get_input_embeddings()(input_ids)

if mm_encoder_outputs["image"] is not None:
    image_embeds = mm_encoder_outputs["image"].pooler_output
    deepstack_image_embeds = mm_encoder_outputs["image"].deepstack_features
    image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
    image_mask, _ = self.get_placeholder_mask(
        input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
    )
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

if mm_encoder_outputs["video"] is not None:
    video_embeds = mm_encoder_outputs["video"].pooler_output
    deepstack_video_embeds = mm_encoder_outputs["video"].deepstack_features
    video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
    _, video_mask = self.get_placeholder_mask(
        input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
    )
    inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
```

关键点：

1. **占位符数量校验**：`get_placeholder_mask` 统计 `image_token_id`/`video_token_id` 数量，检查 `num_tokens * hidden_size == features.numel()`，不一致直接报错。
2. **`masked_scatter` 按顺序填充**：`image_embeds` 是按 `image_grid_thw` 拼接好的 `[总视觉 token 数, hidden]`，`masked_scatter` 按序列中 `True` 位置顺序填入。图像和视频同时存在时也分别 fill 对应 mask。
3. **`visual_pos_masks`**：在 `mask[..., 0]` 之后得到 `[B, L]` 布尔 mask，标记哪些位置属于视觉 token；它是 DeepStack 注入时的索引。
4. **DeepStack 的 3 份特征也按相同顺序对齐**；如果图像和视频同时存在，代码会先分配 `zeros[visual_pos_masks.sum(), hidden]`，再分别把 `image_mask_joint` 和 `video_mask_joint` 位置填进去。

以两张 640×480 图、600 个视觉 token 为例：

```text
input_ids:         [1, L]
inputs_embeds:     [1, L, 4096]
image_embeds:      [600, 4096]
image_mask:        [1, L, 1]（600 个 True）
masked_scatter 后：600 个 <|image_pad|> 位置被视觉特征替换
visual_pos_masks:  [1, L]（600 个 True）
deepstack_visual_embeds: 3 × [600, 4096]
```

## Step2：Interleaved MRoPE 与 `get_rope_index`

这是 Qwen3-VL 最重要的位置编码改动。先说结论：

- Qwen2.5-VL：把 `head_dim` 的频率维度按 `mrope_section * 2` 切成 **连续大块**，分别分配给 T/H/W；例如 `[16,24,24,16,24,24]` 表示 T 占一段、H 占一段、W 占一段，再重复一次。
- Qwen3-VL：把 T/H/W 的 **单个频率通道交替穿插** 在每 3 个通道中，使每个轴都能覆盖低频和高频，报告指出这样能缓解 chunked MRoPE 的频率谱不均衡，提升长视频理解。

### 2.1 视觉位置如何计算

`Qwen3VLModel.get_vision_position_ids` 为一个视觉块生成 `(3, T*H*W)` 的 T/H/W 坐标：

```python
def get_vision_position_ids(
    self,
    start_position: int,
    grid_thw,
    temp_merge_size: int = 1,
    spatial_merge_size: int = 1,
    time_interval: float = 1.0,
    device=None,
):
    llm_grid_t, llm_grid_h, llm_grid_w = (
        grid_thw[0].item() // temp_merge_size,
        grid_thw[1].item() // spatial_merge_size,
        grid_thw[2].item() // spatial_merge_size,
    )

    position_temporal = (torch.arange(llm_grid_t, device=device) * time_interval).long()
    position_height = torch.arange(llm_grid_h, device=device) + start_position
    position_width = torch.arange(llm_grid_w, device=device) + start_position

    T_grid, H_grid, W_grid = torch.meshgrid(
        position_temporal, position_height, position_width, indexing="ij"
    )
    vision_position_ids = torch.stack([T_grid, H_grid, W_grid], dim=0).reshape(3, -1)
    vision_position_ids[0] += start_position
    return vision_position_ids
```

注意几个细节：

- `llm_grid_h = grid_h // spatial_merge_size`，`llm_grid_w = grid_w // spatial_merge_size`，因为进入 LLM 的是 merger 后 `2×2` 合并过的 token。
- `T_grid` 先生成 `0..llm_grid_t-1` 再整体加上 `start_position`；`H/W` 直接加 `start_position`。因此图像块内部：
  - 时间坐标全都等于 `start_position`（`llm_grid_t=1`）；
  - 高度坐标覆盖 `start_position .. start_position + H/2 - 1`；
  - 宽度坐标覆盖 `start_position .. start_position + W/2 - 1`；
- `meshgrid(..., indexing="ij")` 后 `reshape(3, -1)` 的 token 顺序是 `(t, h, w)`：同一高度行内按宽度递增，正好对应 merger 后的 raster 顺序；
- `time_interval` 在 `get_rope_index` 的调用中未传入（默认 1.0），Qwen3-VL 不再像 Qwen2.5-VL 那样按真实秒数缩放时间坐标。

对两张 640×480 图的第一个图像块，假设它在序列中的 `current_pos = 10`：

```text
merged grid: H' = 40/2 = 20, W' = 30/2 = 15, T' = 1
T 坐标：全部 10
H 坐标：10,10,...,10 (15 个), 11,11,...（共 20 行，范围 10..29）
W 坐标：10..24 循环 20 行
共 300 个 token
```

`current_pos` 更新为 `vision_position_ids.max() + 1 = 10 + max(20, 15) = 30`。也就是说图像块只让绝对位置推进 **`max(H/2, W/2)`**，而不是 300 个 token 的序列长度。这是 M-RoPE 对高分辨率图像做的位置压缩。

### 2.2 `get_rope_index`

```python
def get_rope_index(
    self,
    input_ids: torch.LongTensor,
    mm_token_type_ids: torch.IntTensor,
    image_grid_thw: torch.LongTensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs,
):
    # 视频按时间块拆分：grid_t 行变成 grid_t 个 T=1 的 grid
    if video_grid_thw is not None:
        video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
        video_grid_thw[:, 0] = 1
    spatial_merge_size = self.config.vision_config.spatial_merge_size

    mrope_position_deltas = []
    position_ids = torch.zeros(
        3, input_ids.shape[0], input_ids.shape[1],
        dtype=input_ids.dtype, device=input_ids.device,
    )
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }

    for batch_idx, current_input_ids in enumerate(input_ids):
        input_token_type = mm_token_type_ids[batch_idx]
        if attention_mask is not None:
            current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
            input_token_type = input_token_type[attention_mask[batch_idx].bool()]

        input_type_group = []
        for key, group in itertools.groupby(
            enumerate(input_token_type.tolist()), lambda x: x[1]
        ):
            group = list(group)
            start_index = group[0][0]
            end_index = group[-1][0] + 1
            input_type_group.append((key, start_index, end_index))

        current_pos = 0
        llm_pos_ids_list = []
        for modality_type, start_idx, end_idx in input_type_group:
            # text == 0
            if modality_type == 0:
                text_len = end_idx - start_idx
                llm_pos_ids_list.append(
                    torch.arange(text_len, device=input_ids.device)
                    .view(1, -1).expand(3, -1) + current_pos
                )
                current_pos += text_len
            # image == 1, video == 2
            else:
                grid_thw = next(grid_iters[modality_type])
                vision_position_ids = self.get_vision_position_ids(
                    current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
                )
                llm_pos_ids_list.append(vision_position_ids)
                current_pos = vision_position_ids.max() + 1
        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        if attention_mask is not None:
            position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
        else:
            position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
        mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
    mrope_position_deltas = torch.tensor(
        mrope_position_deltas, device=input_ids.device
    ).unsqueeze(1)
    return position_ids, mrope_position_deltas
```

这段代码的逻辑可以概括为：

1. **先拆视频**：`video_grid_thw` 按 `grid_t` 重复成 `grid_t` 个 `[1, H, W]`。因为视频文本中有显式时间戳把每个时间块隔开，每个 `<|video_pad|>*frame_seqlen` 都被视为一个 T=1 的独立视觉段。
2. **按 `mm_token_type_ids` 的连续段分组**：
   - 连续 0 → 文本段；
   - 连续 1 → 图像段；
   - 连续 2 → 视频时间块段。
3. **文本段**：三轴位置都使用 `arange(text_len) + current_pos`，文本 token 沿用了普通 1D 递增位置。
4. **图像/视频段**：按顺序取下一个 `grid_thw`，调用 `get_vision_position_ids(current_pos, grid_thw, 1, spatial_merge_size)`，坐标是 2D 网格 + `current_pos` 偏移。
5. **`current_pos` 推进**：视觉段用 `max(max_T, max_H, max_W) + 1`，所以是 `current_pos + max(T, H/2, W/2)`；文本段用 `text_len`。
6. **返回** `position_ids [3, B, L]` 与 `mrope_position_deltas [B, 1]`。`delta = max_pos + 1 - L`，用于增量生成时推算后续文本位置。

一个关键约束：

```python
if has_multimodal and mm_token_type_ids is None and input_ids is not None:
    raise ValueError(
        "Multimodal data was passed ... but `mm_token_type_ids` is missing. "
        "Please pass `mm_token_type_ids` to the model so that multimodal RoPE (M-RoPE) can be computed correctly."
    )
```

因为 Qwen3-VL 不再通过特殊 token 边界规则区分视觉段，而是完全依赖 `mm_token_type_ids` 的连续段来切分视觉区域；如果只给 `image_grid_thw` 不给 `mm_token_type_ids`，模型无法构造正确的 3 轴位置。

### 2.3 Interleaved 频率重排

```python
class Qwen3VLTextRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen3VLTextConfig):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn = self.compute_default_rope_parameters
        inv_freq, self.attention_scaling = rope_init_fn(self.config)
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)
        self.mrope_section = config.rope_parameters.get("mrope_section", [24, 20, 20])

    def forward(self, x, position_ids):
        # position_ids 广播成 (3, B, L)
        position_ids = position_ids.expand(3, -1, -1)
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling
        sin = self.recomposition_frequencies(sin)
        cos = self.recomposition_frequencies(cos)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def recomposition_frequencies(self, freq):
        freqs_thw = freq[0]  # 先以 T 的频率为底
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[dim, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)
```

逐步分析 8B 配置：

- `head_dim = 128`，`inv_freq` 长度 `64`：

$$
\text{inv\_freq}_i = \frac{1}{5{,}000{,}000^{2i/128}},\quad i = 0,\dots,63
$$

- 输入 `position_ids` 形状 `(3, B, L)`：三行分别是 T/H/W 坐标（如果没有 3 行，`expand(3,-1,-1)` 会复制成 3 行）。
- `freqs` 形状 `(3, B, L, 64)`：`freqs[a]` 对应第 a 个轴在 64 个频率通道上的角度。
- `recomposition_frequencies`：
  - 先取 `freqs_thw = freq[0]`，即所有通道默认用 **T 轴** 频率；
  - `dim=1`（H）：`length = mrope_section[1] * 3 = 20 * 3 = 60`，`idx = slice(1, 60, 3)`，即通道 `1, 4, 7, ..., 58`（20 个），替换成 H 轴频率；
  - `dim=2`（W）：`length = 20 * 3 = 60`，`idx = slice(2, 60, 3)`，即通道 `2, 5, 8, ..., 59`（20 个），替换成 W 轴频率；
  - 剩下的通道 `0, 3, 6, ..., 57`（20 个）以及尾部 `60, 61, 62, 63`（4 个）保持 T 轴频率。
- 通道归属表（`i = 0..63`）：

| 通道条件 | 来源 | 通道数 |
| --- | --- | ---: |
| `i < 60` 且 `i % 3 == 0` | T | 20 |
| `i < 60` 且 `i % 3 == 1` | H | 20 |
| `i < 60` 且 `i % 3 == 2` | W | 20 |
| `i >= 60` | T | 4 |

因此：

- T 共 `20 + 4 = 24` 个频率通道；
- H 共 `20` 个；
- W 共 `20` 个；
- 总计 `24 + 20 + 20 = 64 = head_dim / 2`，与 `mrope_section = [24, 20, 20]` 完全对应。

最后 `torch.cat((freqs_thw, freqs_thw), dim=-1)` 把 64 维频率拼成 128 维（前 64 与后 64 相同），与标准 RoPE 的 `(freq, freq)` 结构一致：

![[mrope_layout_comparison.svg]]

MRoPE 频率通道布局对比：Qwen3-VL 通过 `slice(1, 60, 3)` / `slice(2, 60, 3)` 交错取出 H / W 通道，尾部 60–63 保持 T 轴；Qwen2.5-VL 则是 `[16, 24, 24]` 连续分块。

```text
freqs_thw: [B, L, 64]
cos/sin:   [B, L, 128]
```

在 `apply_rotary_pos_emb` 中，`cos/sin` 通过 `unsqueeze(1)` 广播到 `[B, 1, L, 128]`，对 Q/K 的每个 head 应用标准的 `rotate_half` 旋转：

```python
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

与 Qwen2.5-VL 对比：Qwen2.5 的 `apply_multimodal_rotary_pos_emb` 把 `mrope_section * 2` 按连续块切开，第 `i` 块按 `i % 3` 选 T/H/W；Qwen3-VL 把 `mrope_section[dim] * 3` 作为总跨度，再用 `slice(offset, length, 3)` 每隔 3 个通道取一个。这样每个轴的频率不再是“低频段全给一个轴、高频段全给另一个轴”，而是低/中/高频都有 T/H/W 的通道，缓解长视频中的频率不均衡。

### 2.4 3 行 position id 与 4 行 position id

源码中会出现两种行数：

- **HF `get_rope_index`** 返回 `[3, B, L]`，对应 T/H/W 三个旋转位置轴。
- **生成阶段 `_prepare_position_ids_for_generation`** 会额外构造一行文本位置：

```python
def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
    text_positions = super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)
    ...
    if past_length != 0 and self.model.rope_deltas is not None and not has_new_vision_tokens:
        position_ids = text_positions[None, ...] + self.model.rope_deltas
        return position_ids

    if (... and mm_token_type_ids is not None and
            (image_grid_thw is not None or video_grid_thw is not None)):
        vision_positions, rope_deltas = self.model.get_rope_index(inputs_tensor, **model_kwargs)
        self.model.rope_deltas = rope_deltas
    else:
        vision_positions = text_positions.unsqueeze(0).expand(3, -1, -1)
        self.model.rope_deltas = torch.zeros(inputs_tensor.shape[0], 1, ...)

    # Concatenate "text + vision" positions into [4, bs, seq-len]
    text_positions = text_positions[None, ...]
    position_ids = torch.cat([text_positions, vision_positions], dim=0)
    return position_ids
```

`Qwen3VLTextModel.forward` 再把它拆开：

```python
if position_ids.ndim == 3 and position_ids.shape[0] == 4:
    text_position_ids = position_ids[0]   # 给 causal mask / 文本位置
    position_ids = position_ids[1:]       # 给 M-RoPE 的 3 行
else:
    text_position_ids = None
```

- **Preﬁll / 训练时**：`position_ids` 可能只有 3 行，此时 `text_position_ids=None`，causal mask 按标准序列顺序构造，Rotary 使用 3 行。
- **生成时**：第一行文本位置用于构造 causal mask（特别是带缓存的增量解码），后三行给 M-RoPE。
- **续写（有 cache）**：`text_positions[None, ...] + rope_deltas` 得到 `[1, B, new_len]`；文本模型 `rotary_emb` 里的 `position_ids.expand(3, -1, -1)` 会把它扩展成 3 行。由于 `rope_deltas` 已经记录了视觉 token 对绝对位置的压缩差，续写 token 能从正确位置继续，不需要重新扫描历史视觉 token。
- ms-swift 侧同样先在 `_concat_text_position_ids` 构造 `[4, B, L]`，再在 `_data_collator` 里拆出 `position_ids[1:]` 和 `text_position_ids`，与 HF 的 prefill/训练约定一致。

## Step3：Decoder Layer、QK-Norm 与 GQA

```python
class Qwen3VLTextDecoderLayer(ActivationCheckpointingLayer):
    def __init__(self, config: Qwen3VLTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3VLTextAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3VLTextMLP(config)
        self.input_layernorm = Qwen3VLTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3VLTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                position_ids=None, cache=None, use_cache=False, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states
```

### RMSNorm

```python
class Qwen3VLTextRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)
```

$$
\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma
$$

与 LayerNorm 不同，RMSNorm 不减均值；LLM 侧（含 `q_norm`、`k_norm`）全部使用 RMSNorm，而视觉 block 使用 LayerNorm。

### 多头注意力、QK-Norm 与 GQA

```python
class Qwen3VLTextAttention(nn.Module):
    def __init__(self, config: Qwen3VLTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim,
                                bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim,
                                bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim,
                                bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size,
                                bias=config.attention_bias)
        self.q_norm = Qwen3VLTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3VLTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self, query_states, key_states, value_states, attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling, **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights
```

重点：

1. **QK-Norm 顺序**：先投影得到 `[B, L, heads, head_dim]`，对每个 head 的 `head_dim=128` 做 RMSNorm，再 transpose 成 `[B, heads, L, head_dim]`，然后应用 RoPE。`q_norm`/`k_norm` 只作用于 Q/K，不作用于 V。这是 Qwen3 文本骨干相对 Qwen2.5 的新增模块，用于稳定高学习率/长上下文训练。
2. **GQA（Grouped Query Attention）**：
   - 8B：`32` query heads，`8` KV heads，`num_key_value_groups = 4`；
   - 2B：`16/8`，groups=2；
   - 4B：`32/8`，groups=4；
   - 32B：`64/8`，groups=8；
   - 30B-A3B：`32/4`，groups=8；
   - 235B-A22B：`64/4`，groups=16。
   Attention 接口内部会通过 `repeat_kv` 把 KV heads 复制到与 Q heads 相同数量。
3. **无 sliding window**：Qwen3-VL 的文本 config 没有 `layer_types`/`sliding_window` 字段，`Qwen3VLTextAttention` 也不分支 full/sliding；全部层都是标准 causal attention。
4. **Attention 后端**：`ALL_ATTENTION_FUNCTIONS.get_interface` 根据 `_attn_implementation` 选择 FlashAttention-2 / SDPA / eager 等；`cache.update` 支持 KV cache。
5. **bias=False**：`attention_bias` 在 config 中为 `False`，Q/K/V/O 投影均不带 bias。

对 8B、一个长度为 `L` 的序列：

```text
q_proj: [B, L, 4096] → [B, L, 32 * 128] → view [B, L, 32, 128] → q_norm → transpose [B, 32, L, 128]
k_proj: [B, L, 4096] → [B, L, 8 * 128]  → view [B, L, 8, 128]  → k_norm → transpose [B, 8, L, 128]
v_proj: [B, L, 4096] → [B, L, 8 * 128]  → transpose [B, 8, L, 128]
repeat_kv: k/v → [B, 32, L, 128]
scores:  [B, 32, L, L] = q @ k^T * (1 / sqrt(128))
output:  [B, 32, L, 128] → [B, L, 4096] → o_proj → [B, L, 4096]
```

### SwiGLU MLP

```python
class Qwen3VLTextMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]  # silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

$$
\operatorname{SwiGLU}(x) = W_{\text{down}}\big(\operatorname{SiLU}(W_{\text{gate}}x) \odot W_{\text{up}}x\big)
$$

8B 的 MLP 维度变化：`4096 → 12288 → 4096`；`gate_proj`/`up_proj`/`down_proj` 均无 bias。

## Step4：DeepStack 注入前 3 层解码器

`Qwen3VLTextModel.forward` 在解码循环中执行 DeepStack 注入：

```python
for layer_idx, decoder_layer in enumerate(self.layers):
    layer_outputs = decoder_layer(
        hidden_states,
        attention_mask=attention_mask,
        position_ids=text_position_ids,
        cache=cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    hidden_states = layer_outputs

    # add visual features to the hidden states of first several layers
    if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
        hidden_states = self._deepstack_process(
            hidden_states,
            visual_pos_masks,
            deepstack_visual_embeds[layer_idx],
        )

hidden_states = self.norm(hidden_states)
```

```python
def _deepstack_process(self, hidden_states, visual_pos_masks, visual_embeds):
    visual_pos_masks = visual_pos_masks.to(hidden_states.device)
    visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
    hidden_states = hidden_states.clone()
    local_this = hidden_states[visual_pos_masks, :] + visual_embeds
    hidden_states[visual_pos_masks, :] = local_this
    return hidden_states
```

具体含义：

- `deepstack_visual_embeds` 是一个长度为 3 的列表，每项形状 `[视觉 token 总数, hidden_size]`；分别来自 ViT 第 8/16/24 层（小模型第 5/11/17 层）的 DeepStack merger。
- 在 LLM 完成第 0 层、第 1 层、第 2 层的标准 decoder layer（attention + MLP + residual）之后，把对应视觉特征 **只加到 `visual_pos_masks` 为 True 的视觉 token 位置**；文本 token 位置完全不变。
- 这是纯粹的逐元素 residual add，不增加序列长度、不增加注意力开销，也不改变 token 顺序。
- DeepStack 让 LLM 的前三层同时接收到 ViT 的低/中/高三个层级的 merged 视觉表示，技术报告将其定位为加强 vision-language alignment 的跨层融合机制；原论文 DeepStack 是多尺度视觉输入堆叠，这里则扩展为“ViT 中间层特征 → 对应 LLM 层”的映射。
- 反向传播时，梯度可以从 LLM 前三层回传到 ViT 的中间层（经过各自的 merger），而不只是最后层和主 merger。

对两张 640×480 图（600 个视觉 token）：

```text
layer 0 输出 hidden_states: [B, L, 4096]
visual_pos_masks:            [B, L]  其中 600 个 True
deepstack_visual_embeds[0]:  [600, 4096]
→ hidden_states[visual_pos_masks, :] += deepstack_visual_embeds[0]

layer 1 同理加 deepstack_visual_embeds[1]
layer 2 同理加 deepstack_visual_embeds[2]
layer 3 之后只做普通 decoder layer
```

## Step5：MoE 变体（30B-A3B / 235B-A22B）

Qwen3-VL MoE 版本的视觉编码器、DeepStack、主 merger 与 dense 版本完全同构；区别集中在文本 decoder 的 MLP 被替换为稀疏 MoE block。相关类在 `modeling_qwen3_vl_moe.py`：

```python
class Qwen3VLMoeTextExperts(nn.Module):
    """Collection of expert weights stored as 3D tensors."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = nn.functional.linear(
                current_state, self.gate_up_proj[expert_idx]
            ).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = nn.functional.linear(
                current_hidden_states, self.down_proj[expert_idx]
            )
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


class Qwen3VLMoeTextTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


class Qwen3VLMoeTextSparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen3VLMoeTextConfig):
        super().__init__()
        self.experts = Qwen3VLMoeTextExperts(config)
        self.gate = Qwen3VLMoeTextTopKRouter(config)

    def forward(self, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        final_hidden_states = self.experts(
            hidden_states_reshaped, selected_experts, routing_weights
        )
        return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
```

路由与专家计算：

1. **Router**：`Linear(hidden, num_experts)`，对全部专家 logits 做 float32 softmax，取 top-k，再对 top-k 概率重新归一化，使被选中专家的权重和为 1。
2. **Expert 计算**：每个专家是独立的 SwiGLU，`gate_up_proj[e]` 形状 `[2 * moe_intermediate, hidden]`，一次算出门控和上投影，再 `chunk(2)`；`down_proj[e]` 形状 `[hidden, moe_intermediate]`。
3. **加权聚合**：按 token 的路由权重乘专家输出，用 `index_add_` 累加回原 token 位置。
4. **权重存储方式**：所有专家参数存成 3D 张量（而不是 `nn.ModuleList`），便于高效遍历和加载。

Decoder layer 的选择逻辑：

```python
class Qwen3VLMoeTextDecoderLayer(ActivationCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.self_attn = Qwen3VLMoeTextAttention(config, layer_idx)
        if (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        ):
            self.mlp = Qwen3VLMoeTextSparseMoeBlock(config)
        else:
            self.mlp = Qwen3VLMoeTextMLP(config, intermediate_size=config.intermediate_size)
        self.input_layernorm = Qwen3VLMoeTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3VLMoeTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
```

MoE 配置：

- **30B-A3B**：`num_experts=128`，`num_experts_per_tok=8`，`moe_intermediate_size=768`，`decoder_sparse_step=1`，`mlp_only_layers=[]` → 全部 48 层都是稀疏 MoE。
- **235B-A22B**：`num_experts=128`，`top-k=8`，`moe_intermediate_size=1536`，`decoder_sparse_step=1`，`mlp_only_layers=[]` → 全部 94 层都是稀疏 MoE。
- 文本 attention、q_norm/k_norm、GQA、Interleaved MRoPE、DeepStack 注入逻辑与 dense 版本一致，只是类名带 `Moe` 前缀（如 `Qwen3VLMoeTextAttention`、`Qwen3VLMoeTextDecoderLayer`）。

## Step6：生成与输出

`Qwen3VLForConditionalGeneration` 负责把 `Qwen3VLModel` 的输出投影到词表：

```python
class Qwen3VLForConditionalGeneration(Qwen3VLPreTrainedModel, GenerationMixin):
    def __init__(self, config: Qwen3VLConfig):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size,
                                 config.text_config.vocab_size, bias=False)
        self.post_init()

    def forward(self, input_ids=None, ..., pixel_values=None,
                pixel_values_videos=None, image_grid_thw=None,
                video_grid_thw=None, mm_token_type_ids=None, labels=None, **kwargs):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        hidden_states = outputs[0]
        logits = self.lm_head(slice_logits_to_keep(hidden_states, logits_to_keep))
        loss = self.loss_function(logits=logits, labels=labels,
                                  vocab_size=self.config.text_config.vocab_size, **kwargs) if labels is not None else None
        return MultimodalCausalLMOutputWithPast(loss=loss, logits=logits, cache=outputs.cache, ...)
```

生成阶段的位置 id 流：

1. **完整 prefill**：`_prepare_position_ids_for_generation` 调用 `get_rope_index`，得到 `vision_positions [3,B,L]` 和 `rope_deltas [B,1]`，再拼上 text_positions 得到 `[4,B,L]` 传给文本模型（内部拆成 1 行 text + 3 行 rotary）。
2. **增量解码（有 KV cache）**：若没有新的视觉 token，直接 `position_ids = text_positions[None, ...] + rope_deltas`，返回 1 行位置（文本模型 rotary 会 expand 成 3 行），文本 causal mask 按文本位置构造。
3. **带新视觉 token 的续跑**：检测 `mm_token_type_ids[:, past_length:].any()` 为真时，重新调用 `get_rope_index` 计算 3D 位置，更新 `rope_deltas`。
4. **Loss**：仅在 `labels` 非 `None` 时通过 `loss_function` 计算，返回包含 `loss/logits/cache/hidden_states/attentions` 的输出。

# 源码阅读路线与要点回顾

## 推荐阅读顺序

1. `ms-swift` `swift/template/templates/qwen.py::Qwen3VLTemplate`：理解训练数据的 token 展开、视频时间戳、`mm_token_type_ids` 与 4 行 position id。
2. HF `processing_qwen3_vl.py::Qwen3VLProcessor`：理解图像/视频占位符替换和显式时间戳的具体字符串。
3. HF `video_processing_qwen3_vl.py::Qwen3VLVideoProcessor`：理解视频采样、`smart_resize`、`patchify` 与 `video_grid_thw`。
4. HF `image_processing_qwen2_vl.py::Qwen2VLImageProcessor`：理解图像动态分辨率与 2×2 block-major `patchify`。
5. HF `modeling_qwen3_vl.py::Qwen3VLVisionModel`：理解 patch embedding、绝对位置插值、2D axial RoPE、packed attention、DeepStack merger。
6. HF `modeling_qwen3_vl.py::Qwen3VLTextRotaryEmbedding` 与 `Qwen3VLModel.get_rope_index`：理解 Interleaved MRoPE 与视频时间块位置。
7. HF `modeling_qwen3_vl.py::Qwen3VLTextModel.forward` 与 `_deepstack_process`：理解前 3 层 DeepStack 注入。
8. HF `modeling_qwen3_vl_moe.py`：理解 MoE router / experts / decoder layer 选择逻辑。

## 五个最容易踩的细节

1. **`mm_token_type_ids` 必须传**：`image=1, video=2, text=0`；只传 `image_grid_thw`/`video_grid_thw` 不传它，`compute_3d_position_ids` 会直接报错。
2. **视觉 token 的顺序是 merge-block 顺序**：`patchify`、绝对位置插值、`get_vision_position_ids`、merger 四处都按 `(block_row, block_col, in_row, in_col)` 对齐；不要按 raster 顺序理解视觉序列。
3. **图像也会被复制成 2 帧**：patchify 对单张图沿 temporal 维 expand 到 `temporal_patch_size=2`，所以 patch embedding 是 `Conv3d`，输入 `pixel_values` 每行是 1536 维。
4. **视频时间戳是文本 token，不是位置编码**：`<x.x seconds>` 由 `replace_video_token` 插入，`get_rope_index` 再把 `video_grid_thw` 拆成每时间块 `T=1`；`second_per_grid_ts` 已从 Qwen3 模板中移除。
5. **DeepStack 不增加 token 数**：它把 ViT 第 8/16/24 层（小模型 5/11/17）经专用 merger 得到的特征，在 LLM 第 0/1/2 层之后按 `visual_pos_masks` 加到视觉位置 hidden state 上；序列长度仍是原始文本 + 视觉 token 数。
