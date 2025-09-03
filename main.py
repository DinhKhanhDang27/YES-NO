!pip install -q gradio transformers accelerate

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from PIL import Image
import gradio as gr
import re

# Load Qwen2.5-VL
device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "Qwen/Qwen2.5-VL-3B-Instruct"

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.float16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

def ask_qwen(image, question):
    if image is None:
        return "❌ Vui lòng upload ảnh."
    image = image.convert("RGB")

    # Thêm ràng buộc: chỉ trả lời YES hoặc NO
    enforced_question = (
        question
        + "\n\nChỉ trả lời đúng một từ: 'YES' (nếu ô YES được tick) hoặc 'NO' (nếu ô NO được tick)."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": enforced_question},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)

    output_ids = model.generate(**inputs, max_new_tokens=10)  # ngắn để hạn chế lạc đề
    result = processor.batch_decode(output_ids, skip_special_tokens=True)[0]

    # Hậu xử lý: ép chỉ còn YES / NO
    match = re.search(r"\b(YES|NO)\b", result.upper())
    if match:
        return match.group(1)
    else:
        return "⚠️ Không xác định rõ (model trả lời: " + result + ")"

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("## Qwen2.5-VL: Hỏi đáp với ảnh (chỉ YES hoặc NO)")

    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="pil", label="Upload ảnh")
            txt_in = gr.Textbox(
                label="Câu hỏi",
                placeholder="Ví dụ: Trong ảnh này, ô Yes hay ô No được tick?"
            )
            submit_btn = gr.Button("Hỏi Qwen")
        with gr.Column():
            answer_out = gr.Textbox(label="Câu trả lời (YES/NO)", interactive=False)

    submit_btn.click(fn=ask_qwen, inputs=[img_in, txt_in], outputs=answer_out)

demo.launch(share=True)
