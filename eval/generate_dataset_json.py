from PaDT import PaDTForConditionalGeneration, VisonTextProcessingClass, parseVRTintoCompletion
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
import os
import torch
from PIL import Image
import numpy as np
import re
import json
import glob
from tqdm import tqdm

def get_prompts_from_folder(folder_name):
    # folder_name example: pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo
    # Regex to extract source and target
    match = re.match(r"pick_up_(.*?)_and_place_it_on_(.*?)_demo", folder_name)
    if match:
        source_desc = match.group(1).replace("_", " ")
        target_desc = match.group(2).replace("_", " ")
        return source_desc, target_desc
    return None, None

def run_inference(model, processor, image_path, prompt, device="cuda:5"):
    message = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path
                }, {
                    "type": "text",
                    "text": prompt
                }
            ]
        }
    ]

    text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(message)
    
    MAX_SIDE = 644
    new_image_inputs = []
    for image in image_inputs:
        im_w, im_h = image.size
        scale = MAX_SIDE / max(im_w, im_h)
        new_w, new_h = int(im_w * scale), int(im_h * scale)
        new_image_inputs.append(image.resize((new_w, new_h), Image.Resampling.LANCZOS))

    prompt_inputs = processor(
        text=[text],
        images=new_image_inputs,
        padding=True,
        padding_side="left",
        return_tensors="pt",
        add_special_tokens=False
    ).to(device)

    with torch.inference_mode():
        prompt_inputs["input_ids"] = processor.assign_to_global_vrt_id(prompt_inputs["input_ids"], prompt_inputs['image_grid_thw'])
        generate_returned_result = model.generate(**prompt_inputs, use_cache=True, max_new_tokens=1024, do_sample=False,
                                        output_hidden_states=True, return_dict_in_generate=True)
        prompt_completion_ids = processor.assign_to_local_vrt_id(generate_returned_result['sequences'], prompt_inputs['image_grid_thw'])

        prompt_length = prompt_inputs["input_ids"].size(1)
        completion_ids = prompt_completion_ids[:, prompt_length:]

        completions, feats, labels, vrts, vrts_feats = parseVRTintoCompletion(processor, completion_ids, generate_returned_result['hidden_states'], torch.Tensor([False]))
        
        return completions[0]

if __name__ == "__main__":
    MODEL_PATH = "PaDT-MLLM/PaDT_Pro_3B"
    ROOT_DIR = "/home/wenkai001/ssd/yukun/PaDT/extracted_init_frames"
    OUTPUT_FILE = "/home/wenkai001/ssd/yukun/PaDT/eval/outputs/dataset_completions.json"
    DEVICE = "cuda:5"

    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    print(f"Loading model from {MODEL_PATH}...")
    model = PaDTForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": int(DEVICE.split(":")[-1])}
    )

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    processor = VisonTextProcessingClass(processor, model.config.vision_config.spatial_merge_size)
    processor.prepare(model.model.embed_tokens.weight.shape[0])

    results = {}

    # Get all subdirectories
    subdirs = [d for d in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, d))]
    
    for subdir in tqdm(subdirs, desc="Processing folders"):
        source_desc, target_desc = get_prompts_from_folder(subdir)
        if not source_desc or not target_desc:
            print(f"Skipping {subdir} - could not parse task name")
            continue
            
        folder_path = os.path.join(ROOT_DIR, subdir)
        images = glob.glob(os.path.join(folder_path, "*.png"))
        
        for img_path in images:
            img_name = os.path.basename(img_path)
            img_stem = os.path.splitext(img_name)[0]
            
            # Construct key: folder_name + "_" + image_name (without extension) + ".hdf5"
            # Example: pick_up_..._demo_demo_0.hdf5
            key = f"{subdir}_{img_stem}.hdf5"
            
            # Source Prompt
            source_prompt = f'Please carefully check the image and detect the following objects: "{source_desc}".'
            source_completion = run_inference(model, processor, img_path, source_prompt, DEVICE)
            
            # Target Prompt
            target_prompt = f'Please carefully check the image and detect the following objects: "{target_desc}".'
            target_completion = run_inference(model, processor, img_path, target_prompt, DEVICE)
            
            results[key] = {
                "completions": {
                    "source": f"Completion: {source_completion}",
                    "target": f"Completion: {target_completion}"
                }
            }
            
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"Saved results to {OUTPUT_FILE}")
